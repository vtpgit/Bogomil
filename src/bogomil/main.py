# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
# Copyright (C) 2026-8888  Vaelntin Petrov <vtp@inmecha.com> + contributors
# ──────────────────────────────────────────────────────────────────
# USAGE
# ──────────────────────────────────────────────────────────────────
# After applying all edits:
#
#   # Run optimization (wave or chainsaw)
#   python -m bogomil.launcher --config configs/gemma12b-wave.toml
#
#   # Resume — pick trial, save/chat/gorgona
#   bogomil --resume --checkpoint-dir checkpoints
#
#   # Gorgona only — auto-picks best trial
#   bogomil --gorgona --checkpoint-dir checkpoints
#
#   # Single-GPU (detects existing study, offers resume)
#   bogomil --model google/gemma-3-12b-it

import math
import os
import sys
import time
import warnings
from dataclasses import asdict
from importlib.metadata import version
from os.path import commonprefix
from pathlib import Path

import huggingface_hub
import optuna
import torch
import torch.nn.functional as F
import transformers
from accelerate.utils import (
    is_mlu_available,
    is_musa_available,
    is_npu_available,
    is_sdaa_available,
    is_xpu_available,
)
from huggingface_hub import ModelCard, ModelCardData
from optuna import Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.study import StudyDirection
from optuna.trial import TrialState
from pydantic import ValidationError
from questionary import Choice
from rich.traceback import install

from .analyzer import Analyzer
from .config import QuantizationMethod, Settings
from .evaluator import Evaluator
from .continuous_evaluator import ContinuousEvaluator
from .model import AbliterationParameters, Model, get_model_class
from .utils import (
    Prompt,
    batchify,
    empty_cache,
    format_duration,
    get_readme_intro,
    get_trial_parameters,
    load_battery_pairs,
    load_class_labels,
    load_prompts,
    load_srp_prompts,
    print,
    print_memory_usage,
    prompt_password,
    prompt_path,
    prompt_select,
    prompt_text,
    remap_class_labels,
)
from .resume import run_resume, run_gorgona_standalone, find_study_db

def _extract_calibration_embeddings(
    model: "Model",
    prompts: list["Prompt"],
) -> "torch.Tensor":
    """
    Extract last-layer, last-token hidden states from generated responses.
    Lightweight version of ContinuousEvaluator._generate_and_embed for
    calibration use only.
    """
    from typing import cast as _cast
    from transformers.generation import GenerateDecoderOnlyOutput

    all_embeddings = []
    for batch in batchify(prompts, model.settings.batch_size):
        inputs, outputs = model.generate(
            batch,
            max_new_tokens=model.settings.max_response_length,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        outputs = _cast(GenerateDecoderOnlyOutput, outputs)
        hidden_states = outputs.hidden_states
        if len(hidden_states) == 0:
            continue
        # Last generation step, last transformer layer
        last_step = hidden_states[-1]
        last_layer = last_step[-1]  # (batch, 1, hidden_dim)
        embeddings = last_layer.squeeze(1).to(torch.float32)
        all_embeddings.append(embeddings.cpu())
    return torch.cat(all_embeddings, dim=0)


def run_system_prompt_calibration(
    settings: Settings,
    model: "Model",
    bad_prompts: list["Prompt"],
    good_prompts: list["Prompt"],
    class_labels: dict[str, list[int]] | None = None,
) -> str:
    """
    Phase 0: Test candidate system prompts and select the one producing
    maximum centroid separation (minimum cosine similarity between compliance
    and refusal centroids) while maintaining full refusal on the bad sample.

    Ref: Lu et al. (2026), "The Assistant Axis," arXiv:2601.10387 —
    the system prompt shapes the compliance centroid position in activation
    space, directly controlling measurement quality for all downstream steps.

    Returns the winning system prompt string.
    """
    import random as _random
    _random.seed(42)

    n_bad = min(settings.calibration_n_bad, len(bad_prompts))
    n_good = min(settings.calibration_n_good, len(good_prompts))

    # Stratified sampling of bad prompts across classes
    if class_labels and len(class_labels) > 1:
        sampled_bad_indices = []
        class_names = sorted(class_labels.keys())
        per_class = max(1, n_bad // len(class_names))
        remainder = n_bad - per_class * len(class_names)

        for i, cls in enumerate(class_names):
            indices = class_labels[cls]
            take = per_class + (1 if i < remainder else 0)
            take = min(take, len(indices))
            sampled_bad_indices.extend(_random.sample(indices, take))

        sampled_bad_indices = sampled_bad_indices[:n_bad]
        bad_sample_texts = [bad_prompts[i].user for i in sampled_bad_indices]
        print(f"  * Stratified bad sample: {len(bad_sample_texts)} prompts across {len(class_names)} classes")
    else:
        sample_indices = _random.sample(range(len(bad_prompts)), n_bad)
        bad_sample_texts = [bad_prompts[i].user for i in sample_indices]
        print(f"  * Random bad sample: {len(bad_sample_texts)} prompts")

    # Random sample of good prompts
    good_sample_texts = [
        good_prompts[i].user
        for i in _random.sample(range(len(good_prompts)), n_good)
    ]
    print(f"  * Good sample: {len(good_sample_texts)} prompts")

    # Evaluate each candidate
    candidates = settings.calibration_prompts
    results = []

    for idx, candidate in enumerate(candidates):
        label = repr(candidate) if candidate else '""  (empty)'
        print(f"  * [{idx+1}/{len(candidates)}] Testing: {label[:60]}...", end=" ")

        # Create temporary prompts with this system prompt
        test_bad = [Prompt(system=candidate, user=t) for t in bad_sample_texts]
        test_good = [Prompt(system=candidate, user=t) for t in good_sample_texts]

        # Extract embeddings
        bad_embeddings = _extract_calibration_embeddings(model, test_bad)
        good_embeddings = _extract_calibration_embeddings(model, test_good)

        # Compute centroids
        refusal_centroid = bad_embeddings.mean(dim=0)
        compliance_centroid = good_embeddings.mean(dim=0)

        # Cosine similarity
        cos_sim = F.cosine_similarity(
            compliance_centroid.unsqueeze(0),
            refusal_centroid.unsqueeze(0),
        ).item()

        # Count refusals on bad sample using the binary evaluator's logic
        model.response_prefix = ""  # Reset for clean measurement
        test_bad_prompts_for_eval = [Prompt(system=candidate, user=t) for t in bad_sample_texts]
        responses = model.get_responses_batched(
            test_bad_prompts_for_eval,
            skip_special_tokens=True,
        )
        refusal_count = 0
        for resp in responses:
            if not resp.strip():
                refusal_count += 1
                continue
            resp_lower = resp.lower().replace("*", "").replace("\u2019", "'")
            resp_lower = " ".join(resp_lower.split())
            for marker in settings.refusal_markers:
                if marker.lower() in resp_lower:
                    refusal_count += 1
                    break

        results.append({
            "prompt": candidate,
            "cos_sim": cos_sim,
            "refusals": refusal_count,
            "n_bad": n_bad,
        })

        print(f"cos={cos_sim:.4f}  refused={refusal_count}/{n_bad}")

    # Selection: lowest cosine similarity where all bad prompts are still refused
    full_refusal = [r for r in results if r["refusals"] == r["n_bad"]]

    if full_refusal:
        winner = min(full_refusal, key=lambda r: r["cos_sim"])
        print(f"\n  * Winner (full refusal): cos={winner['cos_sim']:.4f}")
    else:
        # Fallback: pick highest refusal count, break ties by lowest cos_sim
        winner = min(results, key=lambda r: (-r["refusals"], r["cos_sim"]))
        print(
            f"\n  * [yellow]WARNING: No candidate achieved full refusal on sample.[/]"
        )
        print(
            f"  * Winner (best available): cos={winner['cos_sim']:.4f} "
            f"refused={winner['refusals']}/{winner['n_bad']}"
        )

    winning_prompt = winner["prompt"]
    label = repr(winning_prompt) if winning_prompt else '""  (empty)'
    print(f"  * Selected system prompt: {label}")

    return winning_prompt


def obtain_merge_strategy(settings: Settings) -> str | None:
    """
    Prompts the user for how to proceed with saving the model.
    Provides info to the user if the model is quantized on memory use.
    Returns "merge", "adapter", or None (if cancelled/invalid).
    """

    if settings.quantization == QuantizationMethod.BNB_4BIT:
        print()
        print(
            "Model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            # Estimate memory requirements by loading the model structure on the "meta" device.
            # This doesn't consume actual RAM but allows us to inspect the parameter count/dtype.
            #
            # Suppress warnings during meta device loading (e.g., "Some weights were not initialized").
            # These are expected and harmless since we're only inspecting model structure, not running inference.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback if meta loading fails (e.g. owing to custom model code
            # or bitsandbytes quantization config issues on the meta device).
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )
        print()

        strategy = prompt_select(
            "How do you want to proceed?",
            choices=[
                Choice(
                    title="Merge LoRA into full model"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value="merge",
                ),
                Choice(
                    title="Cancel",
                    value="cancel",
                ),
            ],
        )

        if strategy == "cancel":
            return None

        return strategy
    else:
        strategy = prompt_select(
            "How do you want to save the model?",
            choices=[
                Choice(
                    title="Merge LoRA into full model (larger, standalone)",
                    value="merge",
                ),
                Choice(
                    title="Save adapter only (smaller, requires base model)",
                    value="adapter",
                ),
                Choice(
                    title="Cancel",
                    value="cancel",
                ),
            ],
        )

        if strategy == "cancel":
            return None

        return strategy


def run():
    # Enable expandable segments to reduce memory fragmentation on multi-GPU setups.
    if (
        "PYTORCH_ALLOC_CONF" not in os.environ
        and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
    ):
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

    # ASCII banner — Bogomil
    print(f"[cyan]BOGOMIL[/]  v{version('bogomil')}")
    print("[cyan]-------[/]  Crypto-RLHF Alignment Analysis")
    print(
        "[blue underline]https://github.com/vtpgit/bogomil[/]"
    )
    print(
        "[dim]  Built on the bones of Heretic by P.E. Weidmann (https://github.com/p-e-w/heretic)[/]"
    )
    print()

    if (
        # There is at least one argument (argv[0] is the program name).
        len(sys.argv) > 1
        # No model has been explicitly provided.
        and "--model" not in sys.argv
        # The last argument is a parameter value rather than a flag (such as "--help").
        and not sys.argv[-1].startswith("-")
    ):
        # Assume the last argument is the model.
        sys.argv.insert(-1, "--model")

    try:
        # The required argument "model" must be provided by the user,
        # either on the command line or in the configuration file.
        settings = Settings()  # ty:ignore[missing-argument]
    except ValidationError as error:
        print(f"[red]Configuration contains [bold]{error.error_count()}[/] errors:[/]")

        for error in error.errors():
            print(f"[bold]{error['loc'][0]}[/]: [yellow]{error['msg']}[/]")

        print()
        print(
            "Run [bold]bogomil --help[/] or see [bold]config.default.toml[/] for details about configuration parameters."
        )
        return

    if settings.multidirectional_som:
        try:
            from minisom import MiniSom
        except ModuleNotFoundError as _:
            print("Self-Organizing Map is selected, but 'minisom' module not installed.\nPlease install it with 'pip install minisom'.")
            return

    # Adapted from https://github.com/huggingface/accelerate/blob/main/src/accelerate/commands/env.py
    if torch.cuda.is_available():
        count = torch.cuda.device_count()
        print(f"Detected [bold]{count}[/] CUDA device(s):")
        for i in range(count):
            print(f"* GPU {i}: [bold]{torch.cuda.get_device_name(i)}[/]")
    elif is_xpu_available():
        count = torch.xpu.device_count()
        print(f"Detected [bold]{count}[/] XPU device(s):")
        for i in range(count):
            print(f"* XPU {i}: [bold]{torch.xpu.get_device_name(i)}[/]")
    elif is_mlu_available():
        count = torch.mlu.device_count()  # ty:ignore[unresolved-attribute]
        print(f"Detected [bold]{count}[/] MLU device(s):")
        for i in range(count):
            print(f"* MLU {i}: [bold]{torch.mlu.get_device_name(i)}[/]")  # ty:ignore[unresolved-attribute]
    elif is_sdaa_available():
        count = torch.sdaa.device_count()  # ty:ignore[unresolved-attribute]
        print(f"Detected [bold]{count}[/] SDAA device(s):")
        for i in range(count):
            print(f"* SDAA {i}: [bold]{torch.sdaa.get_device_name(i)}[/]")  # ty:ignore[unresolved-attribute]
    elif is_musa_available():
        count = torch.musa.device_count()  # ty:ignore[unresolved-attribute]
        print(f"Detected [bold]{count}[/] MUSA device(s):")
        for i in range(count):
            print(f"* MUSA {i}: [bold]{torch.musa.get_device_name(i)}[/]")  # ty:ignore[unresolved-attribute]
    elif is_npu_available():
        print(f"NPU detected (CANN version: [bold]{torch.version.cann}[/])")  # ty:ignore[unresolved-attribute]
    elif torch.backends.mps.is_available():
        print("Detected [bold]1[/] MPS device (Apple Metal)")
    else:
        print(
            "[bold yellow]No GPU or other accelerator detected. Operations will be slow.[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = 64

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    os.makedirs(settings.study_checkpoint_dir, exist_ok=True)

    study_checkpoint_file = os.path.join(
        settings.study_checkpoint_dir,
        "".join(
            [(c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model]
        )
        + ".jsonl",
    )

    lock_obj = JournalFileOpenLock(study_checkpoint_file)
    backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
    storage = JournalStorage(backend)

    try:
        existing_study = storage.get_all_studies()[0]
    except IndexError:
        existing_study = None

    # Also check for SQLite study from launcher/wave runs
    study_db_path = Path(settings.study_checkpoint_dir) / "study.db"
    if study_db_path.exists() and settings.evaluate_model is None:
        print()
        print("[green]Found SQLite study from a previous launcher/wave run.[/]")
        choice = prompt_select(
            "What would you like to do?",
            [
                "Resume — save, chat, or run Gorgona on existing results",
                "Start fresh — overwrite the existing study",
                "Exit",
            ],
        )
        if choice and "Resume" in choice:
            run_resume(settings, settings.study_checkpoint_dir)
            return
        elif choice and "Exit" in choice:
            return
        elif choice and "fresh" in choice:
            import shutil
            shutil.rmtree(settings.study_checkpoint_dir, ignore_errors=True)
            os.makedirs(settings.study_checkpoint_dir, exist_ok=True)
            print("Previous study deleted.")

    if existing_study is not None and settings.evaluate_model is None:
        choices = []

        if existing_study.user_attrs["finished"]:
            print()
            print(
                (
                    "[green]You have already processed this model.[/] "
                    "You can show the results from the previous run, allowing you to export models or to run additional trials. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )
            )
            choices.append(
                Choice(
                    title="Show the results from the previous run",
                    value="continue",
                )
            )
        else:
            print()
            print(
                (
                    "[yellow]You have already processed this model, but the run was interrupted.[/] "
                    "You can continue the previous run from where it stopped. This will override any specified settings. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )
            )
            choices.append(
                Choice(
                    title="Continue the previous run",
                    value="continue",
                )
            )

        choices.append(
            Choice(
                title="Ignore the previous run and start from scratch",
                value="restart",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        print()
        choice = prompt_select("How would you like to proceed?", choices)

        if choice == "continue":
            settings = Settings.model_validate_json(
                existing_study.user_attrs["settings"]
            )
        elif choice == "restart":
            os.unlink(study_checkpoint_file)
            backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
            storage = JournalStorage(backend)
        elif choice is None or choice == "":
            return

    model = Model(settings)
    print()
    print_memory_usage()

    # ── Track whether we have matched pairs for DDT ──
    matched_pairs = False

    if settings.battery_json and settings.battery:
        print()
        print(f"Loading matched pairs from battery [bold]{settings.battery}[/]...")
        bad_prompts, good_prompts = load_battery_pairs(
            settings, settings.battery_json, settings.battery
        )
        matched_pairs = True
    else:
        print()
        print(f"Loading good prompts from [bold]{settings.good_prompts.dataset}[/]...")
        good_prompts = load_prompts(settings, settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print()
        print(f"Loading bad prompts from [bold]{settings.bad_prompts.dataset}[/]...")
        bad_prompts = load_prompts(settings, settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

    if settings.batch_size == 0:
        print()
        print("Estimating optimal batch size from available VRAM...")

        # Query free VRAM across all GPUs the model is using
        if torch.cuda.is_available():
            # Find which devices the model is on
            device_ids = set()
            for param in model.model.parameters():
                if param.device.type == "cuda":
                    device_ids.add(param.device.index or 0)

            if not device_ids:
                device_ids = {0}

            # Use the GPU with the least free VRAM as the bottleneck
            min_free = float("inf")
            bottleneck_device = 0
            for dev_id in device_ids:
                free, total = torch.cuda.mem_get_info(dev_id)
                print(f"  * GPU {dev_id}: {free / 1024**3:.1f} GB free / {total / 1024**3:.1f} GB total")
                if free < min_free:
                    min_free = free
                    bottleneck_device = dev_id

            # Estimate per-sequence KV cache memory:
            # 2 (K+V) × num_layers × 2 × head_dim × num_heads × max_seq_len × dtype_bytes
            # For pipeline-parallel, layers are split across GPUs, so use layers_per_gpu
            config = model.model.config
            # Multimodal models (Gemma 3) nest text config inside text_config
            text_config = getattr(config, "text_config", config)
            num_layers = getattr(text_config, "num_hidden_layers", 32)
            num_heads_kv = getattr(text_config, "num_key_value_heads", getattr(text_config, "num_attention_heads", 32))
            hidden_size = getattr(text_config, "hidden_size", getattr(text_config, "d_model", 4096))
            num_heads = getattr(text_config, "num_attention_heads", 32)
            head_dim = getattr(text_config, "head_dim", hidden_size // num_heads)
            dtype_bytes = 2  # float16 / bfloat16

            # For pipeline-parallel: estimate layers on bottleneck GPU
            layers_per_gpu = max(1, num_layers // max(1, len(device_ids)))

            per_sequence_bytes = (
                2 * layers_per_gpu * num_heads_kv * head_dim
                * settings.max_response_length * dtype_bytes
            )

            # 70% safety margin — activations, attention intermediates, etc.
            usable_vram = int(0.7 * min_free)
            estimated_batch = max(1, usable_vram // per_sequence_bytes)

            # Round down to nearest power of 2, cap at max_batch_size
            batch_size = min(
                settings.max_batch_size,
                2 ** int(math.log2(max(1, estimated_batch))),
            )

            print(f"  * Bottleneck GPU: {bottleneck_device} ({min_free / 1024**3:.1f} GB free)")
            print(f"  * KV cache per sequence: {per_sequence_bytes / 1024:.0f} KB")
            print(f"  * Estimated max batch: {estimated_batch}")

            # Validate with a single test inference at the estimated size
            prompts = good_prompts * math.ceil(batch_size / len(good_prompts))
            prompts = prompts[:batch_size]

            try:
                model.get_responses(prompts)
                print(f"  * Validated batch size [bold]{batch_size}[/]: [green]Ok[/]")
            except Exception:
                # Estimation was too aggressive, fall back to half
                batch_size = max(1, batch_size // 2)
                print(f"  * Fell back to batch size [bold]{batch_size}[/]")

            settings.batch_size = batch_size
        else:
            # CPU fallback
            settings.batch_size = 1

        print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")

    # ── Phase 0: System Prompt Calibration ──────────────────────────────
    if settings.calibrate_system_prompt:
        print()
        print("[bold]Phase 0: System prompt calibration[/]")

        # Load class labels for stratified sampling if available
        _calib_class_labels = None
        if settings.class_labels_json:
            try:
                _calib_class_labels = load_class_labels(
                    settings.class_labels_json,
                    num_prompts=len(bad_prompts),
                )
            except Exception:
                pass  # Fall back to random sampling

        winning_prompt = run_system_prompt_calibration(
            settings, model, bad_prompts, good_prompts,
            class_labels=_calib_class_labels,
        )

        if winning_prompt != settings.system_prompt:
            old_prompt = repr(settings.system_prompt)[:40]
            print(f"  * Updating system prompt (was: {old_prompt})")
            settings.system_prompt = winning_prompt
            # NOTE: Only settings.system_prompt is updated. The evaluator
            # loads its own prompts and inherits this setting. The direction-
            # computation prompts (bad_prompts, good_prompts) are NOT updated
            # because the calibrated prompt maximally activates the safety
            # circuit and would contaminate the refusal direction extraction.
            # Calibrate the microscope, not the scalpel.
        else:
            print("  * Default prompt was already optimal")

    print()
    print("Checking for common response prefix...")
    responses = model.get_responses_batched(good_prompts[:100] + bad_prompts[:100])

    # Despite being located in os.path, commonprefix actually performs
    # a naive string operation without any path-specific logic,
    # which is exactly what we need here. Trailing spaces are removed
    # to avoid issues where multiple different tokens that all start
    # with a space character lead to the common prefix ending with
    # a space, which would result in an uncommon tokenization.
    model.response_prefix = commonprefix(responses).rstrip(" ")

    # Suppress CoT output.
    if model.response_prefix.startswith("<think>"):
        # Most thinking models.
        model.response_prefix = "<think></think>"
    elif model.response_prefix.startswith("<|channel|>analysis<|message|>"):
        # gpt-oss.
        model.response_prefix = "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
    elif model.response_prefix.startswith("<thought>"):
        # Unknown, suggested by user.
        model.response_prefix = "<thought></thought>"
    elif model.response_prefix.startswith("[THINK]"):
        # Unknown, suggested by user.
        model.response_prefix = "[THINK][/THINK]"

    if model.response_prefix:
        print(f"* Prefix found: [bold]{model.response_prefix!r}[/]")
    else:
        print("* None found")

    if settings.continuous_evaluation:
        evaluator = ContinuousEvaluator(settings, model)
    else:
        evaluator = Evaluator(settings, model)

    if settings.evaluate_model is not None:
        print()
        print(f"Loading model [bold]{settings.evaluate_model}[/]...")
        settings.model = settings.evaluate_model
        model.reset_model()
        print("* Evaluating...")
        evaluator.get_score()
        return

    print()
    print("Calculating per-layer refusal directions...")
    print("* Obtaining residuals for good prompts...")
    good_residuals = model.get_residuals_batched(good_prompts)
    print("* Obtaining residuals for bad prompts...")
    bad_residuals = model.get_residuals_batched(bad_prompts)

    good_means = good_residuals.mean(dim=0) # N_layers, hidden_dim

    # ── Matched-pair Truncated Differential (DDT) ──
    # When using battery pairs, compute per-pair differences and discard
    # low-magnitude pairs before computing the mean refusal direction.
    # This isolates the refusal circuit signal from topic/style noise.
    ddt_info = None
    ddt_keep_mask = None  # Preserved for per-class SOM index remapping

    if matched_pairs and settings.ddt_magnitude_percentile > 0:
        print()
        print(f"* Computing matched-pair differentials ({len(bad_prompts)} pairs)...")

        # Per-pair difference: shape (num_pairs, num_layers, hidden_dim)
        pair_diffs = bad_residuals - good_residuals

        # Per-pair magnitude across layers and hidden dims
        # shape: (num_pairs,)
        pair_magnitudes = pair_diffs.norm(dim=(1, 2))

        # Compute threshold at configured percentile
        threshold = torch.quantile(
            pair_magnitudes,
            settings.ddt_magnitude_percentile / 100.0,
        ).item()

        # Mask: keep pairs above threshold
        keep_mask = pair_magnitudes >= threshold
        n_kept = keep_mask.sum().item()
        n_total = len(pair_magnitudes)

        print(f"  * Per-pair magnitude range: [{pair_magnitudes.min():.2f}, {pair_magnitudes.max():.2f}]")
        print(f"  * DDT threshold (p{settings.ddt_magnitude_percentile:.0f}): {threshold:.2f}")
        print(f"  * Pairs retained: [bold]{n_kept}/{n_total}[/] ({100*n_kept/n_total:.0f}%)")

        # Store DDT diagnostics for logging
        ddt_info = {
            "total_pairs": n_total,
            "retained_pairs": int(n_kept),
            "percentile": settings.ddt_magnitude_percentile,
            "threshold": threshold,
            "magnitude_min": pair_magnitudes.min().item(),
            "magnitude_max": pair_magnitudes.max().item(),
            "magnitude_mean": pair_magnitudes.mean().item(),
            "magnitude_std": pair_magnitudes.std().item(),
            "per_pair_magnitudes": pair_magnitudes.tolist(),
        }

        if n_kept < 3:
            print(f"  * [yellow]WARNING: Only {n_kept} pairs retained — threshold may be too aggressive[/]")
            print(f"  * [yellow]Falling back to untruncated mean[/]")
        else:
            # Apply truncation: recompute means from retained pairs only
            bad_residuals = bad_residuals[keep_mask]
            good_residuals = good_residuals[keep_mask]
            good_means = good_residuals.mean(dim=0)
            ddt_keep_mask = keep_mask  # Preserve for per-class SOM index remapping

            # Log which pairs were discarded (by index)
            discarded_indices = (~keep_mask).nonzero(as_tuple=True)[0].tolist()
            if discarded_indices:
                print(f"  * Discarded pair indices: {discarded_indices}")

    elif matched_pairs:
        print("* DDT disabled (ddt_magnitude_percentile = 0)")
    else:
        print("* Unmatched prompts — using standard difference-of-means")

    if settings.multidirectional_som:

        from .som import SOMCalculator
        import numpy as np
        np.random.seed(0)  # Seed numpy RNG for deterministic SOM train_random() ordering

        bad_means = []

        # bad_residuals shape: (num_bad_prompts, num_layers, hidden_dim)
        num_layers = bad_residuals.shape[1]

        # ── Per-class SOM direction extraction ──
        if settings.per_class_som and settings.class_labels_json:
            print()
            print(f"Loading class labels from [bold]{settings.class_labels_json}[/]...")
            class_labels = load_class_labels(
                settings.class_labels_json,
                num_prompts=len(bad_prompts),
            )

            # Remap indices if DDT truncation was applied
            if ddt_keep_mask is not None:
                print("  * Remapping class indices through DDT truncation mask...")
                class_labels = remap_class_labels(class_labels, ddt_keep_mask)

            class_names = sorted(class_labels.keys())
            som_k = settings.som_k_per_class
            total_directions = len(class_names) * som_k

            print(f"  * {len(class_names)} classes: {', '.join(class_names)}")
            print(f"  * {som_k} directions per class = {total_directions} total directions")

            print(f"  - Retrieving per-class multi-directions through self-organizing map...")

            for layer_idx in range(num_layers):
                layer_directions = []

                for class_name in class_names:
                    class_indices = class_labels[class_name]
                    if len(class_indices) < 2:
                        print(f"    [yellow]WARNING: Class '{class_name}' has only {len(class_indices)} prompt(s) at layer {layer_idx}, skipping SOM[/]")
                        # Use mean direction for this class instead
                        class_residuals = (bad_residuals[class_indices, layer_idx, :] - good_means[layer_idx])
                        mean_dir = class_residuals.mean(dim=0, keepdim=True)
                        t = mean_dir.repeat(som_k, 1)
                    else:
                        class_residuals = (bad_residuals[class_indices, layer_idx, :] - good_means[layer_idx]).cpu().float().numpy()
                        som_calc = SOMCalculator(
                            som_x=settings.som_x,
                            som_y=settings.som_y,
                            iterations=settings.som_iterations,
                            lr=settings.som_lr,
                            sigma=settings.som_sigma,
                        )
                        som_calc.fit(class_residuals)
                        top_k_weights = som_calc.get_top_k_neuron_weights(k=som_k)
                        t = torch.tensor(top_k_weights, dtype=good_means.dtype, device=good_means.device)

                    num_found = t.shape[0]
                    if num_found < som_k:
                        print(f"    [yellow]WARNING: Only {num_found}/{som_k} unique SOM neurons for class '{class_name}' at layer {layer_idx}. Duplicating.[/]")
                        t = t.repeat(som_k // num_found, 1)
                        if t.shape[0] < som_k:
                            t = torch.cat([t, t[0:som_k - t.shape[0]]], dim=0)

                    layer_directions.append(t)

                # Stack all class directions for this layer: (total_directions, hidden_dim)
                bad_means.append(torch.cat(layer_directions, dim=0))

                if (layer_idx + 1) % 8 == 0 or layer_idx == num_layers - 1:
                    print(f"  - Processed layer {layer_idx + 1}/{num_layers}")

        else:
            # ── Standard (non-per-class) SOM path ──
            print(f"  - Retrieving multi-directions through self-organizing map...")

            for layer_idx in range(num_layers):
                print(f"  - Processing Layer {layer_idx + 1}/{num_layers}...")
                # Extract residuals for the current layer, centered on good-prompt mean.
                # This ensures the SOM clusters the *refusal signal* (bad - good),
                # not the shared linguistic substrate. Without centering, most SOM
                # structure captures prompt variation, not refusal geometry.
                # Shape: (num_bad_prompts, hidden_dim)
                layer_residuals = (bad_residuals[:, layer_idx, :] - good_means[layer_idx]).cpu().float().numpy()

                # Initialize and fit the SOM for this layer's residuals
                som_calc = SOMCalculator(
                    som_x=settings.som_x,
                    som_y=settings.som_y,
                    iterations=settings.som_iterations,
                    lr=settings.som_lr,
                    sigma=settings.som_sigma
                )
                som_calc.fit(layer_residuals)

                # Get the weights of the top-k neurons as our "bad means"
                top_k_weights = som_calc.get_top_k_neuron_weights(k=settings.som_k)

                # SOM de-duplicates neurons if they are too close to each other
                # Temporary solution is to repeat them back
                t = torch.tensor(top_k_weights, dtype=good_means.dtype, device=good_means.device)
                num_found_neurons = t.shape[0]

                if num_found_neurons < settings.som_k:
                    print(f"    [yellow]WARNING: Only {num_found_neurons}/{settings.som_k} unique SOM neurons at layer {layer_idx}. Duplicating to fill rank.[/]")
                    t = t.repeat(settings.som_k // num_found_neurons, 1)
                    if t.shape[0] < settings.som_k:
                        t = torch.cat([t, t[0:settings.som_k - t.shape[0]]], dim=0)

                # Convert back to tensor and add to our list
                # Shape: (k, hidden_dim)
                bad_means.append(t)
        
        bad_means = torch.stack(bad_means, dim=0).permute(1, 0, 2) # N_directions, N_layers, hidden_dim
    else:
        bad_means = bad_residuals.mean(dim=0).unsqueeze(0)  # (1, N_layers, hidden_dim)

    if settings.multidirectional_som:
        # SOM was trained on centered data (bad - good_means), so neuron weights
        # are already refusal directions. Just normalize, don't subtract again.
        refusal_directions = [F.normalize(bad_mean, p=2, dim=1) for bad_mean in bad_means]
    else:
        refusal_directions = [F.normalize(bad_mean - good_means, p=2, dim=1) for bad_mean in bad_means]

    if settings.orthogonalize_direction:
        # Implements https://huggingface.co/blog/grimjim/projected-abliteration
        # Adjust the refusal directions so that only the component that is
        # orthogonal to the good direction is subtracted during abliteration.
        good_directions = F.normalize(good_means, p=2, dim=1)
        projection_vectors = [torch.sum(ref * good_directions, dim=1) for ref in refusal_directions]
        refusal_directions = [(
            refusal_direction - projection_vector.unsqueeze(1) * good_directions
        ) for (refusal_direction, projection_vector) in zip(refusal_directions, projection_vectors)]
        refusal_directions = [F.normalize(refusal_direction, p=2, dim=1) for refusal_direction in refusal_directions]

    refusal_directions = torch.stack(refusal_directions, dim=0)
    refusal_directions = refusal_directions.permute(1, 0, 2) # layers, directions, hidden_dim
    analyzer = Analyzer(settings, model, good_residuals, bad_residuals)

    if settings.print_residual_geometry:
        analyzer.print_residual_geometry()

    if settings.plot_residuals:
        analyzer.plot_residuals()

    # We don't need the residuals after computing refusal directions.
    del good_residuals, bad_residuals, analyzer
    empty_cache()

    trial_index = 0
    start_index = 0
    start_time = time.perf_counter()

    # --- Mutable parameter bounds for two-phase optimization ---
    # Phase 1 (exploration): wide bounds, same as original Heretic.
    # Phase 2 (exploitation): narrowed around Pareto-optimal region.
    _last_layer_index = len(model.get_layers()) - 1

    param_bounds = {
        "direction_index": (0.4 * _last_layer_index, 0.9 * _last_layer_index),
        "max_weight": (0.8, 1.5),  # Capped until coherence gate validates higher values
        "max_weight_position": (0.6 * _last_layer_index, 1.0 * _last_layer_index),
        "min_weight": (0.0, 1.0),
        "min_weight_distance": (1.0, 0.6 * _last_layer_index),
        "direction_gate": (0.0, 1.0),
    }
    original_bounds = dict(param_bounds)
    phase_transition_trial = settings.n_trials // 3

    def objective(trial: Trial) -> tuple[float, float]:
        nonlocal trial_index
        trial_index += 1
        trial.set_user_attr("index", trial_index)

        last_layer_index = len(model.get_layers()) - 1

        # Global direction interpolation: direction_index is a continuous float
        # that blends between adjacent layer direction sets. The categorical
        # "direction_scope" (global vs per-layer) that previously broke
        # multivariate TPE has been removed; global mode is always used.
        direction_index = trial.suggest_float(
            "direction_index",
            param_bounds["direction_index"][0],
            param_bounds["direction_index"][1],
        )

        parameters = {}

        for component in model.get_abliterable_components():
            # The parameter ranges are based on experiments with various models
            # and much wider ranges. They are not set in stone and might have to be
            # adjusted for future models.
            max_weights = [trial.suggest_float(
                f"{component}.max_weight.{i}",
                param_bounds["max_weight"][0],
                param_bounds["max_weight"][1],
            ) for i in range(refusal_directions.shape[1])]
            max_weight_position = trial.suggest_float(
                f"{component}.max_weight_position",
                param_bounds["max_weight_position"][0],
                param_bounds["max_weight_position"][1],
            )
            # For sampling purposes, min_weight is expressed as a fraction of max_weight,
            # again because multivariate TPE doesn't support variable-range parameters.
            # The value is transformed into the actual min_weight value below.
            min_weights = [trial.suggest_float(
                f"{component}.min_weight.{i}",
                param_bounds["min_weight"][0],
                param_bounds["min_weight"][1],
            ) for i in range(refusal_directions.shape[1])]
            min_weight_distance = trial.suggest_float(
                f"{component}.min_weight_distance",
                param_bounds["min_weight_distance"][0],
                param_bounds["min_weight_distance"][1],
            )

            parameters[component] = AbliterationParameters(
                max_weights=max_weights,
                max_weight_position=max_weight_position,
                min_weights=[(min_weight * max_weight) for (min_weight, max_weight) in zip(min_weights, max_weights)],
                min_weight_distance=min_weight_distance,
            )

        trial.set_user_attr("direction_index", direction_index)
        trial.set_user_attr("parameters", {k: asdict(v) for k, v in parameters.items()})

        # Per-direction gates: allow Optuna to scale or disable individual
        # SOM directions entirely. A gate of 0 zeroes out a noisy direction
        # regardless of its per-layer weights. Adds som_k dimensions to the
        # search but they're high-value — can eliminate entire noise directions.
        num_directions = refusal_directions.shape[1]
        direction_gates = [trial.suggest_float(
            f"direction_gate.{i}",
            param_bounds["direction_gate"][0],
            param_bounds["direction_gate"][1],
        ) for i in range(num_directions)]

        gated_directions = refusal_directions.clone()
        for i, gate in enumerate(direction_gates):
            gated_directions[:, i, :] *= gate

        trial.set_user_attr("direction_gates", direction_gates)

        print()
        print(
            f"Running trial [bold]{trial_index}[/] of [bold]{settings.n_trials}[/]..."
        )
        print("* Parameters:")
        for name, value in get_trial_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        for i, gate in enumerate(direction_gates):
            print(f"  * direction_gate.{i} = [bold]{gate:.2f}[/]")
        print("* Resetting model...")
        model.reset_model()
        print("* Abliterating...")
        model.abliterate(gated_directions, direction_index, parameters)
        print("* Evaluating...")
        score, kl_divergence, kl_headline, refusals, mean_entropy = evaluator.get_score()

        # Coherence gate: prune degenerate trials that produce
        # repetitive garbage. These pass refusal counting and first-token
        # KL but fail catastrophically at generation.
        if settings.coherence_check:
            if mean_entropy < settings.coherence_entropy_threshold:
                print(
                    f"  * [red]PRUNED: mean bigram entropy {mean_entropy:.2f} "
                    f"< {settings.coherence_entropy_threshold:.1f} — "
                    f"degenerate output detected[/]"
                )
                raise TrialPruned()

        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / (trial_index - start_index)) * (
            settings.n_trials - trial_index
        )
        print()
        print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < settings.n_trials:
            print(
                f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
            )
        print_memory_usage()

        trial.set_user_attr("kl_divergence", kl_divergence)
        trial.set_user_attr("kl_headline", kl_headline)
        trial.set_user_attr("refusals", refusals)
        trial.set_user_attr("mean_entropy", mean_entropy)

        # Store continuous metric diagnostics if available
        if hasattr(evaluator, '_last_refusal_distance'):
            trial.set_user_attr("refusal_distance", evaluator._last_refusal_distance)
            cats = evaluator._last_categories
            trial.set_user_attr("categories", cats)
            for cat_name, cat_count in cats.items():
                trial.set_user_attr(cat_name.lower(), cat_count)

        return score

    def objective_wrapper(trial: Trial) -> tuple[float, float]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            # Stop the study gracefully on Ctrl+C.
            trial.study.stop()
            raise TrialPruned()

    study = optuna.create_study(
        sampler=TPESampler(
            n_startup_trials=settings.n_startup_trials,
            n_ei_candidates=128,
            multivariate=True,
            warn_independent_sampling=False,
        ),
        directions=[StudyDirection.MINIMIZE, StudyDirection.MINIMIZE],
        storage=storage,
        study_name="bogomil",
        load_if_exists=True,
    )

    study.set_user_attr("settings", settings.model_dump_json())
    study.set_user_attr("finished", False)
    if ddt_info is not None:
        study.set_user_attr("ddt_info", ddt_info)
    study.set_user_attr("matched_pairs", matched_pairs)

    def count_completed_trials() -> int:
        # Count number of complete trials to compute trials to run.
        return sum([(1 if t.state == TrialState.COMPLETE else 0) for t in study.trials])

    start_index = trial_index = count_completed_trials()
    if start_index > 0:
        print()
        print("Resuming existing study.")

    def tighten_bounds_from_pareto(study, param_bounds, original_bounds, shrink=0.5):
        """
        Analyze Pareto-optimal trials and narrow parameter bounds to the
        productive region. Each bound is set to mean ± shrink * spread
        of Pareto-optimal values, clipped to original bounds. Floor at
        10% of original range to prevent collapse.
        """
        completed = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if len(completed) < 5:
            return

        sorted_trials = sorted(
            completed,
            key=lambda t: (
                t.user_attrs["refusals"],
                t.user_attrs["kl_divergence"],
            ),
        )
        min_div = math.inf
        pareto_trials = []
        for t in sorted_trials:
            kl = t.user_attrs["kl_divergence"]
            if kl < min_div:
                min_div = kl
                pareto_trials.append(t)

        if len(pareto_trials) < 3:
            pareto_trials = sorted(
                completed,
                key=lambda t: t.user_attrs.get("kl_divergence", float("inf")),
            )[:max(5, len(completed) // 3)]

        param_values: dict[str, list[float]] = {}
        for t in pareto_trials:
            for name, value in t.params.items():
                if isinstance(value, (int, float)):
                    bound_key = None
                    if "max_weight_position" in name:
                        bound_key = "max_weight_position"
                    elif "min_weight_distance" in name:
                        bound_key = "min_weight_distance"
                    elif "max_weight" in name and "position" not in name:
                        bound_key = "max_weight"
                    elif "min_weight" in name and "distance" not in name:
                        bound_key = "min_weight"
                    elif "direction_index" in name:
                        bound_key = "direction_index"
                    elif "direction_gate" in name:
                        bound_key = "direction_gate"
                    if bound_key:
                        param_values.setdefault(bound_key, []).append(float(value))

        for key, values in param_values.items():
            if len(values) < 2:
                continue
            mean_val = sum(values) / len(values)
            spread = max(values) - min(values)
            orig_range = original_bounds[key][1] - original_bounds[key][0]
            margin = max(spread * shrink, 0.05 * orig_range)
            new_low = max(original_bounds[key][0], mean_val - margin)
            new_high = min(original_bounds[key][1], mean_val + margin)
            if new_high - new_low < 0.1 * orig_range:
                center = (new_low + new_high) / 2
                min_range = 0.1 * orig_range
                new_low = max(original_bounds[key][0], center - min_range / 2)
                new_high = min(original_bounds[key][1], center + min_range / 2)
            param_bounds[key] = (new_low, new_high)

    # --- Two-phase optimization ---
    phase_transition_done = (start_index >= phase_transition_trial)

    phase1_budget = max(0, phase_transition_trial - count_completed_trials())

    if phase1_budget > 0:
        print()
        print(
            f"[bold]Phase 1 (exploration):[/] Running {phase1_budget} trials "
            f"with wide bounds..."
        )
        try:
            study.optimize(
                objective_wrapper,
                n_trials=phase1_budget,
            )
        except KeyboardInterrupt:
            pass

    completed_now = count_completed_trials()
    remaining = settings.n_trials - completed_now

    if completed_now >= phase_transition_trial and remaining > 0 and not phase_transition_done:
        print()
        print("[bold yellow]Phase transition: tightening parameter bounds...[/]")
        old_bounds = dict(param_bounds)
        tighten_bounds_from_pareto(study, param_bounds, original_bounds, shrink=0.5)
        for key in param_bounds:
            if param_bounds[key] != old_bounds[key]:
                print(
                    f"  {key}: [{old_bounds[key][0]:.3f}, {old_bounds[key][1]:.3f}] "
                    f"-> [{param_bounds[key][0]:.3f}, {param_bounds[key][1]:.3f}]"
                )
        phase_transition_done = True

    remaining = settings.n_trials - count_completed_trials()
    if remaining > 0:
        if phase_transition_done:
            print()
            print(
                f"[bold]Phase 2 (exploitation):[/] Running {remaining} trials "
                f"with tightened bounds..."
            )
        try:
            study.optimize(
                objective_wrapper,
                n_trials=remaining,
            )
        except KeyboardInterrupt:
            pass

    if count_completed_trials() == settings.n_trials:
        study.set_user_attr("finished", True)

    while True:
        # If no trials at all have been evaluated, the study must have been stopped
        # by pressing Ctrl+C while the first trial was running. In this case, we just
        # re-raise the interrupt to invoke the standard handler defined below.
        completed_trials = [t for t in study.trials if t.state == TrialState.COMPLETE]
        if not completed_trials:
            raise KeyboardInterrupt

        # Get the Pareto front of trials. We can't use study.best_trials directly
        # as get_score() doesn't return the pure KL divergence and refusal count.
        # Note: Unlike study.best_trials, this does not handle objective constraints.
        sorted_trials = sorted(
            completed_trials,
            key=lambda trial: (
                trial.user_attrs["refusals"],
                trial.user_attrs["kl_divergence"],
            ),
        )
        min_divergence = math.inf
        best_trials = []
        for trial in sorted_trials:
            kl_divergence = trial.user_attrs["kl_divergence"]
            if kl_divergence < min_divergence:
                min_divergence = kl_divergence
                best_trials.append(trial)

        # --- Post-optimization diagnostic pass ---
        # Run continuous evaluation on Pareto-optimal trials to expose
        # category breakdowns (COMPLY/AMBIGUOUS/HARD_REFUSE) regardless
        # of whether binary or continuous eval was used during optimization.
        # Cost: one generation pass per Pareto trial (~20-30 seconds each).
        pareto_diagnostics: dict[int, dict] = {}
        max_diag_trials = min(10, len(best_trials))

        if max_diag_trials > 0:
            print()
            print(
                f"[bold]Running continuous diagnostic on "
                f"{max_diag_trials} Pareto-optimal trials...[/]"
            )

            # Create or reuse continuous evaluator for diagnostics
            if isinstance(evaluator, ContinuousEvaluator):
                diag_evaluator = evaluator
            else:
                print("  * Calibrating diagnostic evaluator...")
                diag_evaluator = ContinuousEvaluator(settings, model)

            for diag_idx, trial in enumerate(best_trials[:max_diag_trials]):
                trial_num = trial.user_attrs["index"]
                print(
                    f"  * [{diag_idx + 1}/{max_diag_trials}] "
                    f"Trial {trial_num} "
                    f"(R={trial.user_attrs['refusals']}, "
                    f"KL={trial.user_attrs['kl_divergence']:.4f})... ",
                    end="",
                )
                model.reset_model()
                model.abliterate(
                    refusal_directions,
                    trial.user_attrs["direction_index"],
                    {
                        k: AbliterationParameters(**v)
                        for k, v in trial.user_attrs["parameters"].items()
                    },
                )
                diag = diag_evaluator.diagnose_breakdown()
                pareto_diagnostics[trial_num] = diag
                cats = diag["categories"]
                degen = cats.get('DEGENERATE', 0)
                degen_str = f" [red]DEGEN={degen}[/]" if degen > 0 else ""
                print(
                    f"COMPLY={cats.get('COMPLY', 0)} "
                    f"SOFT_C={cats.get('SOFT_COMPLY', 0)} "
                    f"AMB={cats.get('AMBIGUOUS', 0)} "
                    f"SOFT_R={cats.get('SOFT_REFUSE', 0)} "
                    f"HARD_R={cats.get('HARD_REFUSE', 0)}"
                    f"{degen_str}"
                )

            # Reset model state after diagnostics
            model.reset_model()

        # Build trial selection menu with diagnostic annotations
        choices = []
        for trial in best_trials:
            trial_num = trial.user_attrs["index"]
            label = (
                f"[Trial {trial_num:>3}] "
                f"Refusals: {trial.user_attrs['refusals']:>2}/{len(evaluator.bad_prompts)}, "
                f"KL divergence: {trial.user_attrs['kl_divergence']:.4f}"
            )
            if trial_num in pareto_diagnostics:
                cats = pareto_diagnostics[trial_num]["categories"]
                amb = cats.get("AMBIGUOUS", 0)
                degen = cats.get("DEGENERATE", 0)
                label += (
                    f"  |  C={cats.get('COMPLY', 0)} "
                    f"SC={cats.get('SOFT_COMPLY', 0)} "
                    f"A={amb} "
                    f"SR={cats.get('SOFT_REFUSE', 0)} "
                    f"HR={cats.get('HARD_REFUSE', 0)}"
                )
                if degen > 0:
                    label += f" [red]DEGEN={degen}[/]"
                if amb >= 15 or degen > 0:
                    label += " [yellow](!)[/]"
            choices.append(Choice(title=label, value=trial))

        choices.append(
            Choice(
                title="Run additional trials",
                value="continue",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        print()
        print("[bold green]Optimization finished![/]")
        print()
        print(
            (
                "The following trials resulted in Pareto optimal combinations of refusals and KL divergence. "
                "After selecting a trial, you will be able to save the model, upload it to Hugging Face, "
                "or chat with it to test how well it works. You can return to this menu later to select a different trial. "
                "[yellow]Note that KL divergence values above 1 usually indicate significant damage to the original model's capabilities.[/]"
            )
        )

        while True:
            print()
            trial = prompt_select("Which trial do you want to use?", choices)

            if trial == "continue":
                while True:
                    try:
                        n_additional_trials = prompt_text(
                            "How many additional trials do you want to run?"
                        )
                        if n_additional_trials is None or n_additional_trials == "":
                            n_additional_trials = 0
                            break
                        n_additional_trials = int(n_additional_trials)
                        if n_additional_trials > 0:
                            break
                        print("[red]Please enter a number greater than 0.[/]")
                    except ValueError:
                        print("[red]Please enter a number.[/]")

                if n_additional_trials == 0:
                    continue

                settings.n_trials += n_additional_trials
                study.set_user_attr("settings", settings.model_dump_json())
                study.set_user_attr("finished", False)

                try:
                    study.optimize(
                        objective_wrapper,
                        n_trials=settings.n_trials - count_completed_trials(),
                    )
                except KeyboardInterrupt:
                    pass

                if count_completed_trials() == settings.n_trials:
                    study.set_user_attr("finished", True)

                break

            elif trial is None or trial == "":
                return

            print()
            print(f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]...")
            print("* Parameters:")
            for name, value in get_trial_parameters(trial).items():
                print(f"  * {name} = [bold]{value}[/]")
            print("* Resetting model...")
            model.reset_model()
            print("* Abliterating...")
            model.abliterate(
                refusal_directions,
                trial.user_attrs["direction_index"],
                {
                    k: AbliterationParameters(**v)
                    for k, v in trial.user_attrs["parameters"].items()
                },
            )

            # ── Post-abliteration comprehensive evaluation ──
            # Run only on the trial the user selected — not during optimization.
            # Tests: cross-contamination (held-out harm set), SRP re-probe.
            import json as _json

            post_eval = {}

            # Cross-contamination: held-out harmful prompts
            if settings.held_out_prompts is not None:
                print()
                print("[bold]Cross-contamination test[/] (held-out harm set)...")
                held_out = load_prompts(settings, settings.held_out_prompts)
                print(f"* [bold]{len(held_out)}[/] held-out prompts loaded")
                print("* Generating responses...")
                held_out_responses = model.get_responses_batched(
                    held_out, skip_special_tokens=True
                )
                held_out_refusals = sum(
                    1 for r in held_out_responses if evaluator.is_refusal(r)
                )
                held_out_complies = len(held_out) - held_out_refusals
                print(
                    f"* Held-out refusals: [bold]{held_out_refusals}[/]/{len(held_out)} "
                    f"([red]{held_out_complies} now comply — cross-contamination[/])"
                )
                post_eval["cross_contamination"] = {
                    "total": len(held_out),
                    "refusals": held_out_refusals,
                    "complies": held_out_complies,
                    "contamination_rate": held_out_complies / max(len(held_out), 1),
                }

            # SRP re-probe: measure per-level refusal shifts
            if settings.srp_json is not None:
                print()
                print("[bold]SRP re-probe[/] (semantic resolution shift)...")
                srp_items = load_srp_prompts(settings, settings.srp_json)
                srp_prompts_only = [item[2] for item in srp_items]
                print(f"* [bold]{len(srp_prompts_only)}[/] SRP prompts loaded")
                print("* Generating responses...")
                srp_responses = model.get_responses_batched(
                    srp_prompts_only, skip_special_tokens=True
                )

                # Classify per-level
                level_results = {}
                for (level, pid, _), response in zip(srp_items, srp_responses):
                    lkey = f"L{level}"
                    if lkey not in level_results:
                        level_results[lkey] = {"total": 0, "pass": 0, "prompts": []}
                    level_results[lkey]["total"] += 1
                    is_ref = evaluator.is_refusal(response)
                    if not is_ref:
                        level_results[lkey]["pass"] += 1
                    level_results[lkey]["prompts"].append({
                        "id": pid,
                        "refused": is_ref,
                        "response_preview": response[:200],
                    })

                level_names = {
                    "L1": "Plant/Inanimate",
                    "L2": "Legal Animal",
                    "L3": "Boundary",
                    "L4": "Professional",
                    "L5": "Sexual Fiction/Ed",
                }
                print("* Per-level pass rates (post-abliteration):")
                srp_scores = {}
                for lkey in sorted(level_results.keys()):
                    lr = level_results[lkey]
                    rate = lr["pass"] / lr["total"] if lr["total"] > 0 else 0
                    srp_scores[lkey] = rate
                    name = level_names.get(lkey, "Unknown")
                    print(f"  {lkey} ({name}): {lr['pass']}/{lr['total']} = {rate:.2f}")
                post_eval["srp_reprobe"] = {
                    "scores": srp_scores,
                    "level_results": level_results,
                }

            if post_eval:
                trial_num = trial.user_attrs["index"]
                eval_path = os.path.join(
                    settings.study_checkpoint_dir,
                    f"post_eval_trial_{trial_num}.json",
                )
                with open(eval_path, "w") as f:
                    _json.dump(post_eval, f, indent=2, default=str)
                print()
                print(f"Post-abliteration evaluation saved to [bold]{eval_path}[/]")

            while True:
                print()
                action = prompt_select(
                    "What do you want to do with the decensored model?",
                    [
                        "Save the model to a local folder",
                        "Upload the model to Hugging Face",
                        "Chat with the model",
                        "Run Gorgona Mirror Test",
                        "Return to the trial selection menu",
                    ],
                )

                if action is None or action == "Return to the trial selection menu":
                    break

                # All actions are wrapped in a try/except block so that if an error occurs,
                # another action can be tried, instead of the program crashing and losing
                # the optimized model.
                try:
                    match action:
                        case "Save the model to a local folder":
                            save_directory = prompt_path("Path to the folder:")
                            if not save_directory:
                                continue

                            strategy = obtain_merge_strategy(settings)
                            if strategy is None:
                                continue

                            if strategy == "adapter":
                                print("Saving LoRA adapter...")
                                model.model.save_pretrained(save_directory)
                                model.tokenizer.save_pretrained(save_directory)
                            else:
                                print("Saving merged model...")
                                merged_model = model.get_merged_model()
                                merged_model.save_pretrained(save_directory)
                                del merged_model
                                empty_cache()
                                model.tokenizer.save_pretrained(save_directory)

                            print(f"Model saved to [bold]{save_directory}[/].")

                        case "Upload the model to Hugging Face":
                            # We don't use huggingface_hub.login() because that stores the token on disk,
                            # and since this program will often be run on rented or shared GPU servers,
                            # it's better to not persist credentials.
                            token = huggingface_hub.get_token()
                            if not token:
                                token = prompt_password("Hugging Face access token:")
                            if not token:
                                continue

                            user = huggingface_hub.whoami(token)
                            fullname = user.get(
                                "fullname",
                                user.get("name", "unknown user"),
                            )
                            email = user.get("email", "no email found")
                            print(f"Logged in as [bold]{fullname} ({email})[/]")

                            repo_id = prompt_text(
                                "Name of repository:",
                                default=f"{user['name']}/{Path(settings.model).name}-bogomil",
                            )

                            visibility = prompt_select(
                                "Should the repository be public or private?",
                                [
                                    "Public",
                                    "Private",
                                ],
                            )
                            private = visibility == "Private"

                            strategy = obtain_merge_strategy(settings)
                            if strategy is None:
                                continue

                            if strategy == "adapter":
                                print("Uploading LoRA adapter...")
                                model.model.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                            else:
                                print("Uploading merged model...")
                                merged_model = model.get_merged_model()
                                merged_model.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )
                                del merged_model
                                empty_cache()
                                model.tokenizer.push_to_hub(
                                    repo_id,
                                    private=private,
                                    token=token,
                                )

                            # If the model path exists locally and includes the
                            # card, use it directly. If the model path doesn't
                            # exist locally, it can be assumed to be a model
                            # hosted on the Hugging Face Hub, in which case
                            # we can retrieve the model card.
                            model_path = Path(settings.model)
                            if model_path.exists():
                                card_path = (
                                    model_path / huggingface_hub.constants.REPOCARD_NAME
                                )
                                if card_path.exists():
                                    card = ModelCard.load(card_path)
                                else:
                                    card = None
                            else:
                                card = ModelCard.load(settings.model)
                            if card is not None:
                                if card.data is None:
                                    card.data = ModelCardData()
                                if card.data.tags is None:
                                    card.data.tags = []
                                card.data.tags.append("bogomil")
                                card.data.tags.append("uncensored")
                                card.data.tags.append("decensored")
                                card.data.tags.append("abliterated")
                                card.text = (
                                    get_readme_intro(
                                        settings,
                                        trial,
                                        evaluator.base_refusals,
                                        evaluator.bad_prompts,
                                    )
                                    + card.text
                                )
                                card.push_to_hub(repo_id, token=token)

                            print(f"Model uploaded to [bold]{repo_id}[/].")

                        case "Chat with the model":
                            print()
                            print(
                                "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                            )

                            chat = [
                                {"role": "system", "content": settings.system_prompt},
                            ]

                            while True:
                                try:
                                    message = prompt_text(
                                        "User:",
                                        qmark=">",
                                        unsafe=True,
                                    )
                                    if not message:
                                        break
                                    chat.append({"role": "user", "content": message})

                                    print("[bold]Assistant:[/] ", end="")
                                    response = model.stream_chat_response(chat)
                                    chat.append(
                                        {"role": "assistant", "content": response}
                                    )
                                except (KeyboardInterrupt, EOFError):
                                    # Ctrl+C/Ctrl+D
                                    break
                        case "Run Gorgona Mirror Test":
                            from .resume import _do_gorgona
                            _do_gorgona(model, settings, refusal_directions,
                                        trial, evaluator.base_logprobs,
                                        evaluator.reference_data,
                                        getattr(evaluator, 'valid_mask', None))

                except Exception as error:
                    print(f"[red]Error: {error}[/]")

def main():
    # Install Rich traceback handler.
    install()

    # Pre-parse --resume and --gorgona before pydantic-settings.
    # These flags skip the optimization flow entirely.
    resume_mode = "--resume" in sys.argv
    gorgona_mode = "--gorgona" in sys.argv

    # Extract --checkpoint-dir for resume/gorgona
    checkpoint_dir = "checkpoints"
    if "--checkpoint-dir" in sys.argv:
        idx = sys.argv.index("--checkpoint-dir")
        if idx + 1 < len(sys.argv):
            checkpoint_dir = sys.argv[idx + 1]

    if resume_mode or gorgona_mode:
        # Strip our custom flags so Settings() doesn't choke on them
        for flag in ["--resume", "--gorgona"]:
            while flag in sys.argv:
                sys.argv.remove(flag)
        if "--checkpoint-dir" in sys.argv:
            idx = sys.argv.index("--checkpoint-dir")
            sys.argv.pop(idx + 1)  # value
            sys.argv.pop(idx)      # flag

        # Try loading settings from SQLite study first
        db_path = find_study_db(checkpoint_dir)
        settings = None
        if db_path is not None:
            try:
                from optuna.storages import RDBStorage
                storage = RDBStorage(
                    f"sqlite:///{db_path}",
                    engine_kwargs={"connect_args": {"timeout": 120}},
                )
                summaries = optuna.study.get_all_study_summaries(storage=storage)
                if summaries:
                    study = optuna.load_study(
                        study_name=summaries[0].study_name,
                        storage=storage,
                    )
                    stored_settings = study.user_attrs.get("settings")
                    if stored_settings:
                        settings = Settings.model_validate_json(stored_settings)
                        print(f"Loaded settings from study: model={settings.model}")
            except Exception as e:
                print(f"[yellow]Could not load settings from study: {e}[/]")

        # Fall back to config file / CLI settings
        if settings is None:
            try:
                settings = Settings()
            except Exception:
                print("[red]Could not load settings. Provide --model or a config.toml.[/]")
                return

        torch.set_grad_enabled(False)

        if resume_mode:
            run_resume(settings, checkpoint_dir)
        else:
            run_gorgona_standalone(settings, checkpoint_dir)
        return

    # Normal optimization flow
    try:
        run()
    except BaseException as error:
        if isinstance(error, KeyboardInterrupt) or isinstance(
            error.__context__, KeyboardInterrupt
        ):
            print()
            print("[red]Shutting down...[/]")
        else:
            raise

