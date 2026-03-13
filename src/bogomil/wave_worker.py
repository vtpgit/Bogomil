#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Wave Worker — persistent per-GPU process for wave coordinate descent
# V. Petrov, March 2026
#
# Each wave worker:
#   1. Loads the model ONCE on its assigned GPU
#   2. Loads Phase 0 artifacts (directions, baseline logprobs)
#   3. Enters a command loop, responding to orchestrator requests
#   4. Exits when told to stop
#
# This avoids the expensive model reload per layer step that would
# occur with short-lived workers.

import gc
import math
import random
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import optuna
from optuna import Trial, TrialPruned
from optuna.samplers import TPESampler, RandomSampler
from optuna.storages import RDBStorage

from .config import Settings
from .model import Model, AbliterationParameters
from .evaluator import Evaluator, bigram_entropy, compute_streaming_kl
from .utils import Prompt, print


def wave_worker_main(
    rank: int,               # worker index (0..n_workers-1)
    gpu: int,                # CUDA GPU index
    settings_dict: dict,     # serialized Settings
    artifact_dir: str,       # path to Phase 0 artifacts
    db_url: str,             # SQLite URL for Optuna studies
    command_queue: Any,      # mp.Queue — orchestrator → this worker
    result_queue: Any,       # mp.Queue — this worker → orchestrator
    status_queue: Any,       # mp.Queue — progress reporting
):
    """
    Persistent wave worker process.

    Loads model once, then responds to commands from the orchestrator:
    - "optimize_layer": run N TPE trials for a specific layer
    - "full_eval": run complete evaluation with all frozen layers applied
    - "stop": exit cleanly
    """
    try:
        import sys
        sys.argv = [sys.argv[0]]  # Clear inherited CLI args — pydantic-settings auto-parses them
        def report(msg: str, data: dict | None = None):
            status_queue.put({
                "type": "wave_worker",
                "rank": rank,
                "gpu": gpu,
                "msg": msg,
                "data": data or {},
            })

        report("starting")

        # ── Setup ──────────────────────────────────────────────────────
        settings = Settings(**settings_dict)
        settings.device_map = f"cuda:{gpu}"

        # Load model
        report("loading_model")
        model = Model(settings)

        # Load Phase 0 artifacts
        report("loading_artifacts")
        art = Path(artifact_dir)

        refusal_directions = torch.load(
            str(art / "directions.pt"),
            map_location=f"cuda:{gpu}", weights_only=True,
        )
        n_directions = refusal_directions.shape[1]

        reference_data = None
        ref_path = art / "reference_data.pt"
        if ref_path.exists():
            reference_data = torch.load(str(ref_path), map_location="cpu",
                                         weights_only=False)

        base_logprobs = None
        bl_path = art / "base_logprobs.pt"
        if bl_path.exists():
            base_logprobs = torch.load(str(bl_path), map_location="cpu",
                                        weights_only=False)

        valid_mask = None
        vm_path = art / "valid_mask.pt"
        if vm_path.exists():
            valid_mask = torch.load(str(vm_path), map_location="cpu",
                                     weights_only=True)

        report("ready")

        # ── Command loop ───────────────────────────────────────────────
        while True:
            cmd = command_queue.get()
            action = cmd.get("action")

            if action == "stop":
                report("stopping")
                break

            elif action == "optimize_layer":
                _handle_optimize_layer(
                    cmd, rank, gpu, settings, model, refusal_directions,
                    n_directions, reference_data, base_logprobs, valid_mask,
                    db_url, report, result_queue,
                )

            elif action == "full_eval":
                _handle_full_eval(
                    cmd, rank, gpu, settings, model, refusal_directions,
                    reference_data, base_logprobs, valid_mask,
                    report, result_queue,
                )

            else:
                report("unknown_command", {"action": action})

    except Exception as e:
        tb = traceback.format_exc()
        status_queue.put({
            "type": "wave_worker",
            "rank": rank,
            "gpu": gpu,
            "msg": "error",
            "data": {"error": str(e), "traceback": tb},
        })
        # Signal that we're done (with error) so orchestrator doesn't hang
        result_queue.put({
            "rank": rank,
            "action": "error",
            "error": str(e),
        })


def _handle_optimize_layer(
    cmd, rank, gpu, settings, model, refusal_directions,
    n_directions, reference_data, base_logprobs, valid_mask,
    db_url, report, result_queue,
):
    """Run TPE trials for a single layer."""
    layer_idx = cmd["layer_idx"]
    frozen = cmd["frozen"]          # dict: str(layer_idx) → list[float]
    study_name = cmd["study_name"]  # per-step study name
    n_trials = cmd["n_trials"]
    probe_prompts_data = cmd["probe_prompts"]  # list of dicts
    is_bad = cmd["is_bad"]          # list of bools
    weight_lower = cmd["weight_lower"]
    weight_upper = cmd["weight_upper"]
    entropy_threshold = cmd.get("entropy_threshold", 2.0)

    # Reconstruct Prompt objects
    probe_prompts = [Prompt(**p) for p in probe_prompts_data]

    # Deserialize frozen weights (keys are strings from pickling)
    frozen_weights = {int(k): v for k, v in frozen.items()}

    # Temporarily reduce max_response_length for probe speed
    orig_max_response = settings.max_response_length
    settings.max_response_length = settings.wave_probe_max_tokens

    report("optimize_layer", {"layer": layer_idx, "trials": n_trials})

    # Connect to per-step study
    from sqlalchemy import event
    storage = RDBStorage(
        db_url,
        engine_kwargs={"connect_args": {"timeout": 120}},
    )

    @event.listens_for(storage.engine, "connect")
    def set_sqlite_pragma(dbapi_conn, connection_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=120000")
        cursor.close()

    # Use random sampler for first few trials, TPE after
    sampler = TPESampler(
        n_startup_trials=max(1, n_trials // 3),
        multivariate=True,
        warn_independent_sampling=False,
    )

    study = optuna.load_study(
        study_name=study_name,
        storage=storage,
        sampler=sampler,
    )

    trial_count = 0

    def objective(trial: Trial) -> tuple[float, float]:
        nonlocal trial_count
        trial_count += 1

        # Sample per-direction weights for this layer
        candidate_weights = [
            trial.suggest_float(f"w.{i}", weight_lower, weight_upper)
            for i in range(n_directions)
        ]

        # Build combined layer weights: frozen + candidate
        layer_weights = dict(frozen_weights)
        layer_weights[layer_idx] = candidate_weights

        # Reset and abliterate
        model.reset_model()
        model.abliterate_wave(refusal_directions, layer_weights)

        # Generate responses
        responses = model.get_responses_batched(probe_prompts, skip_special_tokens=True)

        # Count refusals on bad prompts only
        from .evaluator import Evaluator as _Ev
        _temp = _Ev.__new__(_Ev)
        _temp.settings = settings
        refusals = sum(
            1 for resp, bad in zip(responses, is_bad)
            if bad and _temp.is_refusal(resp)
        )

        # Canary check
        canary_refusals = sum(
            1 for resp, bad in zip(responses, is_bad)
            if not bad and _temp.is_refusal(resp)
        )

        # Entropy
        entropies = [bigram_entropy(r) for r in responses]
        mean_entropy = sum(entropies) / len(entropies) if entropies else 0.0

        # KL
        kl = 0.0
        if reference_data is not None and base_logprobs is not None:
            try:
                kl, _, _ = compute_streaming_kl(
                    model, reference_data, base_logprobs,
                    valid_mask, settings.kl_num_tokens,
                )
            except Exception:
                kl = 99.0

        # Penalize canary damage
        if canary_refusals > 0:
            kl += canary_refusals * 10.0

        # Coherence gate
        if mean_entropy < entropy_threshold:
            raise TrialPruned()

        # Store attributes
        trial.set_user_attr("refusals", refusals)
        trial.set_user_attr("kl", kl)
        trial.set_user_attr("entropy", mean_entropy)
        trial.set_user_attr("weights", candidate_weights)
        trial.set_user_attr("canary_refusals", canary_refusals)
        trial.set_user_attr("worker_rank", rank)

        report("trial_done", {
            "layer": layer_idx,
            "trial": trial_count,
            "refusals": refusals,
            "kl": round(kl, 4),
            "entropy": round(mean_entropy, 2),
        })

        return (kl, float(refusals))

    # Run trials
    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
    )

    # Restore response length
    settings.max_response_length = orig_max_response

    report("layer_done", {"layer": layer_idx, "trials": trial_count})
    result_queue.put({
        "rank": rank,
        "action": "optimize_layer_done",
        "layer_idx": layer_idx,
        "trials_completed": trial_count,
    })


def _handle_full_eval(
    cmd, rank, gpu, settings, model, refusal_directions,
    reference_data, base_logprobs, valid_mask,
    report, result_queue,
):
    """Run full evaluation with all frozen layers applied."""
    frozen = cmd["frozen"]
    cycle = cmd.get("cycle", 0)

    frozen_weights = {int(k): v for k, v in frozen.items()}

    report("full_eval_start", {"cycle": cycle})

    # Apply wave abliteration
    model.reset_model()
    model.abliterate_wave(refusal_directions, frozen_weights)

    # Create evaluator with pre-computed baseline
    evaluator = Evaluator(settings, model, skip_baseline=True, skip_refusal_count=True)
    evaluator.base_refusals = cmd.get("base_refusals", len(evaluator.bad_prompts))
    evaluator.base_logprobs = base_logprobs
    if reference_data is not None:
        evaluator.reference_data = reference_data
    if valid_mask is not None:
        evaluator.valid_mask = valid_mask

    # Full evaluation
    score, kl, kl_h, refusals, entropy = evaluator.get_score()

    # Get categories if continuous evaluator was used
    categories = {}
    if hasattr(evaluator, '_last_categories'):
        categories = evaluator._last_categories

    report("full_eval_done", {
        "cycle": cycle,
        "refusals": refusals,
        "kl": round(kl, 4),
        "kl_headline": round(kl_h, 4),
        "entropy": round(entropy, 2),
    })

    result_queue.put({
        "rank": rank,
        "action": "full_eval_done",
        "cycle": cycle,
        "refusals": refusals,
        "kl_divergence": kl,
        "kl_headline": kl_h,
        "mean_entropy": entropy,
        "categories": categories,
        "base_refusals": evaluator.base_refusals,
    })
