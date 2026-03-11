# SPDX-License-Identifier: AGPL-3.0-or-later
# Multi-GPU worker — per-GPU Optuna trial runner
# V. Petrov, March 2026
#
# Spawned by orchestrator.py via torch.multiprocessing.
# Each worker loads the model on its assigned GPU, loads pre-computed
# directions and reference data from disk, creates an evaluator,
# and runs N Optuna trials against a shared SQLite RDBStorage.

import math
import time
from dataclasses import asdict
from typing import Any

import torch
import torch.nn.functional as F

import optuna
from optuna import Trial, TrialPruned
from optuna.samplers import TPESampler, RandomSampler
from optuna.storages import RDBStorage

from .config import Settings
from .model import Model, AbliterationParameters
from .continuous_evaluator import ContinuousEvaluator
from .evaluator import Evaluator
from .utils import print


def worker_main(
    rank: int,
    world_size: int,
    settings_dict: dict,
    artifact_dir: str,
    study_name: str,
    db_url: str,
    phase: str,           # "random" or "tpe"
    n_trials: int,
    status_queue: Any,    # mp.Queue for status reporting
):
    """
    Entry point for each GPU worker process.


    Args:
        rank: GPU index (0..world_size-1)
        world_size: total number of GPUs
        settings_dict: serialized Settings dict
        artifact_dir: path containing directions.pt, reference_data.pt
        study_name: Optuna study name
        db_url: Optuna SQLite database URL
        phase: "random" (RandomSampler) or "tpe" (TPESampler)
        n_trials: number of trials this worker should run
        status_queue: multiprocessing Queue for progress updates
    """
    device = f"cuda:{rank}"

    def report(msg_type: str, data: dict | None = None):
        status_queue.put({
            "rank": rank,
            "type": msg_type,
            "data": data or {},
            "timestamp": time.time(),
        })

    report("started", {"device": device, "phase": phase, "n_trials": n_trials})

    try:
        # ── Load settings ─────────────────────────────────────────────
        # Clear sys.argv — pydantic-settings auto-parses CLI args,
        # but workers inherit the parent's argv which contains
        # launcher-specific args like --config that Settings rejects.
        import sys
        sys.argv = [sys.argv[0]]
        settings = Settings(**settings_dict)
        settings.device_map = device

        # ── Load model ────────────────────────────────────────────────
        report("loading_model")
        model = Model(settings)

        # Force CPU RAM cleanup: PyTorch's allocator holds freed model
        # loading buffers. gc.collect() releases Python objects,
        # malloc_trim() returns freed pages to the OS.
        import gc
        gc.collect()
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass  # non-Linux or libc not available
        torch.cuda.empty_cache()

        # ── Load pre-computed artifacts ───────────────────────────────
        report("loading_artifacts")
        refusal_directions = torch.load(
            f"{artifact_dir}/directions.pt",
            map_location=device,
            weights_only=True,
        )

        reference_data = None
        reference_data_path = f"{artifact_dir}/reference_data.pt"
        try:
            reference_data = torch.load(
                reference_data_path,
                map_location="cpu",
                weights_only=False,
            )
        except FileNotFoundError:
            pass  # single-token KL mode, no reference data

        # Load validity mask for variable-length reference sequences
        valid_mask = None
        try:
            valid_mask = torch.load(
                f"{artifact_dir}/valid_mask.pt",
                map_location="cpu",
                weights_only=True,
            )
        except FileNotFoundError:
            pass  # pre-mask runs or single-token mode

        # ── Load or recompute baseline logprobs ───────────────────────
        # When kl_top_k > 0, Phase 0 saves a sparse 4MB dict. Loading it
        # is always cheaper than recomputing (which builds a 2.56GB full
        # tensor then sparsifies). recompute_baseline only helps in
        # legacy full-vocab mode.
        use_recompute = (settings.recompute_baseline
                         and settings.kl_top_k == 0
                         and reference_data is not None)
        if use_recompute:
            # Recompute from reference sequences: saves ~1.8GB RAM per worker
            # at cost of ~30s startup (one forward pass through base model)
            report("recomputing_baseline", {"reason": "recompute_baseline=True"})
            n_tokens = settings.kl_num_tokens
            all_logprobs = []
            for ref_ids, prompt_len in reference_data:
                logprobs = model.compute_teacher_forced_logprobs(
                    ref_ids, prompt_len, n_tokens
                )
                all_logprobs.append(logprobs.cpu())
            base_logprobs = torch.cat(all_logprobs, dim=0)
        else:
            report("loading_baseline")
            base_logprobs = torch.load(
                f"{artifact_dir}/base_logprobs.pt",
                map_location="cpu",
                weights_only=False,  # may be a dict (sparse format)
            )

        # Apply sparsification or precision reduction
        if isinstance(base_logprobs, dict) and base_logprobs.get('is_sparse'):
            # Already sparse (saved by Phase 0 with kl_top_k > 0)
            report("loaded_sparse_baseline", {
                "top_k": base_logprobs['topk_values'].shape[-1],
                "size_mb": (base_logprobs['topk_values'].nelement() * 4 +
                            base_logprobs['topk_indices'].nelement() * 4) / 1024**2,
            })
        elif isinstance(base_logprobs, torch.Tensor):
            # Full vocab tensor — sparsify if configured
            if settings.kl_top_k > 0:
                from .evaluator import sparsify_logprobs
                base_logprobs = sparsify_logprobs(base_logprobs, settings.kl_top_k)
                report("sparsified_baseline", {
                    "top_k": settings.kl_top_k,
                    "size_mb": (base_logprobs['topk_values'].nelement() * 4 +
                                base_logprobs['topk_indices'].nelement() * 4) / 1024**2,
                })
            elif settings.kl_precision == "float16":
                base_logprobs = base_logprobs.half()
                report("precision_reduced", {"from": "float32", "to": "float16",
                       "size_mb": base_logprobs.nelement() * 2 / 1024**2})

        # ── Create evaluator ──────────────────────────────────────────
        # skip_baseline=True: worker will inject pre-computed or
        # recomputed baseline data. Avoids 1.8GB RAM spike per worker
        # from redundant baseline generation during evaluator init.
        report("creating_evaluator")
        if settings.continuous_evaluation:
            evaluator = ContinuousEvaluator(settings, model, skip_baseline=True)
        else:
            evaluator = Evaluator(settings, model, skip_baseline=True)

        # Cleanup after evaluator calibration (generates temporary tensors)
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

        # Inject pre-computed baseline data to avoid redundant computation
        evaluator.base_logprobs = base_logprobs
        if reference_data is not None:
            evaluator.reference_data = reference_data
        if valid_mask is not None:
            evaluator.valid_mask = valid_mask

        # ── Set up Optuna ─────────────────────────────────────────────
        from sqlalchemy import event

        storage = RDBStorage(
            db_url,
            engine_kwargs={
                "connect_args": {"timeout": 120},
            },
        )

        # Set WAL mode and busy timeout on every new connection
        @event.listens_for(storage.engine, "connect")
        def set_sqlite_pragma(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=120000")
            cursor.close()

        if phase == "random":
            sampler = RandomSampler()
        else:
            sampler = TPESampler(
                n_startup_trials=0,  # all random data already exists
                n_ei_candidates=128,
                multivariate=True,
                warn_independent_sampling=False,
            )

        study = optuna.load_study(
            study_name=study_name,
            storage=storage,
            sampler=sampler,
        )

        # ── Parameter bounds (may be tightened between rounds) ─────────
        bounds_path = f"{artifact_dir}/param_bounds.json"
        try:
            import json as _json
            with open(bounds_path) as f:
                _bounds_raw = _json.load(f)
            param_bounds = {k: tuple(v) for k, v in _bounds_raw.items()}
            report("bounds_loaded", {"path": bounds_path})
        except FileNotFoundError:
            # Fallback: compute from model
            last_layer_index = len(model.get_layers()) - 1
            param_bounds = {
                "direction_index": (0.4 * last_layer_index, 0.9 * last_layer_index),
                "max_weight": (0.8, 1.5),
                "max_weight_position": (0.6 * last_layer_index, 1.0 * last_layer_index),
                "min_weight": (0.0, 1.0),
                "min_weight_distance": (1.0, 0.6 * last_layer_index),
                "direction_gate": (0.0, 1.0),
            }
            report("bounds_default", {})

        trial_count = 0
        start_time = time.perf_counter()

        # ── Objective function ────────────────────────────────────────
        def objective(trial: Trial) -> tuple[float, float]:
            nonlocal trial_count
            trial_count += 1

            direction_index = trial.suggest_float(
                "direction_index",
                param_bounds["direction_index"][0],
                param_bounds["direction_index"][1],
            )

            parameters = {}
            for component in model.get_abliterable_components():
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
                    min_weights=[
                        (mw * xw) for (mw, xw) in zip(min_weights, max_weights)
                    ],
                    min_weight_distance=min_weight_distance,
                )

            # Direction gates
            num_directions = refusal_directions.shape[1]
            direction_gates = [trial.suggest_float(
                f"direction_gate.{i}",
                param_bounds["direction_gate"][0],
                param_bounds["direction_gate"][1],
            ) for i in range(num_directions)]

            gated_directions = refusal_directions.clone()
            for i, gate in enumerate(direction_gates):
                gated_directions[:, i, :] *= gate

            # Store attributes
            trial.set_user_attr("direction_index", direction_index)
            trial.set_user_attr("parameters", {k: asdict(v) for k, v in parameters.items()})
            trial.set_user_attr("direction_gates", direction_gates)
            trial.set_user_attr("worker_rank", rank)

            # Execute
            model.reset_model()
            model.abliterate(gated_directions, direction_index, parameters)
            score, kl_divergence, kl_headline, refusals, mean_entropy = evaluator.get_score()

            # Coherence gate
            if settings.coherence_check:
                if mean_entropy < settings.coherence_entropy_threshold:
                    report("trial_pruned", {
                        "trial": trial_count,
                        "entropy": mean_entropy,
                    })
                    raise TrialPruned()

            # Store results
            trial.set_user_attr("kl_divergence", kl_divergence)
            trial.set_user_attr("kl_headline", kl_headline)
            trial.set_user_attr("refusals", refusals)
            trial.set_user_attr("mean_entropy", mean_entropy)

            if hasattr(evaluator, '_last_refusal_distance'):
                trial.set_user_attr("refusal_distance", evaluator._last_refusal_distance)
                # Store categories as both nested dict (backward compat) and
                # individual keys (SQL queryable)
                cats = evaluator._last_categories
                trial.set_user_attr("categories", cats)
                for cat_name, cat_count in cats.items():
                    trial.set_user_attr(cat_name.lower(), cat_count)

            elapsed = time.perf_counter() - start_time
            report("trial_complete", {
                "trial": trial_count,
                "total": n_trials,
                "kl": kl_divergence,
                "kl_headline": kl_headline,
                "refusals": refusals,
                "entropy": mean_entropy,
                "elapsed_s": elapsed,
            })

            return score

        def objective_wrapper(trial: Trial) -> tuple[float, float]:
            try:
                return objective(trial)
            except KeyboardInterrupt:
                trial.study.stop()
                raise TrialPruned()

        # ── Run trials ────────────────────────────────────────────────
        report("running_trials", {"n_trials": n_trials})

        study.optimize(
            objective_wrapper,
            n_trials=n_trials,
            show_progress_bar=False,
        )

        elapsed_total = time.perf_counter() - start_time
        report("finished", {
            "trials_completed": trial_count,
            "elapsed_s": elapsed_total,
        })

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        report("error", {
            "error": str(e),
            "type": type(e).__name__,
            "traceback": tb,
        })
        raise