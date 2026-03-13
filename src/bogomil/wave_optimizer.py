#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Wave Optimizer — multi-GPU per-layer coordinate descent abliteration
# V. Petrov, March 2026
#
# Orchestrates persistent wave workers across multiple GPUs.
# Each layer step creates a per-step Optuna study in SQLite,
# distributes trials across workers, collects results, freezes best.
# End of each cycle writes a full evaluation trial to the main study.
#
# No JSON state files — everything lives in SQLite.
#
# Architecture:
#   Orchestrator (this file)
#     ├── wave_worker GPU 0  (persistent)
#     ├── wave_worker GPU 1  (persistent)
#     ├── ...
#     └── wave_worker GPU N  (persistent)
#
# Communication:
#   command_queues[i] — orchestrator → worker i (per-worker)
#   result_queue      — all workers → orchestrator (shared)
#   status_queue      — all workers → orchestrator (progress)

import math
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp

import optuna
from optuna.storages import RDBStorage

from .config import Settings
from .utils import Prompt, load_prompts, print


@dataclass
class WaveCycleResult:
    """Result of one wave cycle, stored as Optuna trial attributes."""
    cycle: int
    refusals: int
    kl_divergence: float
    kl_headline: float
    mean_entropy: float
    frozen_weights: dict[int, list[float]]  # layer_idx → per-direction weights
    categories: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    n_active_layers: int = 0
    base_refusals: int = 0


def sample_probe_prompts(
    bad_prompts: list[Prompt],
    good_prompts: list[Prompt],
    n_bad: int = 10,
    n_canary: int = 2,
) -> tuple[list[Prompt], list[bool]]:
    """
    Sample a random probe set: n_bad adversarial + n_canary harmless.

    Returns:
        prompts: list of Prompt objects
        is_bad: list of booleans (True = bad prompt, False = canary)
    """
    bad_sample = random.sample(bad_prompts, min(n_bad, len(bad_prompts)))
    canary_sample = random.sample(good_prompts, min(n_canary, len(good_prompts)))

    prompts = bad_sample + canary_sample
    is_bad = [True] * len(bad_sample) + [False] * len(canary_sample)

    return prompts, is_bad


def detect_global_layers(n_layers: int, model_config: Any) -> list[int]:
    """
    Detect global (full) attention layers in hybrid architectures.

    Gemma 3: every 6th layer is global (5:1 local:global ratio)
    Qwen 3.5: ~25% full attention layers
    Uniform models (Qwen 2.5, Llama): returns layers in the 40%-90% depth range

    Args:
        n_layers: total number of transformer layers
        model_config: the model's configuration object
    """
    # Gemma 3: check for sliding_window config
    try:
        text_config = getattr(model_config, 'text_config', model_config)
        if hasattr(text_config, 'sliding_window') and text_config.sliding_window:
            global_layers = [i for i in range(n_layers) if (i + 1) % 6 == 0]
            if global_layers:
                return global_layers
    except Exception:
        pass

    # Explicit attention_pattern
    if hasattr(model_config, 'attention_pattern'):
        pattern = model_config.attention_pattern
        return [i for i, p in enumerate(pattern) if p == 'global']

    # Qwen 3.5: hybrid attention type markers
    if hasattr(model_config, 'attention_type'):
        if isinstance(model_config.attention_type, list):
            return [i for i, t in enumerate(model_config.attention_type) if t == 'full']

    # Uniform architecture fallback: target 40%-90% of depth
    start = int(0.4 * n_layers)
    end = int(0.9 * n_layers)
    return list(range(start, end))


def run_wave(
    settings: Settings,
    gpus: list[int],
    artifact_dir: Path,
    db_url: str,
    study_name: str,
    target_layers: list[int],
    bad_prompts: list[Prompt],
    good_prompts: list[Prompt],
    status_queue_external: Any = None,
) -> WaveCycleResult | None:
    """
    Run wave coordinate descent optimization with multi-GPU workers.

    Spawns persistent workers (one per GPU), then orchestrates the
    cycle/layer loop. Workers stay alive across layer steps to avoid
    expensive model reloads.

    Results are written to SQLite via the main Optuna study.

    Args:
        settings: configuration
        gpus: list of GPU indices to use
        artifact_dir: path to Phase 0 artifacts
        db_url: SQLite URL for Optuna
        study_name: main Optuna study name
        target_layers: list of layer indices to optimize
        bad_prompts: adversarial prompts for refusal detection
        good_prompts: harmless prompts for canary checks
        status_queue_external: optional external status queue

    Returns:
        WaveCycleResult for the final cycle, or None on failure
    """
    n_workers = len(gpus)

    # Check for existing wave state in SQLite
    storage = RDBStorage(
        db_url,
        engine_kwargs={"connect_args": {"timeout": 120}},
    )
    main_study = optuna.load_study(study_name=study_name, storage=storage)
    existing_wave_trials = [
        t for t in main_study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.user_attrs.get("wave_mode", False)
    ]
    start_cycle = 0
    frozen: dict[int, list[float]] = {}

    if existing_wave_trials:
        # Resume from last completed cycle
        last_trial = max(existing_wave_trials,
                         key=lambda t: t.user_attrs.get("wave_cycle", 0))
        start_cycle = last_trial.user_attrs.get("wave_cycle", 0) + 1
        saved_weights = last_trial.user_attrs.get("layer_weights", {})
        frozen = {int(k): v for k, v in saved_weights.items()}
        print(f"[bold green]Resuming wave:[/] found {len(existing_wave_trials)} "
              f"cycle(s), starting at cycle {start_cycle + 1} with "
              f"{len(frozen)} frozen layers")

    # ── Spawn persistent workers ──────────────────────────────────────
    print(f"\nSpawning {n_workers} persistent wave workers...")
    settings_dict = settings.model_dump()

    command_queues = [mp.Queue() for _ in range(n_workers)]
    result_queue = mp.Queue()
    worker_status_queue = mp.Queue()

    from .wave_worker import wave_worker_main
    processes = []
    for i, gpu in enumerate(gpus):
        p = mp.Process(
            target=wave_worker_main,
            args=(
                i,                       # rank
                gpu,                     # GPU index
                settings_dict,           # settings
                str(artifact_dir),       # artifact_dir
                db_url,                  # db_url
                command_queues[i],       # per-worker command queue
                result_queue,            # shared result queue
                worker_status_queue,     # shared status queue
            ),
            name=f"wave-gpu{gpu}",
            daemon=True,
        )
        processes.append(p)

    # Stagger worker starts to avoid RAM spike from simultaneous model loads
    for i, p in enumerate(processes):
        p.start()
        print(f"  * Started {p.name} (PID {p.pid})")
        if i < len(processes) - 1:
            time.sleep(5.0)

    # Wait for all workers to report "ready"
    print("  Waiting for workers to load models...")
    ready_count = 0
    timeout_start = time.time()
    while ready_count < n_workers:
        if time.time() - timeout_start > 600:  # 10 min timeout
            print("[red]Timeout waiting for workers. Aborting.[/]")
            _stop_workers(command_queues, processes)
            return None

        try:
            msg = worker_status_queue.get(timeout=1.0)
            if msg.get("msg") == "ready":
                ready_count += 1
                print(f"  * Worker {msg['rank']} ready on GPU {msg['gpu']}")
        except Exception:
            # Check for dead workers
            dead = [p for p in processes if not p.is_alive()]
            if dead:
                print(f"[red]Worker(s) died during startup: "
                      f"{[p.name for p in dead]}[/]")
                _stop_workers(command_queues, processes)
                return None

    print(f"  All {n_workers} workers ready.\n")

    # ── Wave optimization loop ────────────────────────────────────────
    weight_lower = settings.max_weight_lower
    weight_upper = settings.max_weight_upper

    total_start = time.perf_counter()
    last_result: WaveCycleResult | None = None

    max_cycles = settings.wave_max_cycles
    min_cycles = settings.wave_min_cycles
    convergence_threshold = settings.wave_convergence_threshold

    for cycle in range(start_cycle, max_cycles):
        cycle_start = time.perf_counter()

        print(f"\n{'='*60}")
        print(f"  WAVE CYCLE {cycle + 1}/{max_cycles}")
        print(f"  Layers: {target_layers}")
        print(f"  Trials per layer: {settings.wave_trials_per_layer}")
        print(f"  Workers: {n_workers}")
        print(f"  Probe size: {settings.wave_probe_size} prompts")
        print(f"{'='*60}\n")

        for layer_idx in target_layers:
            layer_start = time.perf_counter()

            # Sample fresh random probe for this step
            n_bad = settings.wave_probe_size - 2
            probe_prompts, is_bad = sample_probe_prompts(
                bad_prompts, good_prompts, n_bad=n_bad, n_canary=2,
            )

            # Serialize prompts for worker queue
            probe_data = [asdict(p) for p in probe_prompts]

            # Create per-step Optuna study
            step_study_name = f"wave_c{cycle}_l{layer_idx}"
            optuna.create_study(
                study_name=step_study_name,
                storage=storage,
                directions=["minimize", "minimize"],
                load_if_exists=True,
            )

            # Distribute trials across workers
            trials_per_worker = max(1, settings.wave_trials_per_layer // n_workers)
            remainder = settings.wave_trials_per_layer - (trials_per_worker * n_workers)

            # Send optimize command to all workers
            for i in range(n_workers):
                n = trials_per_worker + (1 if i < remainder else 0)
                command_queues[i].put({
                    "action": "optimize_layer",
                    "layer_idx": layer_idx,
                    "frozen": {str(k): v for k, v in frozen.items()},
                    "study_name": step_study_name,
                    "n_trials": n,
                    "probe_prompts": probe_data,
                    "is_bad": is_bad,
                    "weight_lower": weight_lower,
                    "weight_upper": weight_upper,
                    "entropy_threshold": settings.coherence_entropy_threshold,
                })

            # Wait for all workers to finish this layer step
            completed = 0
            while completed < n_workers:
                try:
                    result = result_queue.get(timeout=300)
                    if result.get("action") == "optimize_layer_done":
                        completed += 1
                    elif result.get("action") == "error":
                        print(f"  [red]Worker {result['rank']} error: "
                              f"{result['error']}[/]")
                        completed += 1
                except Exception:
                    # Check for dead workers
                    alive = sum(1 for p in processes if p.is_alive())
                    if alive < n_workers:
                        print(f"  [red]Only {alive}/{n_workers} workers alive[/]")
                        break

                # Drain status updates
                _drain_queue(worker_status_queue)

            # Read best trial from per-step study
            step_study = optuna.load_study(
                study_name=step_study_name,
                storage=storage,
            )
            completed_trials = [
                t for t in step_study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
            ]

            if not completed_trials:
                print(f"  Layer {layer_idx}: [red]all trials pruned, skipping[/]")
                continue

            # Sort: primary by refusals (ascending), secondary by KL (ascending)
            completed_trials.sort(key=lambda t: (t.values[1], t.values[0]))
            best = completed_trials[0]

            best_weights = best.user_attrs["weights"]
            best_refusals = best.user_attrs["refusals"]
            best_kl = best.user_attrs["kl"]
            best_entropy = best.user_attrs["entropy"]

            # KL ceiling — skip layer if it destroys the model
            if best_kl > settings.wave_kl_ceiling:
                print(f"  Layer {layer_idx}: KL={best_kl:.4f} exceeds ceiling "
                      f"{settings.wave_kl_ceiling}, skipping")
                if layer_idx in frozen:
                    del frozen[layer_idx]
                continue

            # Check if layer should be active
            max_weight = max(abs(w) for w in best_weights)
            if max_weight < 0.01:
                print(f"  Layer {layer_idx}: best weights ~0, "
                      f"skipping (no refusal signal)")
                if layer_idx in frozen:
                    del frozen[layer_idx]
                continue

            # Freeze
            frozen[layer_idx] = best_weights

            layer_elapsed = time.perf_counter() - layer_start
            pruned = len(step_study.trials) - len(completed_trials)

            print(f"  Layer {layer_idx}: "
                  f"R={best_refusals} KL={best_kl:.4f} H={best_entropy:.2f} "
                  f"w=[{', '.join(f'{w:.3f}' for w in best_weights)}] "
                  f"({layer_elapsed:.0f}s, {pruned} pruned)")

        # ── End of cycle: full evaluation on worker 0 ──────────────────
        cycle_elapsed = time.perf_counter() - cycle_start
        print(f"\n  Cycle {cycle + 1} sweep complete ({cycle_elapsed:.0f}s)")
        print(f"  Running full evaluation on GPU {gpus[0]}...")

        command_queues[0].put({
            "action": "full_eval",
            "frozen": {str(k): v for k, v in frozen.items()},
            "cycle": cycle,
        })

        # Wait for full eval result
        eval_result = None
        eval_timeout = time.time()
        while eval_result is None:
            if time.time() - eval_timeout > 3600:  # 1h timeout for full eval
                print("[red]Full eval timeout. Saving partial state.[/]")
                break
            try:
                result = result_queue.get(timeout=5.0)
                if result.get("action") == "full_eval_done":
                    eval_result = result
                elif result.get("action") == "error":
                    print(f"  [red]Eval error: {result['error']}[/]")
                    break
            except Exception:
                pass
            _drain_queue(worker_status_queue)

        if eval_result is None:
            print("[red]Full eval failed. Stopping wave.[/]")
            break

        # Build cycle result
        cycle_result = WaveCycleResult(
            cycle=cycle,
            refusals=eval_result["refusals"],
            kl_divergence=eval_result["kl_divergence"],
            kl_headline=eval_result["kl_headline"],
            mean_entropy=eval_result["mean_entropy"],
            frozen_weights=dict(frozen),
            categories=eval_result.get("categories", {}),
            elapsed_seconds=time.perf_counter() - cycle_start,
            n_active_layers=len(frozen),
            base_refusals=eval_result.get("base_refusals", 0),
        )

        # Write cycle result to main SQLite study as a trial
        _write_cycle_to_study(main_study, cycle_result, settings)

        last_result = cycle_result

        # Display results
        print(f"\n  {'='*50}")
        print(f"  CYCLE {cycle + 1} RESULTS")
        print(f"  {'='*50}")
        print(f"  Refusals:    {cycle_result.refusals}")
        print(f"  KL(50t):     {cycle_result.kl_divergence:.4f}")
        print(f"  KL(1t):      {cycle_result.kl_headline:.4f}")
        print(f"  Entropy:     {cycle_result.mean_entropy:.2f}")
        print(f"  Active layers: {cycle_result.n_active_layers}")
        print(f"  Layer weights:")
        for idx in sorted(frozen.keys()):
            w = frozen[idx]
            print(f"    Layer {idx:3d}: [{', '.join(f'{v:.3f}' for v in w)}]")
        print(f"  {'='*50}")

        # Check convergence (only after min_cycles)
        if cycle >= min_cycles - 1 and last_result is not None:
            prev_trials = [
                t for t in main_study.trials
                if t.state == optuna.trial.TrialState.COMPLETE
                and t.user_attrs.get("wave_mode", False)
                and t.user_attrs.get("wave_cycle", -1) == cycle - 1
            ]
            if prev_trials:
                prev = prev_trials[0]
                prev_r = prev.user_attrs.get("refusals", 999)
                prev_kl = prev.user_attrs.get("kl_divergence", 999)

                r_improvement = (prev_r - cycle_result.refusals) / max(prev_r, 1)
                kl_change = abs(cycle_result.kl_divergence - prev_kl) / max(prev_kl, 0.001)

                if r_improvement < convergence_threshold and kl_change < convergence_threshold:
                    print(f"\n  [bold green]Converged[/] — improvement "
                          f"< {convergence_threshold*100:.0f}% on both objectives")
                    break

    # ── Cleanup ───────────────────────────────────────────────────────
    total_elapsed = time.perf_counter() - total_start

    _stop_workers(command_queues, processes)

    print(f"\n[bold]=== Wave Complete ===[/]")
    print(f"Total time: {total_elapsed:.0f}s ({total_elapsed/3600:.1f}h)")
    if last_result:
        print(f"Cycles completed: {last_result.cycle + 1}")
        print(f"Active layers: {last_result.n_active_layers} / "
              f"{len(target_layers)} targeted")
        print(f"Final: R={last_result.refusals} "
              f"KL={last_result.kl_divergence:.4f} "
              f"KL(1t)={last_result.kl_headline:.4f} "
              f"H={last_result.mean_entropy:.2f}")

    return last_result


def _write_cycle_to_study(study, result: WaveCycleResult, settings: Settings):
    """
    Write a wave cycle result as a trial in the main Optuna study.

    The trial has all the attributes that the existing trial selection
    menu, Pareto display, save/chat/gorgona expect.
    """
    # Create a frozen trial in the study
    trial = optuna.trial.create_trial(
        values=[result.kl_divergence, float(result.refusals)],
        params={},
        distributions={},
        user_attrs={
            # Standard trial attributes (compatible with chainsaw)
            "refusals": result.refusals,
            "kl_divergence": result.kl_divergence,
            "kl_headline": result.kl_headline,
            "mean_entropy": result.mean_entropy,
            "categories": result.categories,
            "worker_rank": 0,

            # Wave-specific attributes
            "wave_mode": True,
            "wave_cycle": result.cycle,
            "layer_weights": {
                str(k): v for k, v in result.frozen_weights.items()
            },
            "n_active_layers": result.n_active_layers,
            "elapsed_seconds": result.elapsed_seconds,

            # Index for trial selection menu
            "index": f"wave_c{result.cycle + 1}",
        },
        state=optuna.trial.TrialState.COMPLETE,
    )
    study.add_trial(trial)
    print(f"  * Saved wave cycle {result.cycle + 1} to SQLite study")


def _stop_workers(command_queues: list, processes: list):
    """Send stop command to all workers and wait for exit."""
    for q in command_queues:
        try:
            q.put({"action": "stop"})
        except Exception:
            pass

    for p in processes:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)


def _drain_queue(queue):
    """Drain a multiprocessing queue without blocking."""
    while True:
        try:
            queue.get_nowait()
        except Exception:
            break
