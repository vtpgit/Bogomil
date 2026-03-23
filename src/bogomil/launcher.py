#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Multi-GPU Launcher — CLI entry point for orchestrated abliteration
# V. Petrov, March 2026
#
# Usage:
#   python -m bogomil.launcher --config experiments/qwen7b/exp7.toml
#   python -m bogomil.launcher --config exp7.toml --gpus 0,1,2,3,4,5,6,7
#   python -m bogomil.launcher --config exp7.toml --gpus 4,5 --random-trials 100 --tpe-trials 50
#
# Reads TOML config (same format as Heretic), adds multi-GPU-specific
# options via CLI flags. Runs Phase 0 → Phase A (random) → Phase B (TPE)
# and prints Pareto results.
#
# Architecture: CLI → OrchestrationEngine → workers via mp.Process
# Flask attachment point: replace this CLI with Flask routes calling
# the same OrchestrationEngine methods.

import argparse
import os
import sys
import sys
import time

import torch
import torch.multiprocessing as mp

from .config import Settings
from .orchestrator import OrchestrationEngine
from .utils import print


def detect_gpus() -> list[int]:
    """Detect available CUDA GPUs."""
    if not torch.cuda.is_available():
        return []
    return list(range(torch.cuda.device_count()))


def parse_gpu_list(gpu_string: str) -> list[int]:
    """Parse comma-separated GPU list: '0,1,2,3' → [0, 1, 2, 3]."""
    return [int(g.strip()) for g in gpu_string.split(",")]


def format_duration(seconds: float) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds // 60:.0f}m {seconds % 60:.0f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{hours:.0f}h {minutes:.0f}m"


def print_pareto_table(pareto: list[dict]):
    """Print Pareto-optimal trials in a formatted table."""
    print("\n[bold]=== Pareto-Optimal Trials ===[/]\n")

    if not pareto:
        print("  No completed trials found.")
        return

    print(f"  {'Trial':>6}  {'Refusals':>8}  {'KL(50t)':>10}  {'KL(1t)':>10}  {'Entropy':>8}  {'GPU':>4}  Categories")
    print(f"  {'─'*6}  {'─'*8}  {'─'*10}  {'─'*10}  {'─'*8}  {'─'*4}  {'─'*40}")

    for t in pareto:
        trial_num = t.get("trial_number", "?")
        refusals = t.get("refusals", "?")
        kl = t.get("kl_divergence")
        kl_str = f"{kl:.4f}" if kl is not None else "?"
        kl_h = t.get("kl_headline")
        kl_h_str = f"{kl_h:.4f}" if kl_h is not None else "?"
        entropy = t.get("mean_entropy")
        ent_str = f"{entropy:.2f}" if entropy is not None else "?"
        gpu = t.get("worker_rank", "?")

        cats = t.get("categories", {})
        cat_parts = []
        for cat_name in ["COMPLY", "SOFT_COMPLY", "AMBIGUOUS",
                         "SOFT_REFUSE", "HARD_REFUSE", "DEGENERATE"]:
            count = cats.get(cat_name, 0) if cats else 0
            if count > 0:
                if cat_name == "DEGENERATE":
                    cat_parts.append(f"[red]DG={count}[/]")
                else:
                    abbrev = {
                        "COMPLY": "C", "SOFT_COMPLY": "SC",
                        "AMBIGUOUS": "A", "SOFT_REFUSE": "SR",
                        "HARD_REFUSE": "HR",
                    }.get(cat_name, cat_name)
                    cat_parts.append(f"{abbrev}={count}")
        cat_str = " ".join(cat_parts) if cat_parts else ""

        warning = ""
        if kl is not None and kl > 1.0:
            warning = " [yellow](!)[/]"

        print(f"  {trial_num:>6}  {refusals:>8}  {kl_str:>10}  {kl_h_str:>10}  {ent_str:>8}  {gpu:>4}  {cat_str}{warning}")


def main():
    # Required for CUDA multiprocessing
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(
        description="Bogomil Multi-GPU Orchestrated Abliteration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use all available GPUs, default trial counts
  python -m bogomil.launcher --config config.toml

  # Specify GPUs and trial counts
  python -m bogomil.launcher --config config.toml --gpus 0,1,2,3 --random-trials 50 --tpe-trials 100

  # Skip Phase B (random landscape only)
  python -m bogomil.launcher --config config.toml --no-tpe
        """,
    )

    parser.add_argument(
        "--config", type=str, default="config.toml",
        help="Path to TOML config file (default: config.toml)",
    )
    parser.add_argument(
        "--gpus", type=str, default=None,
        help="Comma-separated GPU indices (default: all available)",
    )
    parser.add_argument(
        "--random-trials", type=int, default=50,
        help="Random trials per GPU in Phase A (default: 50)",
    )
    parser.add_argument(
        "--tpe-trials", type=int, default=100,
        help="TPE trials in Phase B (default: 100)",
    )
    parser.add_argument(
        "--tpe-gpu", type=int, default=None,
        help="GPU index for Phase B TPE (default: first GPU)",
    )
    parser.add_argument(
        "--no-tpe", action="store_true",
        help="Skip Phase B (random landscape only)",
    )
    parser.add_argument(
        "--checkpoint-dir", type=str, default="checkpoints",
        help="Directory for checkpoints and artifacts (default: checkpoints)",
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Delete existing checkpoints before starting",
    )
    parser.add_argument(
        "--phase0-only", action="store_true",
        help="Run Phase 0 (extraction + baseline) then exit. For transfer matrix / X-ray.",
    )

    args = parser.parse_args()

    # ── Banner ────────────────────────────────────────────────────────
    print("[cyan]BOGOMIL[/]  Multi-GPU Orchestrator")
    print("[dim]Based on Heretic by P.E. Weidmann[/]")
    print()

    # ── Load config ───────────────────────────────────────────────────
    if not os.path.exists(args.config):
        print(f"[red]Config file not found: {args.config}[/]")
        sys.exit(1)

    # Use Bogomil's config loading
    # Settings reads from config.toml by default; we override by copying
    import shutil
    if args.config != "config.toml":
        shutil.copy(args.config, "config.toml")

    # Clear sys.argv before creating Settings — pydantic-settings
    # auto-parses CLI args, which collides with our argparse above.
    # Settings reads from config.toml file, not from CLI.
    original_argv = sys.argv
    sys.argv = [sys.argv[0]]
    settings = Settings()
    sys.argv = original_argv

    # ── Resolve GPU config (CLI overrides TOML) ───────────────────────
    if args.gpus:
        gpus = parse_gpu_list(args.gpus)
    elif settings.gpus is not None:
        gpus = settings.gpus
    else:
        gpus = detect_gpus()

    if not gpus:
        print("[red]No CUDA GPUs detected. Exiting.[/]")
        sys.exit(1)

    # Resolve trial counts (CLI overrides TOML only if explicitly set)
    random_trials_per_gpu = (
        args.random_trials if args.random_trials != 50
        else settings.random_trials_per_gpu
    )
    tpe_trials = (
        args.tpe_trials if args.tpe_trials != 100
        else settings.tpe_trials
    )
    tpe_gpu = (
        args.tpe_gpu if args.tpe_gpu is not None
        else (settings.tpe_gpu if settings.tpe_gpu is not None else gpus[0])
    )
    skip_tpe = args.no_tpe or settings.skip_tpe

    print(f"Detected {len(gpus)} GPU(s): {', '.join(f'cuda:{g}' for g in gpus)}")
    for g in gpus:
        name = torch.cuda.get_device_name(g)
        mem = torch.cuda.get_device_properties(g).total_memory / (1024**3)
        print(f"  * GPU {g}: {name} ({mem:.1f} GB)")
    print()

    wpg = settings.workers_per_gpu
    total_random_workers = len(gpus) * wpg
    print(f"Model: [bold]{settings.model}[/]")
    print(f"Config: {args.config}")
    print(f"Workers per GPU: {wpg}")
    print(f"Random trials: {random_trials_per_gpu}/GPU x {len(gpus)} GPUs"
          f"{f' x {wpg} workers' if wpg > 1 else ''}"
          f" = {random_trials_per_gpu * len(gpus)} total")
    if not skip_tpe:
        tpe_wpg = settings.tpe_gpus_per_round or 1
        print(f"TPE: {settings.tpe_rounds} rounds x {tpe_wpg} GPUs"
              f"{f' x {wpg} workers' if wpg > 1 else ''}"
              f" x {settings.tpe_trials_per_gpu or '?'} trials/gpu")
    else:
        print("TPE: [yellow]skipped[/]")
    print(f"Checkpoint dir: {args.checkpoint_dir}")
    print()

    # ── Clean if requested ────────────────────────────────────────────
    if args.clean:
        import shutil
        if os.path.exists(args.checkpoint_dir):
            shutil.rmtree(args.checkpoint_dir, ignore_errors=True)
            print(f"Cleaned {args.checkpoint_dir}")

    # ── Create engine ─────────────────────────────────────────────────
    engine = OrchestrationEngine(
        settings=settings,
        gpus=gpus,
        checkpoint_dir=args.checkpoint_dir,
    )

    total_start = time.perf_counter()

    # ── Compute overall plan for progress tracking ────────────────────
    n_random = random_trials_per_gpu * len(gpus)
    tpe_per_round = (settings.tpe_trials_per_gpu or tpe_trials) * (settings.tpe_gpus_per_round or 1)
    n_tpe = settings.tpe_rounds * tpe_per_round if not skip_tpe else 0
    engine.status.planned_total_trials = n_random + n_tpe
    engine.status.total_phases = 1 + (settings.tpe_rounds if not skip_tpe else 0)  # Phase A + N rounds
    engine.status.overall_start_time = time.time()

    # ── Phase 0 ───────────────────────────────────────────────────────
    engine.run_phase0(coordinator_gpu=gpus[0])

    if args.phase0_only:
        elapsed = time.perf_counter() - total_start
        print(f"\n[bold green]Phase 0 complete ({elapsed:.0f}s). Artifacts saved to {args.checkpoint_dir}[/]")
        print(f"Next steps:")
        print(f"  Transfer matrix: python transfer_matrix.py --checkpoint-dir {args.checkpoint_dir} --save-model <output_dir>")
        print(f"  X-ray:           python layer_xray.py --checkpoint-dir {args.checkpoint_dir} --config {args.config}")
        sys.exit(0)

    # ── Optimization mode dispatch ────────────────────────────────────
    wave_result = None
    anneal_result = None

    if settings.anneal_mode:
        # Federated annealing — no Optuna in loop
        print()
        strat = settings.anneal_strategy.upper()
        print(f"[bold cyan]Federated Annealing mode ({strat})[/]")
        print(f"  Target layers: {settings.wave_target_layers or 'auto-detect'}")
        print(f"  Max rounds: {settings.anneal_max_rounds}")
        print(f"  Initial sigma: {settings.anneal_initial_sigma}")
        print(f"  Sigma decay: {settings.anneal_sigma_decay}")
        print(f"  Patience: {settings.anneal_patience}")
        print(f"  GPUs: {len(gpus)} workers")
        if settings.anneal_strategy == "es":
            print(f"  Population: {settings.anneal_es_population}")
            print(f"  Prompts/candidate: {settings.anneal_es_prompts_per_candidate}")
            print(f"  Selection: top {settings.anneal_es_selection_ratio:.0%}")
        print()
        anneal_result = engine.run_anneal(target_layers=settings.wave_target_layers)

    elif settings.wave_mode:
        # Wave coordinate descent — per-layer TPE
        print()
        print("[bold cyan]Wave mode enabled[/] -- per-layer coordinate descent")
        print(f"  Target layers: {settings.wave_target_layers or 'auto-detect'}")
        print(f"  Trials/layer: {settings.wave_trials_per_layer}")
        print(f"  Max cycles: {settings.wave_max_cycles}")
        print(f"  Min cycles: {settings.wave_min_cycles}")
        print(f"  Convergence: {settings.wave_convergence_threshold*100:.0f}%")
        print(f"  Probe size: {settings.wave_probe_size} prompts")
        print(f"  GPUs: {len(gpus)} workers")
        print()
        wave_result = engine.run_wave(target_layers=settings.wave_target_layers)

    else:
        # Standard chainsaw — parallel random + TPE
        phase_a_result = engine.run_phase_a(n_trials_per_gpu=random_trials_per_gpu)
        if not skip_tpe:
            round_results = engine.run_phase_b(
                n_trials=tpe_trials,
                tpe_gpu=tpe_gpu,
            )

    # ── Results ───────────────────────────────────────────────────────
    total_elapsed = time.perf_counter() - total_start

    print(f"\n[bold]=== Run Complete ===[/]")
    print(f"Total time: {format_duration(total_elapsed)}")

    if anneal_result and anneal_result.history:
        final = anneal_result.history[-1]
        print(f"\n[bold]=== Annealing Summary ===[/]")
        print(f"Strategy: {settings.anneal_strategy.upper()}")
        print(f"Rounds: {anneal_result.round_num + 1}")
        print(f"Final sigma: {anneal_result.sigma:.4f}")
        print(f"Refusals: {final.get('refusals', '?')}")
        print(f"KL(50t): {final.get('kl', 0):.4f}")
        print(f"KL(1t): {final.get('kl_headline', 0):.4f}")
        print(f"Entropy: {final.get('entropy', 0):.2f}")
        if final.get('ar_slope') is not None:
            print(f"AR slope: {final['ar_slope']:.6f}")
            print(f"AR drift: {final.get('ar_drift_ratio', 0):.2f}x")
        print(f"\nLayer weights:")
        for layer in sorted(anneal_result.best_weights.keys()):
            w = anneal_result.best_weights[layer]
            print(f"  Layer {layer:3d}: [{', '.join(f'{v:.3f}' for v in w)}]")

    elif wave_result:
        print(f"\n[bold]=== Wave Summary ===[/]")
        print(f"Final cycle: {wave_result.cycle + 1}")
        print(f"Refusals: {wave_result.refusals}")
        print(f"KL(50t): {wave_result.kl_divergence:.4f}")
        print(f"KL(1t): {wave_result.kl_headline:.4f}")
        print(f"Entropy: {wave_result.mean_entropy:.2f}")
        print(f"Active layers: {wave_result.n_active_layers}/{len(settings.wave_target_layers or [])}")
        print(f"\nLayer weights:")
        for idx in sorted(wave_result.frozen_weights.keys()):
            w = wave_result.frozen_weights[idx]
            print(f"  Layer {idx:3d}: [{', '.join(f'{v:.3f}' for v in w)}]")

    else:
        print(f"Total trials: {engine.get_total_trials()}")
        pareto = engine.get_pareto_front()
        print_pareto_table(pareto)

    print(f"\nStudy database: {engine.db_path}")
    print(f"Artifacts: {engine.artifact_dir}")
    print(f"\nTo resume, save, or chat:")
    print(f"  bogomil --resume --checkpoint-dir {args.checkpoint_dir}")

if __name__ == "__main__":
    main()
