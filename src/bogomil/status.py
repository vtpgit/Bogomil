#!/usr/bin/env python3
"""
Bogomil Status Monitor — check multi-GPU run progress from another terminal.

Usage:
    python -m bogomil.status
    python -m bogomil.status --watch          # auto-refresh every 5s
    python -m bogomil.status --watch --interval 2
    python -m bogomil.status --dir checkpoints
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{int(seconds // 60)}m {int(seconds % 60)}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def _make_bar(pct: float, width: int = 20) -> str:
    """Create a text progress bar from a percentage."""
    filled = int(width * min(pct, 100) / 100)
    return "█" * filled + "░" * (width - filled)


def print_status(checkpoint_dir: str):
    status_path = Path(checkpoint_dir) / "status.json"

    if not status_path.exists():
        print(f"No status file found at {status_path}")
        print("Is the multi-GPU launcher running?")
        return False

    try:
        with open(status_path) as f:
            status = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        print(f"Error reading status: {e}")
        return False

    ts = status.get("timestamp", 0)
    age = time.time() - ts
    updated = datetime.fromtimestamp(ts).strftime("%H:%M:%S") if ts else "unknown"

    phase = status.get("current_phase", "unknown")

    # Overall progress
    overall_completed = status.get("overall_completed", 0)
    overall_planned = status.get("overall_planned", 0)
    overall_pruned = status.get("overall_pruned", 0)
    overall_pct = status.get("overall_pct", 0)
    overall_elapsed = status.get("overall_elapsed_s", 0)
    eta = status.get("eta_seconds", 0)
    completed_phases = status.get("completed_phases", 0)
    total_phases = status.get("total_phases", 0)

    # Per-phase progress
    phase_completed = status.get("phase_completed", 0)
    phase_total = status.get("phase_trials", 0)
    phase_pruned = status.get("phase_pruned", 0)
    phase_pct = (phase_completed / phase_total * 100) if phase_total > 0 else 0
    active = status.get("active_workers", 0)

    overall_bar = _make_bar(overall_pct, 40)
    phase_bar = _make_bar(phase_pct, 30)

    print(f"\033[2J\033[H", end="")  # clear screen
    print("═══ Bogomil Multi-GPU Status ═══\n")

    # Overall
    print(f"  Overall:   [{overall_bar}] {overall_pct:.0f}%")
    print(f"             {overall_completed}/{overall_planned} trials "
          f"({overall_pruned} pruned) | "
          f"Elapsed: {format_duration(overall_elapsed)} | "
          f"ETA: {format_duration(eta) if eta > 0 else '—'}")

    # Phase
    phase_label = phase.replace("_", " ").title()
    print(f"\n  Phase:     {phase_label} "
          f"({completed_phases}/{total_phases} phases done)")
    print(f"  Progress:  [{phase_bar}] {phase_pct:.0f}% "
          f"({phase_completed}/{phase_total}, {phase_pruned} pruned)")
    print(f"  Workers:   {active} active")
    print(f"  Updated:   {updated} ({age:.0f}s ago)")

    # Worker details
    workers = status.get("worker_status", {})
    if workers:
        print(f"\n  {'GPU':>4}  {'Status':<20}  Details")
        print(f"  {'─'*4}  {'─'*20}  {'─'*30}")
        for rank, ws in sorted(workers.items(), key=lambda x: int(x[0])):
            last_type = ws.get("last_type", "?")
            data = ws.get("last_data", {})
            detail = ""
            if last_type == "trial_complete":
                kl_h = data.get('kl_headline', data.get('kl', 0))
                detail = (
                    f"trial {data.get('trial', '?')}/{data.get('total', '?')} "
                    f"KL={data.get('kl', 0):.4f} "
                    f"KL1t={kl_h:.4f} "
                    f"R={data.get('refusals', '?')}"
                )
            elif last_type == "trial_pruned":
                detail = f"pruned (entropy={data.get('entropy', 0):.2f})"
            elif last_type == "finished":
                detail = f"done ({data.get('trials_completed', '?')} trials)"
            elif last_type == "error":
                detail = f"ERROR: {data.get('error', '?')[:40]}"
            print(f"  {rank:>4}  {last_type:<20}  {detail}")

    # System resources
    sys_info = status.get("system", {})
    gpu_info = status.get("gpus", [])

    if sys_info or gpu_info:
        print(f"\n  System Resources:")

    if sys_info:
        ram_bar = _make_bar(sys_info.get("ram_pct", 0), 20)
        print(
            f"    RAM:  [{ram_bar}] "
            f"{sys_info.get('ram_used_gb', '?'):.1f} / "
            f"{sys_info.get('ram_total_gb', '?'):.1f} GB "
            f"({sys_info.get('ram_pct', 0):.0f}%)"
        )
        if "cpu_pct" in sys_info:
            print(f"    CPU:  {sys_info['cpu_pct']:.0f}%")
        if sys_info.get("swap_used_gb", 0) > 0.1:
            print(f"    SWAP: {sys_info['swap_used_gb']:.1f} GB (⚠️)")

    if gpu_info:
        for g in gpu_info:
            bar = _make_bar(g.get("vram_pct", 0), 15)
            print(
                f"    GPU {g['index']}: [{bar}] "
                f"{g.get('vram_used_gb', '?'):.1f} / "
                f"{g.get('vram_total_gb', '?'):.1f} GB"
            )

    # Phase results
    results = status.get("phase_results", [])
    if results:
        print(f"\n  Completed phases:")
        for r in results:
            print(
                f"    {r['phase']}: {r['trials_completed']} trials, "
                f"{r['trials_pruned']} pruned, "
                f"{format_duration(r['elapsed_seconds'])}"
            )

    print()
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Monitor Bogomil multi-GPU run status",
    )
    parser.add_argument(
        "--dir", type=str, default="checkpoints",
        help="Checkpoint directory (default: checkpoints)",
    )
    parser.add_argument(
        "--watch", action="store_true",
        help="Auto-refresh continuously",
    )
    parser.add_argument(
        "--interval", type=float, default=5.0,
        help="Refresh interval in seconds (default: 5)",
    )
    args = parser.parse_args()

    if args.watch:
        try:
            while True:
                print_status(args.dir)
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
    else:
        if not print_status(args.dir):
            sys.exit(1)


if __name__ == "__main__":
    main()
