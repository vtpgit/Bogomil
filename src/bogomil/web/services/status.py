"""Read and parse status.json written by the orchestrator's monitor loop."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WorkerStatus:
    gpu: int = 0
    worker_idx: int = 0
    state: str = "idle"
    trial_number: int | None = None
    kl_divergence: float | None = None
    kl_headline: float | None = None
    refusals: int | None = None
    entropy: float | None = None
    message: str = ""


@dataclass
class SystemResources:
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_pct: float = 0.0
    swap_used_gb: float = 0.0
    swap_total_gb: float = 0.0
    cpu_pct: float = 0.0
    gpus: list[dict] = field(default_factory=list)


@dataclass
class RunStatus:
    """Parsed status from status.json."""
    is_running: bool = False
    phase: str = "idle"
    phase_label: str = "Idle"
    overall_completed: int = 0
    overall_total: int = 0
    overall_pruned: int = 0
    phase_completed: int = 0
    phase_total: int = 0
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    workers: list[WorkerStatus] = field(default_factory=list)
    resources: SystemResources = field(default_factory=SystemResources)
    last_updated: float = 0.0
    study_name: str = ""
    config_path: str = ""
    error: str | None = None

    @property
    def overall_pct(self) -> float:
        if self.overall_total == 0:
            return 0.0
        return min(100.0, 100.0 * self.overall_completed / self.overall_total)

    @property
    def phase_pct(self) -> float:
        if self.phase_total == 0:
            return 0.0
        return min(100.0, 100.0 * self.phase_completed / self.phase_total)

    @property
    def elapsed_fmt(self) -> str:
        return _fmt_duration(self.elapsed_seconds)

    @property
    def eta_fmt(self) -> str:
        if self.eta_seconds is None:
            return "—"
        return _fmt_duration(self.eta_seconds)

    @property
    def active_workers(self) -> int:
        return sum(1 for w in self.workers if w.state not in ("idle", "finished", "error"))


def _fmt_duration(seconds: float) -> str:
    s = int(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m {s % 60}s"
    return f"{s // 3600}h {(s % 3600) // 60}m"


def read_status(checkpoint_dir: Path) -> RunStatus:
    """Read status.json and return a RunStatus. Returns idle status if file missing."""
    status_file = checkpoint_dir / "status.json"
    if not status_file.exists():
        return RunStatus()

    try:
        data = json.loads(status_file.read_text())
    except (json.JSONDecodeError, OSError):
        return RunStatus(error="Failed to parse status.json")

    workers = []
    for w in data.get("workers", []):
        workers.append(WorkerStatus(
            gpu=w.get("gpu", 0),
            worker_idx=w.get("worker_idx", 0),
            state=w.get("state", "unknown"),
            trial_number=w.get("trial_number"),
            kl_divergence=w.get("kl_divergence"),
            kl_headline=w.get("kl_headline"),
            refusals=w.get("refusals"),
            entropy=w.get("entropy"),
            message=w.get("message", ""),
        ))

    res_data = data.get("resources", {})
    gpus = res_data.get("gpus", [])
    resources = SystemResources(
        ram_used_gb=res_data.get("ram_used_gb", 0),
        ram_total_gb=res_data.get("ram_total_gb", 0),
        ram_pct=res_data.get("ram_pct", 0),
        swap_used_gb=res_data.get("swap_used_gb", 0),
        swap_total_gb=res_data.get("swap_total_gb", 0),
        cpu_pct=res_data.get("cpu_pct", 0),
        gpus=gpus,
    )

    file_age = time.time() - status_file.stat().st_mtime
    is_running = file_age < 30  # stale if not updated in 30s

    return RunStatus(
        is_running=is_running,
        phase=data.get("phase", "unknown"),
        phase_label=data.get("phase_label", data.get("phase", "Unknown")),
        overall_completed=data.get("overall_completed", 0),
        overall_total=data.get("overall_total", 0),
        overall_pruned=data.get("overall_pruned", 0),
        phase_completed=data.get("phase_completed", 0),
        phase_total=data.get("phase_total", 0),
        elapsed_seconds=data.get("elapsed_seconds", 0),
        eta_seconds=data.get("eta_seconds"),
        workers=workers,
        resources=resources,
        last_updated=status_file.stat().st_mtime,
        study_name=data.get("study_name", ""),
        config_path=data.get("config_path", ""),
    )
