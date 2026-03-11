"""GPU inventory and utilization via nvidia-smi."""

from __future__ import annotations

import subprocess
import json
from dataclasses import dataclass


@dataclass
class GPUInfo:
    index: int
    name: str
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    temperature: int
    utilization_pct: int
    power_draw_w: float

    @property
    def vram_pct(self) -> float:
        if self.vram_total_mb == 0:
            return 0.0
        return 100.0 * self.vram_used_mb / self.vram_total_mb

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_mb / 1024.0

    @property
    def vram_used_gb(self) -> float:
        return self.vram_used_mb / 1024.0


def detect_gpus() -> list[GPUInfo]:
    """Detect all NVIDIA GPUs via nvidia-smi."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return []

        gpus = []
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 8:
                continue
            gpus.append(GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                vram_total_mb=int(parts[2]),
                vram_used_mb=int(parts[3]),
                vram_free_mb=int(parts[4]),
                temperature=int(parts[5]) if parts[5] != "[N/A]" else 0,
                utilization_pct=int(parts[6]) if parts[6] != "[N/A]" else 0,
                power_draw_w=float(parts[7]) if parts[7] != "[N/A]" else 0.0,
            ))
        return gpus
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
