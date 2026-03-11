"""Server-Sent Events endpoint for live status updates."""

from __future__ import annotations

import json
import time
from dataclasses import asdict

from flask import Blueprint, Response, stream_with_context, current_app

from bogomil.web.services.status import read_status
from bogomil.web.services.runner import run_manager

sse_bp = Blueprint("sse", __name__)


@sse_bp.route("/status")
def status_stream():
    """SSE endpoint — streams status.json as JSON every 3 seconds."""
    def generate():
        while True:
            checkpoint_dir = current_app.config["CHECKPOINT_DIR"]
            status = read_status(checkpoint_dir)

            # Serialize to JSON-safe dict
            data = {
                "is_running": status.is_running,
                "phase": status.phase,
                "phase_label": status.phase_label,
                "overall_completed": status.overall_completed,
                "overall_total": status.overall_total,
                "overall_pruned": status.overall_pruned,
                "overall_pct": status.overall_pct,
                "phase_completed": status.phase_completed,
                "phase_total": status.phase_total,
                "phase_pct": status.phase_pct,
                "elapsed_fmt": status.elapsed_fmt,
                "eta_fmt": status.eta_fmt,
                "active_workers": status.active_workers,
                "resources": {
                    "ram_used_gb": status.resources.ram_used_gb,
                    "ram_total_gb": status.resources.ram_total_gb,
                    "ram_pct": status.resources.ram_pct,
                    "swap_used_gb": status.resources.swap_used_gb,
                    "swap_total_gb": status.resources.swap_total_gb,
                    "cpu_pct": status.resources.cpu_pct,
                    "gpus": status.resources.gpus,
                },
                "workers": [
                    {
                        "gpu": w.gpu,
                        "worker_idx": w.worker_idx,
                        "state": w.state,
                        "trial_number": w.trial_number,
                        "kl_divergence": w.kl_divergence,
                        "kl_headline": w.kl_headline,
                        "refusals": w.refusals,
                        "entropy": w.entropy,
                        "message": w.message,
                    }
                    for w in status.workers
                ],
            }

            yield f"data: {json.dumps(data)}\n\n"
            time.sleep(3)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@sse_bp.route("/log")
def log_tail():
    """Return last 200 lines of orchestrator log."""
    text = run_manager.get_log_tail(lines=200)
    return text or "No log data available.", 200, {"Content-Type": "text/plain"}
