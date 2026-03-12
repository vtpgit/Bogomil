"""Manage orchestrator subprocess lifecycle."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock


@dataclass
class RunInfo:
    pid: int | None = None
    config_path: str = ""
    started_at: float = 0.0
    process: subprocess.Popen | None = None

    @property
    def is_alive(self) -> bool:
        if self.process is None:
            return False
        return self.process.poll() is None

    @property
    def elapsed(self) -> float:
        if self.started_at == 0:
            return 0.0
        return time.time() - self.started_at

    @property
    def exit_code(self) -> int | None:
        if self.process is None:
            return None
        return self.process.poll()


class RunManager:
    """Singleton manager for the orchestrator subprocess."""

    def __init__(self):
        self._current_run: RunInfo | None = None
        self._lock = Lock()
        self._log_path: Path | None = None

    @property
    def current_run(self) -> RunInfo | None:
        with self._lock:
            if self._current_run and not self._current_run.is_alive:
                # Process died — keep info but mark as done
                pass
            return self._current_run

    @property
    def is_running(self) -> bool:
        run = self.current_run
        return run is not None and run.is_alive

    def start_run(self, config_path: str, checkpoint_dir: Path,
                  clean: bool = False) -> tuple[bool, str]:
        """Start a new orchestrator run. Returns (success, message)."""
        with self._lock:
            if self._current_run and self._current_run.is_alive:
                return False, "A run is already in progress"

            config = Path(config_path)
            if not config.exists():
                return False, f"Config file not found: {config_path}"

            # Set up log file
            self._log_path = checkpoint_dir / "orchestrator.log"

            # Build command
            cmd = [
                "python", "-m", "bogomil.launcher",
                "--config", str(config),
                "--checkpoint-dir", str(checkpoint_dir),
            ]
            if clean:
                cmd.append("--clean")

            try:
                log_file = open(self._log_path, "w", encoding="utf-8")

                # Platform-specific subprocess options
                kwargs = {
                    "stdout": log_file,
                    "stderr": subprocess.STDOUT,
                    "env": {
                        **os.environ,
                        "PYTHONUNBUFFERED": "1",
                        "PYTHONIOENCODING": "utf-8",
                    },
                }
                if os.name == "nt":
                    # Windows: CREATE_NEW_PROCESS_GROUP for clean termination
                    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    # Linux/macOS: new process group via setsid
                    kwargs["preexec_fn"] = os.setsid

                process = subprocess.Popen(cmd, **kwargs)
                self._current_run = RunInfo(
                    pid=process.pid,
                    config_path=str(config),
                    started_at=time.time(),
                    process=process,
                )
                return True, f"Started with PID {process.pid}"
            except Exception as e:
                return False, f"Failed to start: {e}"

    def stop_run(self) -> tuple[bool, str]:
        """Stop the current run gracefully."""
        with self._lock:
            if self._current_run is None or not self._current_run.is_alive:
                return False, "No run in progress"

            pid = self._current_run.pid
            try:
                # Graceful termination
                if os.name == "nt":
                    self._current_run.process.terminate()
                else:
                    os.killpg(os.getpgid(pid), signal.SIGTERM)

                # Wait up to 30s for graceful shutdown
                self._current_run.process.wait(timeout=30)
                return True, f"Stopped PID {pid}"
            except subprocess.TimeoutExpired:
                # Force kill
                if os.name == "nt":
                    self._current_run.process.kill()
                else:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                return True, f"Force-killed PID {pid}"
            except Exception as e:
                return False, f"Failed to stop: {e}"

    def get_log_tail(self, lines: int = 100) -> str:
        """Read the last N lines of the orchestrator log."""
        if self._log_path is None or not self._log_path.exists():
            return ""
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
            log_lines = text.split("\n")
            return "\n".join(log_lines[-lines:])
        except OSError:
            return ""

    def list_runs(self, checkpoint_dir: Path) -> list[dict]:
        """List previous runs by scanning checkpoint subdirectories."""
        runs = []
        if not checkpoint_dir.exists():
            return runs

        # Check for study.db directly in checkpoint_dir
        study_db = checkpoint_dir / "study.db"
        if study_db.exists():
            runs.append({
                "path": str(checkpoint_dir),
                "name": checkpoint_dir.name,
                "study_db": str(study_db),
                "modified": study_db.stat().st_mtime,
            })

        # Check subdirectories
        for d in sorted(checkpoint_dir.iterdir()):
            if d.is_dir():
                sub_db = d / "study.db"
                if sub_db.exists():
                    runs.append({
                        "path": str(d),
                        "name": d.name,
                        "study_db": str(sub_db),
                        "modified": sub_db.stat().st_mtime,
                    })

        return sorted(runs, key=lambda r: r["modified"], reverse=True)


# Module-level singleton
run_manager = RunManager()
