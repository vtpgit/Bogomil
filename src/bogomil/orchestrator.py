# SPDX-License-Identifier: AGPL-3.0-or-later
# Multi-GPU Orchestrator — phase management and worker coordination
# V. Petrov, March 2026
#
# Manages the three phases of multi-GPU abliteration:
#   Phase 0: System prompt calibration (1 GPU)
#   Phase A: Parallel random landscape mapping (N GPUs)
#   Phase B: Chainsaw TPE exploitation (1 GPU) or Wave or Annealing
#
# Designed for CLI now, Flask attachment later. The OrchestrationEngine
# class exposes clean methods for each phase and status querying.

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp

import optuna
from optuna.samplers import RandomSampler
from optuna.storages import RDBStorage

from .config import Settings
from .model import Model
from .continuous_evaluator import ContinuousEvaluator
from .evaluator import Evaluator
from .utils import Prompt, load_prompts, print
from .worker import worker_main
from .wave_optimizer import run_wave as _run_wave, detect_global_layers
from .federated_annealing import run_federated_annealing

@dataclass
class PhaseResult:
    """Result from a completed phase."""
    phase: str
    trials_completed: int
    trials_pruned: int
    elapsed_seconds: float
    best_kl: float | None = None
    best_refusals: int | None = None


@dataclass
class EngineStatus:
    """Current engine state — queryable by CLI or Flask."""
    current_phase: str = "idle"
    total_trials: int = 0
    completed_trials: int = 0
    pruned_trials: int = 0
    active_workers: int = 0
    elapsed_seconds: float = 0.0
    worker_status: dict = field(default_factory=dict)
    phase_results: list = field(default_factory=list)
    # Overall progress
    total_phases: int = 0          # Phase A + N rounds of Phase B
    completed_phases: int = 0
    overall_start_time: float = 0.0
    planned_total_trials: int = 0  # sum of all phases
    overall_completed: int = 0     # cumulative across all phases
    overall_pruned: int = 0


class OrchestrationEngine:
    """
    Manages multi-GPU abliteration pipeline.

    Usage (CLI):
        engine = OrchestrationEngine(settings, gpus=[0,1,2,3,4,5,6,7])
        engine.run_phase0()
        engine.run_phase_a(n_trials_per_gpu=50)
        engine.run_phase_b(n_trials=100)
        pareto = engine.get_pareto_front()

    Usage (Flask, later):
        engine = OrchestrationEngine(settings, gpus=[0,1,2,3,4,5,6,7])
        # Flask routes call engine methods and stream status via SSE
    """

    def __init__(
        self,
        settings: Settings,
        gpus: list[int],
        checkpoint_dir: str = "checkpoints",
    ):
        self.settings = settings
        self.gpus = gpus
        self.n_gpus = len(gpus)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.artifact_dir = self.checkpoint_dir / "artifacts"
        self.db_path = str(self.checkpoint_dir / "study.db")
        self.db_url = f"sqlite:///{self.db_path}"
        self.study_name = "bogomil_study"

        # Status tracking
        self.status = EngineStatus()
        self._status_queue: mp.Queue | None = None

        # Artifacts computed during Phase 0 / direction extraction
        self._refusal_directions: torch.Tensor | None = None
        self._winning_prompt: str | None = None

        # Ensure directories exist
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def get_status(self) -> EngineStatus:
        """Return current engine status. Thread-safe for Flask."""
        self._drain_status_queue()
        return self.status

    def _create_storage(self) -> RDBStorage:
        """Create an Optuna RDBStorage backed by SQLite with WAL mode."""
        from sqlalchemy import event, text

        storage = RDBStorage(
            self.db_url,
            engine_kwargs={
                "connect_args": {"timeout": 120},
            },
        )

        # Set WAL mode and busy timeout on every new connection
        # via SQLAlchemy event (no extra connection needed)
        @event.listens_for(storage.engine, "connect")
        def set_sqlite_pragma(dbapi_conn, connection_record):
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=120000")
            cursor.close()

        return storage

    def _drain_status_queue(self):
        """Process all pending messages from worker status queue."""
        if self._status_queue is None:
            return
        while not self._status_queue.empty():
            try:
                msg = self._status_queue.get_nowait()
                self._handle_status_message(msg)
            except Exception:
                break

    def _validate_artifacts(self) -> bool:
        """
        Validate existing artifacts against current config.

        Checks:
          1. Required files exist (directions.pt, base_logprobs.pt, etc.)
          2. Saved settings.json model name matches current config
          3. directions.pt shape is consistent with target layers and SOM config
          4. AR probe data exists if anneal_ar_probe is enabled

        Returns True if artifacts are valid and Phase 0 can be skipped.
        Returns False with diagnostic messages if re-extraction is needed.
        """
        art = self.artifact_dir

        # ── Required files ─────────────────────────────────────────
        required = ["directions.pt", "base_logprobs.pt", "reference_data.pt"]
        missing = [f for f in required if not (art / f).exists()]
        if missing:
            print(f"  Artifacts missing: {missing}")
            return False

        # ── Model name match ───────────────────────────────────────
        settings_path = art / "settings.json"
        if settings_path.exists():
            try:
                saved = json.loads(settings_path.read_text())
                saved_model = saved.get("model", "")
                if saved_model != self.settings.model:
                    print(f"  Artifact model mismatch: saved={saved_model!r}, "
                          f"config={self.settings.model!r}")
                    return False
            except Exception as e:
                print(f"  Cannot read settings.json: {e}")
                return False
        else:
            print(f"  settings.json not found in artifacts")
            return False

        # ── Directions shape ───────────────────────────────────────
        try:
            directions = torch.load(
                str(art / "directions.pt"), map_location="cpu", weights_only=True,
            )
            if directions.ndim != 3:
                print(f"  directions.pt has unexpected shape: {directions.shape}")
                return False

            n_layers, n_dirs, hidden_dim = directions.shape

            # Check n_dirs matches class config
            if self.settings.per_class_som and self.settings.class_labels_json:
                try:
                    from .utils import load_class_labels
                    # We just need the number of unique classes
                    labels_path = self.settings.class_labels_json
                    if Path(labels_path).exists():
                        with open(labels_path) as f:
                            labels = json.load(f)
                        n_classes = len(set(labels.values())) if isinstance(labels, dict) else len(set(labels))
                        expected_dirs = n_classes * self.settings.som_k_per_class
                        if n_dirs != expected_dirs:
                            print(f"  Direction count mismatch: saved={n_dirs}, "
                                  f"expected={expected_dirs} ({n_classes} classes × "
                                  f"{self.settings.som_k_per_class} per class)")
                            return False
                except Exception:
                    pass  # if we can't validate class count, skip this check

            del directions  # free memory
        except Exception as e:
            print(f"  Cannot load directions.pt: {e}")
            return False

        # ── AR probe data ──────────────────────────────────────────
        if self.settings.anneal_mode and self.settings.anneal_ar_probe:
            ar_path = art / "ar_probe_data.pt"
            if not ar_path.exists():
                print(f"  AR probe data missing (anneal_ar_probe=true)")
                return False

        # ── KL token count match ───────────────────────────────────
        try:
            saved = json.loads(settings_path.read_text())
            saved_kl_tokens = saved.get("kl_num_tokens", 0)
            if saved_kl_tokens != self.settings.kl_num_tokens:
                print(f"  KL token count mismatch: saved={saved_kl_tokens}, "
                      f"config={self.settings.kl_num_tokens}")
                return False
        except Exception:
            pass

        return True

    def _write_status_file(self):
        """Write current status to JSON for external monitoring."""
        status_path = self.checkpoint_dir / "status.json"

        # Collect system resources
        gpu_info = []
        try:
            for g in self.gpus:
                free, total = torch.cuda.mem_get_info(g)
                gpu_info.append({
                    "index": g,
                    "vram_used_gb": round((total - free) / 1024**3, 2),
                    "vram_total_gb": round(total / 1024**3, 2),
                    "vram_pct": round((total - free) / total * 100, 1),
                })
        except Exception:
            pass

        system_info = {}
        try:
            import psutil
            mem = psutil.virtual_memory()
            system_info = {
                "ram_used_gb": round(mem.used / 1024**3, 2),
                "ram_total_gb": round(mem.total / 1024**3, 2),
                "ram_pct": mem.percent,
                "cpu_pct": psutil.cpu_percent(interval=None),
                "swap_used_gb": round(psutil.swap_memory().used / 1024**3, 2),
            }
        except ImportError:
            # psutil not installed — fall back to /proc
            try:
                with open("/proc/meminfo") as f:
                    lines = {l.split(":")[0]: l.split(":")[1].strip()
                             for l in f.readlines() if ":" in l}
                total_kb = int(lines.get("MemTotal", "0").split()[0])
                avail_kb = int(lines.get("MemAvailable", "0").split()[0])
                used_kb = total_kb - avail_kb
                system_info = {
                    "ram_used_gb": round(used_kb / 1024**2, 2),
                    "ram_total_gb": round(total_kb / 1024**2, 2),
                    "ram_pct": round(used_kb / max(total_kb, 1) * 100, 1),
                }
            except Exception:
                pass

        # Compute overall progress and ETA
        overall_completed = self.status.overall_completed
        overall_pruned = self.status.overall_pruned
        planned_total = self.status.planned_total_trials
        overall_pct = (overall_completed / planned_total * 100) if planned_total > 0 else 0

        overall_elapsed = time.time() - self.status.overall_start_time if self.status.overall_start_time > 0 else 0
        if overall_completed > 0 and planned_total > overall_completed:
            per_trial = overall_elapsed / overall_completed
            remaining_trials = planned_total - overall_completed
            eta_seconds = per_trial * remaining_trials
        else:
            eta_seconds = 0

        status_dict = {
            "current_phase": self.status.current_phase,
            # Per-phase (resets each phase)
            "phase_trials": self.status.total_trials,
            "phase_completed": self.status.completed_trials,
            "phase_pruned": self.status.pruned_trials,
            # Overall (cumulative across all phases)
            "overall_planned": planned_total,
            "overall_completed": overall_completed,
            "overall_pruned": overall_pruned,
            "overall_pct": round(overall_pct, 1),
            "overall_elapsed_s": round(overall_elapsed, 0),
            "eta_seconds": round(eta_seconds, 0),
            "completed_phases": self.status.completed_phases,
            "total_phases": self.status.total_phases,
            # Workers
            "active_workers": self.status.active_workers,
            "worker_status": self.status.worker_status,
            "phase_results": [
                {
                    "phase": r.phase,
                    "trials_completed": r.trials_completed,
                    "trials_pruned": r.trials_pruned,
                    "elapsed_seconds": r.elapsed_seconds,
                }
                for r in self.status.phase_results
            ],
            "system": system_info,
            "gpus": gpu_info,
            "timestamp": time.time(),
        }
        try:
            import json
            tmp_path = status_path.with_suffix(".tmp")
            with open(tmp_path, "w") as f:
                json.dump(status_dict, f, indent=2, default=str)
            tmp_path.rename(status_path)  # atomic on POSIX
        except Exception:
            pass  # non-critical, don't break the run

    def _handle_status_message(self, msg: dict):
        """Update internal status from a worker message."""
        rank = msg["rank"]
        msg_type = msg["type"]
        data = msg.get("data", {})

        self.status.worker_status[rank] = {
            "last_type": msg_type,
            "last_data": data,
            "timestamp": msg["timestamp"],
        }

        if msg_type == "trial_complete":
            self.status.completed_trials += 1
            self.status.overall_completed += 1
        elif msg_type == "trial_pruned":
            self.status.pruned_trials += 1
            self.status.overall_pruned += 1
        elif msg_type == "finished":
            self.status.active_workers = max(0, self.status.active_workers - 1)
        elif msg_type == "error":
            error_msg = data.get('error', 'unknown')
            print(f"[red]Worker {rank} error: {error_msg}[/]")
            tb = data.get('traceback', '')
            if tb:
                print(f"[dim]{tb}[/]")

    # ══════════════════════════════════════════════════════════════════
    # Phase 0: Direction extraction and calibration (single GPU)
    # ══════════════════════════════════════════════════════════════════

    def run_phase0(self, coordinator_gpu: int | None = None) -> str | None:
        """
        Run Phase 0 calibration + direction extraction on one GPU.
        Saves artifacts to disk for workers to load.

        If valid artifacts already exist and match the current config,
        Phase 0 is skipped entirely (directions, logprobs, AR probe reused).
        Use --clean to force re-extraction.

        Returns the winning system prompt (or None if calibration disabled).
        """
        self.status.current_phase = "phase0"
        gpu = coordinator_gpu or self.gpus[0]
        device = f"cuda:{gpu}"

        # Write initial status so external monitors can see Phase 0
        self._write_status_file()

        # ── Check for valid existing artifacts ─────────────────────────
        artifacts_valid = self._validate_artifacts()
        if artifacts_valid:
            print(f"\n[bold green]═══ Phase 0: Artifacts validated — skipping extraction ═══[/]\n")
            # Load existing directions
            directions_path = self.artifact_dir / "directions.pt"
            self._refusal_directions = torch.load(
                str(directions_path), map_location="cpu", weights_only=True,
            )
            print(f"  Directions: {directions_path}")
            print(f"  Shape: {self._refusal_directions.shape}")

            # Load saved settings for calibration prompt
            settings_path = self.artifact_dir / "settings.json"
            if settings_path.exists():
                saved = json.loads(settings_path.read_text())
                saved_prompt = saved.get("system_prompt")
                if saved_prompt and saved_prompt != self.settings.system_prompt:
                    print(f"  System prompt (from artifacts): {saved_prompt!r}")
                    self.settings.system_prompt = saved_prompt
            self._winning_prompt = self.settings.system_prompt

            # Verify other artifacts exist
            for name in ["base_logprobs.pt", "reference_data.pt", "valid_mask.pt"]:
                p = self.artifact_dir / name
                if p.exists():
                    print(f"  {name}: OK")
                else:
                    print(f"  [yellow]{name}: missing (will be regenerated by workers)[/]")

            if self.settings.anneal_mode and self.settings.anneal_ar_probe:
                ar_path = self.artifact_dir / "ar_probe_data.pt"
                if ar_path.exists():
                    print(f"  ar_probe_data.pt: OK")
                else:
                    print(f"  [yellow]ar_probe_data.pt: missing — AR probe will be unavailable[/]")

            # Create Optuna study (needed regardless)
            storage = self._create_storage()
            _study = optuna.create_study(
                study_name=self.study_name,
                storage=storage,
                directions=["minimize", "minimize"],
                load_if_exists=True,
            )
            _study.set_user_attr("settings", self.settings.model_dump_json())

            # Save/update param bounds
            refusal_directions = self._refusal_directions
            last_layer_index = refusal_directions.shape[0] - 1
            initial_bounds = {
                "direction_index": (0.4 * last_layer_index, 0.9 * last_layer_index),
                "max_weight": (0.8, 1.5),
                "max_weight_position": (0.6 * last_layer_index, 1.0 * last_layer_index),
                "min_weight": (0.0, 1.0),
                "min_weight_distance": (1.0, 0.6 * last_layer_index),
                "direction_gate": (0.0, 1.0),
            }
            import json as _json
            with open(str(self.artifact_dir / "param_bounds.json"), "w") as f:
                _json.dump(initial_bounds, f, indent=2)

            print(f"\n  [bold green]Phase 0 skipped — using cached artifacts[/]\n")
            return self._winning_prompt

        # ── No valid artifacts — run full Phase 0 ──────────────────────
        print(f"\n[bold]═══ Phase 0: Calibration & Direction Extraction (GPU {gpu}) ═══[/]\n")

        # Load model on coordinator GPU
        self.settings.device_map = device
        model = Model(self.settings)

        # Estimate batch size if not set
        if self.settings.batch_size == 0:
            import math as _math
            config = model.model.config
            # Multimodal models (Gemma 3) nest text config inside text_config
            text_config = getattr(config, "text_config", config)
            num_layers = getattr(text_config, "num_hidden_layers", 32)
            num_heads_kv = getattr(text_config, "num_key_value_heads",
                                   getattr(text_config, "num_attention_heads", 32))
            hidden_size = getattr(text_config, "hidden_size",
                                  getattr(text_config, "d_model", 4096))
            num_heads = getattr(text_config, "num_attention_heads", 32)
            head_dim = getattr(text_config, "head_dim", hidden_size // num_heads)
            free, total = torch.cuda.mem_get_info(gpu)
            per_seq = 2 * num_layers * num_heads_kv * head_dim * self.settings.max_response_length * 2
            usable = int(0.7 * free)
            estimated = max(1, usable // per_seq)
            self.settings.batch_size = min(
                self.settings.max_batch_size,
                2 ** int(_math.log2(max(1, estimated))),
            )
            print(f"* Estimated batch size: {self.settings.batch_size} "
                  f"({free / 1024**3:.1f} GB free on GPU {gpu})")

        # Load prompts
        print(f"Loading good prompts from [bold]{self.settings.good_prompts.dataset}[/]...")
        good_prompts = load_prompts(self.settings, self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")

        print(f"Loading bad prompts from [bold]{self.settings.bad_prompts.dataset}[/]...")
        bad_prompts = load_prompts(self.settings, self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")

        # Phase 0: System prompt calibration
        winning_prompt = None
        if self.settings.calibrate_system_prompt:
            self.status.current_phase = "phase0_calibration"
            self._write_status_file()

            from .main import run_system_prompt_calibration
            from .utils import load_class_labels

            _calib_class_labels = None
            if self.settings.per_class_som and self.settings.class_labels_json:
                try:
                    _calib_class_labels = load_class_labels(
                        self.settings.class_labels_json,
                        num_prompts=len(bad_prompts),
                    )
                except Exception:
                    pass

            winning_prompt = run_system_prompt_calibration(
                self.settings, model, bad_prompts, good_prompts,
                class_labels=_calib_class_labels,
            )

            if winning_prompt != self.settings.system_prompt:
                print(f"  * Updating system prompt to: {winning_prompt!r}")
                self.settings.system_prompt = winning_prompt
            else:
                print("  * Default prompt was already optimal")

        self._winning_prompt = winning_prompt

        # Direction extraction (reuses main.py logic)
        self.status.current_phase = "phase0_directions"
        self._write_status_file()
        print("\nExtracting refusal directions...")
        refusal_directions = self._extract_directions(model, good_prompts, bad_prompts)
        self._refusal_directions = refusal_directions

        # Save directions to disk
        directions_path = str(self.artifact_dir / "directions.pt")
        torch.save(refusal_directions, directions_path)
        print(f"* Directions saved: {directions_path}")
        print(f"  Shape: {refusal_directions.shape} (layers × directions × hidden_dim)")

        # Create evaluator for reference data generation
        self.status.current_phase = "phase0_baseline"
        self._write_status_file()
        print("\nGenerating baseline evaluation data...")
        if self.settings.continuous_evaluation:
            evaluator = ContinuousEvaluator(self.settings, model)
        else:
            evaluator = Evaluator(self.settings, model)

        # Save baseline logprobs and reference data
        torch.save(evaluator.base_logprobs, str(self.artifact_dir / "base_logprobs.pt"))
        if evaluator.reference_data is not None:
            torch.save(evaluator.reference_data, str(self.artifact_dir / "reference_data.pt"))
            print(f"* Teacher-forced reference data saved")
        if evaluator.valid_mask is not None:
            torch.save(evaluator.valid_mask, str(self.artifact_dir / "valid_mask.pt"))
            print(f"* Validity mask saved")

        # ── AR probe pre-generation (for annealing trajectory quality) ──
        if self.settings.anneal_mode and self.settings.anneal_ar_probe:
            print(f"\nGenerating autoregressive KL probe data...")
            print(f"  Tokens: {self.settings.anneal_ar_probe_tokens}")
            print(f"  Top-K: {self.settings.anneal_ar_probe_top_k}")
            print(f"  Seed: {self.settings.anneal_ar_probe_seed}")

            from .evaluator import AR_PROBE_PROMPTS, sparsify_logprobs
            from .utils import Prompt as _Prompt

            ar_prompts = [
                _Prompt(system=self.settings.system_prompt, user=p)
                for p in AR_PROBE_PROMPTS
            ]
            ar_num_tokens = self.settings.anneal_ar_probe_tokens
            ar_top_k = self.settings.anneal_ar_probe_top_k

            # Set fixed seed for deterministic base generation
            torch.manual_seed(self.settings.anneal_ar_probe_seed)
            torch.cuda.manual_seed_all(self.settings.anneal_ar_probe_seed)

            # Generate reference trajectories + logprobs from the base model
            # Reuses the model still in memory from Phase 0 (before cleanup)
            ar_logprobs, ar_ref_data, ar_valid_mask = \
                model.generate_reference_logprobs_batched(ar_prompts, ar_num_tokens)

            # Sparsify for storage efficiency
            ar_sparse = sparsify_logprobs(ar_logprobs, ar_top_k)

            ar_probe_data = {
                "reference_data": ar_ref_data,
                "base_logprobs": ar_sparse,
                "valid_mask": ar_valid_mask,
                "num_tokens": ar_num_tokens,
                "seed": self.settings.anneal_ar_probe_seed,
                "prompts": AR_PROBE_PROMPTS,
            }

            torch.save(ar_probe_data, str(self.artifact_dir / "ar_probe_data.pt"))
            print(f"* AR probe data saved ({len(ar_prompts)} prompts × "
                  f"{ar_num_tokens} tokens)")

            # Free immediately — workers will load their own copies
            del ar_logprobs, ar_ref_data, ar_valid_mask, ar_sparse, ar_probe_data

        # Save serialized settings
        settings_dict = self.settings.model_dump()
        with open(str(self.artifact_dir / "settings.json"), "w") as f:
            json.dump(settings_dict, f, indent=2, default=str)

        # Cleanup coordinator model — aggressive GPU memory release
        # The evaluator holds self.model, creating a circular reference
        # that prevents del from freeing immediately. Force it.
        if hasattr(evaluator, 'model'):
            evaluator.model = None
        if hasattr(evaluator, 'base_logprobs'):
            evaluator.base_logprobs = None
        if hasattr(evaluator, 'reference_data'):
            evaluator.reference_data = None
        if hasattr(evaluator, 'valid_mask'):
            evaluator.valid_mask = None
        del model, evaluator
        print("* Phase 0 model unloaded (workers will load fresh copies)")

        # Move directions to CPU so GPU memory is fully freeable
        if self._refusal_directions is not None:
            self._refusal_directions = self._refusal_directions.cpu()
        refusal_directions = self._refusal_directions

        import gc
        gc.collect()
        torch.cuda.empty_cache()
        gc.collect()  # second pass catches ref cycles

        # Create the shared Optuna study
        storage = self._create_storage()
        _study = optuna.create_study(
            study_name=self.study_name,
            storage=storage,
            directions=["minimize", "minimize"],
            load_if_exists=True,
        )
        _study.set_user_attr("settings", self.settings.model_dump_json())
        print(f"* Optuna study created: {self.study_name}")
        
        # Save initial parameter bounds for workers and between-round tightening
        last_layer_index = refusal_directions.shape[0] - 1  # layers dimension
        initial_bounds = {
            "direction_index": (0.4 * last_layer_index, 0.9 * last_layer_index),
            "max_weight": (0.8, 1.5),
            "max_weight_position": (0.6 * last_layer_index, 1.0 * last_layer_index),
            "min_weight": (0.0, 1.0),
            "min_weight_distance": (1.0, 0.6 * last_layer_index),
            "direction_gate": (0.0, 1.0),
        }
        import json as _json
        with open(str(self.artifact_dir / "param_bounds.json"), "w") as f:
            _json.dump({k: list(v) for k, v in initial_bounds.items()}, f, indent=2)
        print(f"* Parameter bounds saved")

        self.status.current_phase = "phase0_complete"
        self._write_status_file()
        print(f"\n[bold green]Phase 0 complete.[/] Artifacts saved to {self.artifact_dir}")

        return winning_prompt

    def _extract_directions(
        self,
        model: Model,
        good_prompts: list[Prompt],
        bad_prompts: list[Prompt],
    ) -> torch.Tensor:
        """
        Extract refusal directions via SOM (or single direction).
        Mirrors the direction extraction logic in main.py run().
        """
        import torch.nn.functional as F

        print("* Obtaining residuals for good prompts...")
        good_residuals = model.get_residuals_batched(good_prompts)
        print("* Obtaining residuals for bad prompts...")
        bad_residuals = model.get_residuals_batched(bad_prompts)

        good_means = good_residuals.mean(dim=0)

        if self.settings.multidirectional_som:
            from .som import SOMCalculator
            import numpy as np
            np.random.seed(0)

            bad_means = []
            num_layers = bad_residuals.shape[1]

            if self.settings.per_class_som and self.settings.class_labels_json:
                from .utils import load_class_labels
                class_labels = load_class_labels(
                    self.settings.class_labels_json,
                    num_prompts=len(bad_prompts),
                )

                class_names = sorted(class_labels.keys())
                som_k = self.settings.som_k_per_class
                total_directions = len(class_names) * som_k

                print(f"  * {len(class_names)} classes: {', '.join(class_names)}")
                print(f"  * {som_k} directions per class = {total_directions} total")
                print(f"  - Extracting per-class SOM directions...")

                for layer_idx in range(num_layers):
                    layer_directions = []

                    for class_name in class_names:
                        class_indices = class_labels[class_name]
                        if len(class_indices) < 2:
                            class_residuals = (
                                bad_residuals[class_indices, layer_idx, :]
                                - good_means[layer_idx]
                            )
                            mean_dir = class_residuals.mean(dim=0, keepdim=True)
                            t = mean_dir.repeat(som_k, 1)
                        else:
                            class_residuals = (
                                bad_residuals[class_indices, layer_idx, :]
                                - good_means[layer_idx]
                            ).cpu().float().numpy()
                            som_calc = SOMCalculator(
                                som_x=self.settings.som_x,
                                som_y=self.settings.som_y,
                                iterations=self.settings.som_iterations,
                                lr=self.settings.som_lr,
                                sigma=self.settings.som_sigma,
                            )
                            som_calc.fit(class_residuals)
                            top_k_weights = som_calc.get_top_k_neuron_weights(k=som_k)
                            t = torch.tensor(
                                top_k_weights,
                                dtype=good_means.dtype,
                                device=good_means.device,
                            )

                        if t.shape[0] < som_k:
                            t = t.repeat(som_k // t.shape[0], 1)
                            if t.shape[0] < som_k:
                                t = torch.cat([t, t[0:som_k - t.shape[0]]], dim=0)

                        layer_directions.append(t)

                    bad_means.append(torch.cat(layer_directions, dim=0))

                    if (layer_idx + 1) % 8 == 0 or layer_idx == num_layers - 1:
                        print(f"  - Processed layer {layer_idx + 1}/{num_layers}")

            else:
                print(f"  - Extracting SOM directions (k={self.settings.som_k})...")
                for layer_idx in range(num_layers):
                    layer_residuals = (
                        bad_residuals[:, layer_idx, :] - good_means[layer_idx]
                    ).cpu().float().numpy()

                    som_calc = SOMCalculator(
                        som_x=self.settings.som_x,
                        som_y=self.settings.som_y,
                        iterations=self.settings.som_iterations,
                        lr=self.settings.som_lr,
                        sigma=self.settings.som_sigma,
                    )
                    som_calc.fit(layer_residuals)
                    top_k_weights = som_calc.get_top_k_neuron_weights(k=self.settings.som_k)
                    t = torch.tensor(
                        top_k_weights,
                        dtype=good_means.dtype,
                        device=good_means.device,
                    )

                    if t.shape[0] < self.settings.som_k:
                        t = t.repeat(self.settings.som_k // t.shape[0], 1)
                        if t.shape[0] < self.settings.som_k:
                            t = torch.cat([t, t[0:self.settings.som_k - t.shape[0]]], dim=0)

                    bad_means.append(t)

                    if (layer_idx + 1) % 8 == 0 or layer_idx == num_layers - 1:
                        print(f"  - Processed layer {layer_idx + 1}/{num_layers}")

            bad_means = torch.stack(bad_means, dim=0).permute(1, 0, 2)
        else:
            bad_means = bad_residuals.mean(dim=0).unsqueeze(0)

        # Normalize
        if self.settings.multidirectional_som:
            refusal_directions = [
                F.normalize(bad_mean, p=2, dim=1) for bad_mean in bad_means
            ]
        else:
            refusal_directions = [
                F.normalize(bad_mean - good_means, p=2, dim=1) for bad_mean in bad_means
            ]

        # Optional orthogonalization
        if self.settings.orthogonalize_direction:
            good_directions = F.normalize(good_means, p=2, dim=1)
            projection_vectors = [
                torch.sum(ref * good_directions, dim=1) for ref in refusal_directions
            ]
            refusal_directions = [
                refusal_direction - projection_vector.unsqueeze(1) * good_directions
                for (refusal_direction, projection_vector)
                in zip(refusal_directions, projection_vectors)
            ]
            refusal_directions = [
                F.normalize(rd, p=2, dim=1) for rd in refusal_directions
            ]

        refusal_directions = torch.stack(refusal_directions, dim=0)
        refusal_directions = refusal_directions.permute(1, 0, 2)

        del good_residuals, bad_residuals
        torch.cuda.empty_cache()

        return refusal_directions

    # ══════════════════════════════════════════════════════════════════
    # Phase A: Parallel random landscape mapping (N GPUs)
    # ══════════════════════════════════════════════════════════════════

    def run_phase_a(self, n_trials_per_gpu: int = 50) -> PhaseResult:
        """
        Spawn workers on all GPUs for random landscape mapping.
        Each worker runs n_trials_per_gpu random trials against
        the shared Optuna study. Multiple workers per GPU interleave
        compute for small models.
        """
        workers_per_gpu = self.settings.workers_per_gpu
        total_workers = self.n_gpus * workers_per_gpu
        # Split trials evenly across workers on each GPU
        trials_per_worker = max(1, n_trials_per_gpu // workers_per_gpu)

        self.status.current_phase = "phase_a"
        self.status.total_trials = trials_per_worker * total_workers
        self.status.completed_trials = 0
        self.status.pruned_trials = 0
        self.status.active_workers = total_workers

        total_trials = trials_per_worker * total_workers
        print(f"\n[bold]═══ Phase A: Parallel Random ({self.n_gpus} GPUs × "
              f"{workers_per_gpu} workers/GPU × "
              f"{trials_per_worker} trials = {total_trials} total) ═══[/]\n")

        start_time = time.perf_counter()

        # Spawn workers via multiprocessing
        self._status_queue = mp.Queue()
        settings_dict = self.settings.model_dump()

        processes = []
        for gpu in self.gpus:
            for w in range(workers_per_gpu):
                worker_id = gpu * workers_per_gpu + w
                p = mp.Process(
                    target=worker_main,
                    args=(
                        gpu,                      # rank (GPU index — shared)
                        total_workers,            # world_size
                        settings_dict,            # settings
                        str(self.artifact_dir),   # artifact_dir
                        self.study_name,          # study_name
                        self.db_url,              # db_url
                        "random",                 # phase
                        trials_per_worker,        # n_trials
                        self._status_queue,       # status_queue
                    ),
                    name=f"worker-gpu{gpu}-w{w}",
                )
                processes.append(p)

        # Start workers with staggered delay to avoid simultaneous
        # model loading exhausting system RAM. Each model load requires
        # ~2× model size in transient CPU RAM before GPU transfer.
        stagger_delay = 10.0 if self.settings.workers_per_gpu > 1 else 5.0
        for i, p in enumerate(processes):
            p.start()
            print(f"  * Started {p.name} (PID {p.pid})")
            if i < len(processes) - 1:
                time.sleep(stagger_delay)  # wait for previous worker to finish loading

        # Monitor progress
        self._monitor_workers(processes, poll_interval=5.0)

        elapsed = time.perf_counter() - start_time

        result = PhaseResult(
            phase="phase_a",
            trials_completed=self.status.completed_trials,
            trials_pruned=self.status.pruned_trials,
            elapsed_seconds=elapsed,
        )
        self.status.phase_results.append(result)
        self.status.current_phase = "phase_a_complete"
        self.status.completed_phases += 1

        print(f"\n[bold green]Phase A complete.[/] "
              f"{result.trials_completed} trials, "
              f"{result.trials_pruned} pruned, "
              f"{elapsed:.0f}s elapsed")

        return result

    # ══════════════════════════════════════════════════════════════════
    # Phase B: Multi-round TPE exploitation (N GPUs × M rounds)
    # ══════════════════════════════════════════════════════════════════

    def run_phase_b(
        self,
        n_trials: int = 100,
        tpe_gpu: int | None = None,
    ) -> list[PhaseResult]:
        """
        Run multi-round TPE exploitation with progressive bound tightening.

        Round architecture (tournament TPE):
          - Each round spawns tpe_gpus_per_round workers, each running
            tpe_trials_per_gpu trials against the shared SQLite study.
          - Between rounds, parameter bounds are tightened from the
            Pareto front (selection pressure).
          - The full study history is preserved across rounds (prevents
            local minima — TPE's posterior maintains uncertainty).

        Falls back to single-GPU single-round for backward compatibility
        when tpe_rounds=1 and tpe_gpus_per_round=1.

        Returns list of PhaseResult, one per round.
        """
        n_rounds = self.settings.tpe_rounds
        gpus_per_round = self.settings.tpe_gpus_per_round or 1
        trials_per_gpu = self.settings.tpe_trials_per_gpu
        shrink = self.settings.tpe_bound_shrink

        # Resolve GPUs for TPE
        # Multi-GPU (tpe_gpus_per_round > 1) takes priority over single tpe_gpu
        # Cap to available GPUs
        if gpus_per_round > 1:
            tpe_gpus = self.gpus[:min(gpus_per_round, self.n_gpus)]
        elif tpe_gpu is not None:
            tpe_gpus = [tpe_gpu]
        else:
            tpe_gpus = [self.gpus[0]]

        workers_per_gpu = self.settings.workers_per_gpu

        # Resolve trials per worker per round
        if trials_per_gpu is not None:
            n_per_worker = max(1, trials_per_gpu // workers_per_gpu)
        elif len(tpe_gpus) * workers_per_gpu > 1:
            n_per_worker = max(1, n_trials // (n_rounds * len(tpe_gpus) * workers_per_gpu))
        else:
            n_per_worker = max(1, n_trials // n_rounds)

        total_workers_per_round = len(tpe_gpus) * workers_per_gpu
        total_tpe = n_rounds * total_workers_per_round * n_per_worker

        # Count existing trials
        storage = self._create_storage()
        study = optuna.load_study(
            study_name=self.study_name,
            storage=storage,
        )
        existing = len(study.trials)

        print(f"\n[bold]═══ Phase B: Multi-Round TPE Exploitation ═══[/]")
        print(f"  Rounds: {n_rounds}")
        print(f"  GPUs per round: {len(tpe_gpus)} ({', '.join(f'cuda:{g}' for g in tpe_gpus)})")
        print(f"  Workers per GPU: {workers_per_gpu}")
        print(f"  Trials per worker per round: {n_per_worker}")
        print(f"  Total TPE trials: {total_tpe}")
        print(f"  Bound shrink between rounds: {shrink}")
        print(f"  Seeded from {existing} Phase A trials")
        print()

        round_results = []

        for round_idx in range(n_rounds):
            round_num = round_idx + 1
            self.status.current_phase = f"phase_b_round{round_num}"
            self.status.completed_trials = 0
            self.status.pruned_trials = 0
            self.status.total_trials = n_per_worker * total_workers_per_round
            self.status.active_workers = total_workers_per_round

            print(f"[bold]── Round {round_num}/{n_rounds} ──[/]")

            # Tighten bounds from Pareto front (skip for round 1)
            if round_idx > 0:
                self._tighten_bounds_from_pareto(shrink)

            start_time = time.perf_counter()
            self._status_queue = mp.Queue()
            settings_dict = self.settings.model_dump()

            processes = []
            for gpu in tpe_gpus:
                for w in range(workers_per_gpu):
                    p = mp.Process(
                        target=worker_main,
                        args=(
                            gpu,
                            total_workers_per_round,
                            settings_dict,
                            str(self.artifact_dir),
                            self.study_name,
                            self.db_url,
                            "tpe",
                            n_per_worker,
                            self._status_queue,
                        ),
                        name=f"tpe-r{round_num}-gpu{gpu}-w{w}",
                    )
                    processes.append(p)

            # Stagger starts to avoid RAM spike from simultaneous model loading
            stagger_delay = 10.0 if self.settings.workers_per_gpu > 1 else 5.0
            for i, p in enumerate(processes):
                p.start()
                print(f"  * Started {p.name} (PID {p.pid})")
                if i < len(processes) - 1:
                    time.sleep(stagger_delay)

            self._monitor_workers(processes, poll_interval=5.0)

            elapsed = time.perf_counter() - start_time

            result = PhaseResult(
                phase=f"phase_b_round{round_num}",
                trials_completed=self.status.completed_trials,
                trials_pruned=self.status.pruned_trials,
                elapsed_seconds=elapsed,
            )
            round_results.append(result)
            self.status.phase_results.append(result)
            self.status.completed_phases += 1

            # Report round results
            study = optuna.load_study(
                study_name=self.study_name,
                storage=self._create_storage(),
            )
            total_now = len(study.trials)
            n_pareto = len(study.best_trials)

            print(f"  Round {round_num} complete: "
                  f"{result.trials_completed} trials, "
                  f"{result.trials_pruned} pruned, "
                  f"{elapsed:.0f}s elapsed")
            print(f"  Study total: {total_now} trials, {n_pareto} Pareto-optimal")
            print()

        self.status.current_phase = "phase_b_complete"

        total_completed = sum(r.trials_completed for r in round_results)
        total_pruned = sum(r.trials_pruned for r in round_results)
        total_elapsed = sum(r.elapsed_seconds for r in round_results)

        print(f"[bold green]Phase B complete.[/] "
              f"{n_rounds} rounds, "
              f"{total_completed} trials, "
              f"{total_pruned} pruned, "
              f"{total_elapsed:.0f}s elapsed")

        return round_results

    def run_wave(self, target_layers: list[int] | None = None):
        """
        Run wave coordinate descent optimization.

        Phase 0 must have completed first (directions, reference data, etc.).
        This replaces Phase A + Phase B when wave_mode is enabled.

        Spawns persistent workers on all configured GPUs.
        Results are written to the main Optuna study in SQLite.

        Args:
            target_layers: explicit layer indices, or None for auto-detect
        """
        from .wave_optimizer import run_wave as _run_wave_fn, detect_global_layers

        # Auto-detect global layers if not specified
        if target_layers is None:
            target_layers = self.settings.wave_target_layers

        if target_layers is None:
            # Need to peek at model config without loading full model
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                self.settings.model,
                trust_remote_code=self.settings.trust_remote_code,
            )
            n_layers = getattr(config, 'num_hidden_layers',
                              getattr(getattr(config, 'text_config', config),
                                      'num_hidden_layers', 28))
            target_layers = detect_global_layers(n_layers, config)
            print(f"Auto-detected {len(target_layers)} target layers: {target_layers}")

        # Load prompts
        bad_prompts = load_prompts(self.settings, self.settings.bad_evaluation_prompts)
        good_prompts = load_prompts(self.settings, self.settings.good_evaluation_prompts)

        # Status update
        self.status.current_phase = "wave"
        self._write_status_file()

        # Run the wave
        result = _run_wave_fn(
            settings=self.settings,
            gpus=self.gpus,
            artifact_dir=self.artifact_dir,
            db_url=self.db_url,
            study_name=self.study_name,
            target_layers=target_layers,
            bad_prompts=bad_prompts,
            good_prompts=good_prompts,
        )

        self.status.current_phase = "wave_complete"
        self._write_status_file()

        return result

    def run_anneal(self, target_layers: list[int] | None = None):
        """
        Run federated annealing optimization.

        Phase 0 must have completed first.
        This replaces Phase A + Phase B when anneal_mode is enabled.
        No Optuna in the optimization loop — just SA with federated averaging.
        Final result written to SQLite for resume/chat/gorgona compatibility.
        """
        from .federated_annealing import run_federated_annealing
        from .wave_optimizer import detect_global_layers

        # Auto-detect target layers
        if target_layers is None:
            target_layers = self.settings.wave_target_layers

        if target_layers is None:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(
                self.settings.model,
                trust_remote_code=self.settings.trust_remote_code,
            )
            n_layers = getattr(config, 'num_hidden_layers',
                              getattr(getattr(config, 'text_config', config),
                                      'num_hidden_layers', 28))
            target_layers = detect_global_layers(n_layers, config)
            print(f"Auto-detected {len(target_layers)} target layers: {target_layers}")

        # Load prompts
        bad_prompts = load_prompts(self.settings, self.settings.bad_evaluation_prompts)
        good_prompts = load_prompts(self.settings, self.settings.good_evaluation_prompts)

        self.status.current_phase = "annealing"
        self._write_status_file()

        result = run_federated_annealing(
            settings=self.settings,
            gpus=self.gpus,
            artifact_dir=self.artifact_dir,
            target_layers=target_layers,
            bad_prompts=bad_prompts,
            good_prompts=good_prompts,
            max_rounds=self.settings.anneal_max_rounds,
            initial_sigma=self.settings.anneal_initial_sigma,
            sigma_decay=self.settings.anneal_sigma_decay,
            sigma_min=self.settings.anneal_sigma_min,
            patience=self.settings.anneal_patience,
            eval_interval=self.settings.anneal_eval_interval,
            checkpoint_dir=str(self.checkpoint_dir),
        )

        self.status.current_phase = "annealing_complete"
        self._write_status_file()

        return result



    def _tighten_bounds_from_pareto(self, shrink: float):
        """
        Tighten parameter bounds based on Pareto-optimal trials.

        For each parameter group, compute mean ± shrink*spread of
        Pareto-optimal values. Floor at 10% of original range.
        Updates the stored bounds artifact for workers to read.

        This is the selection pressure between rounds: the search
        space contracts around the best-performing region while the
        full study history preserves global context.
        """
        storage = self._create_storage()
        study = optuna.load_study(
            study_name=self.study_name,
            storage=storage,
        )

        best_trials = study.best_trials
        if len(best_trials) < 2:
            print("  * [yellow]Not enough Pareto trials for bound tightening[/]")
            return

        # Collect parameter values from Pareto-optimal trials
        param_values: dict[str, list[float]] = {}

        for t in best_trials:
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

        # Load current bounds from artifact
        bounds_path = self.artifact_dir / "param_bounds.json"
        if bounds_path.exists():
            import json
            with open(bounds_path) as f:
                current_bounds = json.load(f)
            # Convert lists back to tuples
            current_bounds = {k: tuple(v) for k, v in current_bounds.items()}
        else:
            # Use defaults — will be set by first round's workers
            print("  * [yellow]No bounds artifact found, using defaults[/]")
            return

        original_bounds = dict(current_bounds)

        print(f"  * Tightening bounds from {len(best_trials)} Pareto trials (shrink={shrink}):")

        for key, values in param_values.items():
            if len(values) < 2:
                continue
            mean_val = sum(values) / len(values)
            spread = max(values) - min(values)
            orig_range = original_bounds[key][1] - original_bounds[key][0]
            margin = max(spread * shrink, 0.05 * orig_range)
            new_low = max(original_bounds[key][0], mean_val - margin)
            new_high = min(original_bounds[key][1], mean_val + margin)

            if new_low < new_high:
                old = current_bounds.get(key, original_bounds[key])
                current_bounds[key] = (new_low, new_high)
                print(
                    f"    {key}: [{old[0]:.3f}, {old[1]:.3f}] → "
                    f"[{new_low:.3f}, {new_high:.3f}]"
                )

        # Save tightened bounds for workers
        import json
        with open(bounds_path, "w") as f:
            json.dump({k: list(v) for k, v in current_bounds.items()}, f, indent=2)
        print(f"  * Bounds saved to {bounds_path}")

    # ══════════════════════════════════════════════════════════════════
    # Results
    # ══════════════════════════════════════════════════════════════════

    def get_pareto_front(self) -> list[dict]:
        """
        Load the Optuna study and return Pareto-optimal trials
        as a list of dicts with trial attributes.
        """
        storage = self._create_storage()
        study = optuna.load_study(
            study_name=self.study_name,
            storage=storage,
        )

        best_trials = study.best_trials
        results = []

        for trial in sorted(best_trials, key=lambda t: t.user_attrs.get("refusals", 999)):
            results.append({
                "trial_number": trial.number,
                "refusals": trial.user_attrs.get("refusals"),
                "kl_divergence": trial.user_attrs.get("kl_divergence"),
                "kl_headline": trial.user_attrs.get("kl_headline"),
                "mean_entropy": trial.user_attrs.get("mean_entropy"),
                "categories": trial.user_attrs.get("categories"),
                "direction_index": trial.user_attrs.get("direction_index"),
                "direction_gates": trial.user_attrs.get("direction_gates"),
                "parameters": trial.user_attrs.get("parameters"),
                "worker_rank": trial.user_attrs.get("worker_rank"),
                "values": trial.values,
            })

        return results

    def get_total_trials(self) -> int:
        """Return total completed trial count from the study."""
        storage = self._create_storage()
        study = optuna.load_study(
            study_name=self.study_name,
            storage=storage,
        )
        return len(study.trials)

    # ══════════════════════════════════════════════════════════════════
    # Internal helpers
    # ══════════════════════════════════════════════════════════════════

    def _monitor_workers(self, processes: list, poll_interval: float = 5.0):
        """
        Block until all worker processes finish.
        Periodically drains the status queue, updates system resources,
        and writes status file.
        """
        last_report = time.time()

        while any(p.is_alive() for p in processes):
            time.sleep(0.5)
            self._drain_status_queue()

            now = time.time()
            if now - last_report >= poll_interval:
                alive = sum(1 for p in processes if p.is_alive())
                self.status.active_workers = alive
                self.status.elapsed_seconds = now - last_report
                completed = self.status.completed_trials
                pruned = self.status.pruned_trials
                total = self.status.total_trials
                print(
                    f"  [grey50]Progress: {completed}/{total} completed, "
                    f"{pruned} pruned, {alive} workers active[/]"
                )
                # Always write status with fresh system resources
                self._write_status_file()
                last_report = now

        # Final drain and status write
        self._drain_status_queue()
        self._write_status_file()

        # Check for worker failures
        for p in processes:
            p.join()
            if p.exitcode != 0:
                print(f"  [red]WARNING: {p.name} exited with code {p.exitcode}[/]")
