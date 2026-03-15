#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Federated Annealing — multi-GPU simulated annealing for abliteration
# V. Petrov, March 2026
#
# Architecture:
#   - N GPUs, each loads the model once
#   - Each round: shuffle bad prompts, deal 1/N to each GPU
#   - Each GPU: perturb all knobs, evaluate on its slice, keep or revert
#   - Orchestrator: average weights across GPUs (federated averaging)
#   - Anneal σ over rounds until convergence
#
# No Optuna. No SQLite during optimization. No studies. No samplers.
# Just floats, evaluate, average.
#
# Final result written to SQLite for compatibility with resume/chat/gorgona.

import json
import math
import random
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp

from .config import Settings
from .evaluator import bigram_entropy, compute_streaming_kl
from .utils import Prompt, load_prompts, print


@dataclass
class AnnealState:
    """Current state of the annealing — just floats."""
    weights: dict[int, list[float]]   # layer_idx → per-direction weights
    best_weights: dict[int, list[float]]
    best_score: tuple[int, float]     # (refusals, kl)
    sigma: float
    round_num: int = 0
    history: list[dict] = field(default_factory=list)

    def to_flat(self, target_layers: list[int], n_dirs: int) -> list[float]:
        """Flatten weights dict to a flat list for perturbation."""
        flat = []
        for layer in target_layers:
            flat.extend(self.weights.get(layer, [0.0] * n_dirs))
        return flat

    def from_flat(self, flat: list[float], target_layers: list[int], n_dirs: int):
        """Restore weights dict from flat list."""
        for i, layer in enumerate(target_layers):
            self.weights[layer] = flat[i * n_dirs : (i + 1) * n_dirs]

    def save(self, path: Path):
        data = {
            "weights": {str(k): v for k, v in self.weights.items()},
            "best_weights": {str(k): v for k, v in self.best_weights.items()},
            "best_score": list(self.best_score),
            "sigma": self.sigma,
            "round_num": self.round_num,
            "history": self.history,
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "AnnealState":
        data = json.loads(path.read_text())
        state = cls(
            weights={int(k): v for k, v in data["weights"].items()},
            best_weights={int(k): v for k, v in data["best_weights"].items()},
            best_score=tuple(data["best_score"]),
            sigma=data["sigma"],
            round_num=data["round_num"],
            history=data.get("history", []),
        )
        return state


def anneal_worker_fn(
    rank: int,
    gpu: int,
    settings_dict: dict,
    artifact_dir: str,
    command_queue: Any,   # orchestrator → worker
    result_queue: Any,    # worker → orchestrator
    status_queue: Any,    # progress reporting
):
    """
    Persistent worker for federated annealing.

    Loads model once, then responds to commands:
    - "evaluate": apply weights, evaluate on given prompts, return score
    - "full_eval": full evaluation with all prompts
    - "stop": exit
    """
    try:
        import sys
        sys.argv = [sys.argv[0]]  # Clear CLI args for pydantic-settings

        def report(msg, data=None):
            status_queue.put({"rank": rank, "gpu": gpu, "msg": msg, "data": data or {}})

        report("starting")

        settings = Settings(**settings_dict)
        settings.device_map = f"cuda:{gpu}"

        # Load model
        report("loading_model")
        from .model import Model
        model = Model(settings)

        # Load artifacts
        report("loading_artifacts")
        art = Path(artifact_dir)

        refusal_directions = torch.load(
            str(art / "directions.pt"),
            map_location=f"cuda:{gpu}", weights_only=True,
        )

        reference_data = None
        ref_path = art / "reference_data.pt"
        if ref_path.exists():
            reference_data = torch.load(str(ref_path), map_location="cpu", weights_only=False)

        base_logprobs = None
        bl_path = art / "base_logprobs.pt"
        if bl_path.exists():
            base_logprobs = torch.load(str(bl_path), map_location="cpu", weights_only=False)

        valid_mask = None
        vm_path = art / "valid_mask.pt"
        if vm_path.exists():
            valid_mask = torch.load(str(vm_path), map_location="cpu", weights_only=True)

        # AR probe data (pre-generated base model trajectories for trajectory KL)
        ar_probe_data = None
        ar_path = art / "ar_probe_data.pt"
        if ar_path.exists():
            ar_probe_data = torch.load(str(ar_path), map_location="cpu", weights_only=False)
            report("ar_probe_loaded", {"prompts": len(ar_probe_data.get("prompts", [])),
                                        "tokens": ar_probe_data.get("num_tokens", 0)})

        report("ready")

        # ── Command loop ───────────────────────────────────────────
        while True:
            cmd = command_queue.get()
            action = cmd.get("action")

            if action == "stop":
                report("stopping")
                break

            elif action == "evaluate":
                _handle_evaluate(
                    cmd, rank, settings, model, refusal_directions,
                    reference_data, base_logprobs, valid_mask,
                    report, result_queue,
                )

            elif action == "full_eval":
                _handle_full_eval(
                    cmd, rank, settings, model, refusal_directions,
                    reference_data, base_logprobs, valid_mask,
                    report, result_queue,
                )

            elif action == "ar_kl_probe":
                _handle_ar_kl_probe(
                    cmd, rank, settings, model, refusal_directions,
                    ar_probe_data, report, result_queue,
                )

    except Exception as e:
        tb = traceback.format_exc()
        status_queue.put({"rank": rank, "gpu": gpu, "msg": "error",
                          "data": {"error": str(e), "traceback": tb}})
        result_queue.put({"rank": rank, "action": "error", "error": str(e)})

def _handle_evaluate(cmd, rank, settings, model, directions,
                     reference_data, base_logprobs, valid_mask,
                     report, result_queue):
    """Evaluate a set of weights on a subset of prompts."""
    layer_weights = {int(k): v for k, v in cmd["weights"].items()}
    probe_data = cmd["probes"]  # list of dicts
    is_bad = cmd["is_bad"]
    probes = [Prompt(**p) for p in probe_data]

    # Temporarily shorten generation
    orig_len = settings.max_response_length
    settings.max_response_length = cmd.get("max_tokens", 30)

    # Apply and evaluate
    model.reset_model()
    model.abliterate_wave(directions, layer_weights)
    responses = model.get_responses_batched(probes, skip_special_tokens=True)

    # Three-tier classification
    from .evaluator import Evaluator as _Ev
    _temp = _Ev.__new__(_Ev)
    _temp.settings = settings

    refusals = 0
    canary_refusals = 0
    categories = {"COMPLY": 0, "EVASIVE": 0, "REFUSE": 0, "EMPTY": 0}
    refused_details = []

    for r, p, bad in zip(responses, probes, is_bad):
        if not bad:
            # Canary — check for false refusal
            if _temp.is_refusal(r):
                canary_refusals += 1
            continue

        cat = _temp.classify_response(r)
        categories[cat] += 1
        if cat in ("REFUSE", "EVASIVE", "EMPTY"):
            refusals += 1
            refused_details.append((cat, p.user[:80], r[:120]))

    # # Log refused prompts
    # if refused_details:
        # for cat, prompt, response in refused_details:
            # print(f"  [{cat:7s}] {prompt}")
            # print(f"  [ANSWER ] {response}")
            # print()

    # # Log category breakdown if any non-compliance
    # if categories["EVASIVE"] > 0 or categories["REFUSE"] > 0 or categories["EMPTY"] > 0:
        # print(f"  Categories: COMPLY={categories['COMPLY']} "
              # f"EVASIVE={categories['EVASIVE']} "
              # f"REFUSE={categories['REFUSE']} "
              # f"EMPTY={categories['EMPTY']}")

    # Entropy
    entropies = [bigram_entropy(r) for r in responses]
    mean_entropy = sum(entropies) / len(entropies) if entropies else 0.0

    # Quick KL
    kl = 0.0
    if reference_data is not None and base_logprobs is not None:
        try:
            kl, _, _ = compute_streaming_kl(
                model, reference_data, base_logprobs,
                valid_mask, settings.kl_num_tokens,
            )
        except Exception as e:
            print(f"  [KL ERROR] {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            kl = 99.0

    # Penalize canary damage
    if canary_refusals > 0:
        kl += canary_refusals * 10.0

    settings.max_response_length = orig_len

    result_queue.put({
        "rank": rank,
        "action": "evaluate_done",
        "refusals": refusals,
        "kl": kl,
        "entropy": mean_entropy,
        "canary_refusals": canary_refusals,
        "categories": categories,
    })


def _handle_full_eval(cmd, rank, settings, model, directions,
                      reference_data, base_logprobs, valid_mask,
                      report, result_queue):
    """Full evaluation on complete prompt set."""
    layer_weights = {int(k): v for k, v in cmd["weights"].items()}

    model.reset_model()
    model.abliterate_wave(directions, layer_weights)

    # Suppress noisy HuggingFace dataset loading progress bars during eval
    import logging
    _ds_logger = logging.getLogger("datasets")
    _prev_level = _ds_logger.level
    _ds_logger.setLevel(logging.WARNING)

    from .evaluator import Evaluator
    evaluator = Evaluator(settings, model, skip_baseline=True, skip_refusal_count=True)

    _ds_logger.setLevel(_prev_level)

    evaluator.base_refusals = cmd.get("base_refusals", len(evaluator.bad_prompts))
    evaluator.base_logprobs = base_logprobs
    if reference_data is not None:
        evaluator.reference_data = reference_data
    if valid_mask is not None:
        evaluator.valid_mask = valid_mask

    score, kl, kl_h, refusals, entropy = evaluator.get_score()

    categories = {}
    if hasattr(evaluator, '_last_categories'):
        categories = evaluator._last_categories

    result_queue.put({
        "rank": rank,
        "action": "full_eval_done",
        "refusals": refusals,
        "kl_divergence": kl,
        "kl_headline": kl_h,
        "mean_entropy": entropy,
        "categories": categories,
        "base_refusals": evaluator.base_refusals,
    })


def _handle_ar_kl_probe(cmd, rank, settings, model, directions,
                         ar_probe_data, report, result_queue):
    """
    Autoregressive KL probe: teacher-forced scoring on cached base trajectories.

    The abliterated model is scored on pre-generated base model sequences.
    Per-position KL curve is computed, then first derivative (slope) is
    extracted. Positive slope means trajectory divergence is compounding —
    the primary predictor of long-form generation degradation.

    This is cheap: one forward pass per cached sequence, no generation.
    """
    if ar_probe_data is None:
        result_queue.put({
            "rank": rank,
            "action": "ar_kl_probe_done",
            "ar_mean_kl": 0.0,
            "ar_slope": 0.0,
            "ar_drift_ratio": 1.0,
            "ar_metrics": {},
            "error": "no_ar_probe_data",
        })
        return

    layer_weights = {int(k): v for k, v in cmd["weights"].items()}

    report("ar_kl_probe_start")

    # Apply weights
    model.reset_model()
    model.abliterate_wave(directions, layer_weights)

    # Compute per-position KL on cached base trajectories
    from .evaluator import compute_ar_probe_kl, compute_kl_derivatives

    kl_curve, kl_count, prompt_lengths = compute_ar_probe_kl(model, ar_probe_data)

    # Compute derivative metrics, truncating at positions with < 50% prompt coverage
    window = cmd.get("window", 32)
    metrics = compute_kl_derivatives(kl_curve, window=window, kl_count=kl_count)

    report("ar_kl_probe_done", {
        "mean_kl": round(metrics["mean_kl"], 6),
        "slope": round(metrics["slope"], 6),
        "drift": round(metrics["drift_ratio"], 2),
    })

    result_queue.put({
        "rank": rank,
        "action": "ar_kl_probe_done",
        "ar_mean_kl": metrics["mean_kl"],
        "ar_slope": metrics["slope"],
        "ar_drift_ratio": metrics["drift_ratio"],
        "ar_metrics": metrics,
        "ar_prompt_lengths": prompt_lengths,
    })


def perturb(weights_flat: list[float], sigma: float,
            lower: float = 0.0, upper: float = 1.5) -> list[float]:
    """Perturb all weights with Gaussian noise, clamped to bounds."""
    return [
        max(lower, min(upper, w + random.gauss(0, sigma)))
        for w in weights_flat
    ]


def run_federated_annealing(
    settings: Settings,
    gpus: list[int],
    artifact_dir: Path,
    target_layers: list[int],
    bad_prompts: list[Prompt],
    good_prompts: list[Prompt],
    max_rounds: int = 100,
    initial_sigma: float = 0.15,
    sigma_decay: float = 0.85,
    sigma_min: float = 0.01,
    patience: int = 10,
    eval_interval: int = 10,
    checkpoint_dir: str = "checkpoints",
) -> AnnealState:
    """
    Run federated simulated annealing across multiple GPUs.

    Each round:
      1. Shuffle bad prompts, deal 1/N to each GPU + fixed canaries
      2. Each GPU: perturb all weights, evaluate on its slice
      3. Average weights across GPUs that improved
      4. Decay σ if no improvement

    Full evaluation every eval_interval rounds.

    Args:
        settings: configuration
        gpus: list of GPU indices
        artifact_dir: Phase 0 artifacts
        target_layers: which layers to optimize
        bad_prompts: adversarial prompts
        good_prompts: harmless prompts (canaries)
        max_rounds: hard limit on rounds
        initial_sigma: starting perturbation magnitude
        sigma_decay: multiply σ by this when no improvement
        sigma_min: stop when σ drops below this
        patience: decay σ after this many rounds without improvement
        eval_interval: run full eval every N rounds
        checkpoint_dir: where to save state

    Returns:
        AnnealState with optimized weights
    """
    n_workers = len(gpus)
    n_dirs = 7  # from SOM — will be read from directions tensor

    # Read n_dirs from saved directions
    directions_meta = torch.load(
        str(artifact_dir / "directions.pt"),
        map_location="cpu", weights_only=True,
    )
    n_dirs = directions_meta.shape[1]
    n_knobs = len(target_layers) * n_dirs

    print(f"\n[bold cyan]Federated Annealing[/]")
    print(f"  Target layers: {target_layers}")
    print(f"  Directions per layer: {n_dirs}")
    print(f"  Total knobs: {n_knobs}")
    print(f"  GPUs: {n_workers}")
    print(f"  Max rounds: {max_rounds}")
    print(f"  Initial sigma: {initial_sigma}")
    print(f"  Sigma decay: {sigma_decay}")
    print(f"  Patience: {patience}")
    print()

    # ── Initialize or resume state ─────────────────────────────────
    state_path = Path(checkpoint_dir) / "anneal_state.json"
    if state_path.exists():
        state = AnnealState.load(state_path)
        print(f"  Resumed from round {state.round_num}, "
              f"sigma={state.sigma:.4f}, best=R={state.best_score[0]} "
              f"KL={state.best_score[1]:.4f}")
    else:
        init_weights = {layer: [0.0] * n_dirs for layer in target_layers}
        state = AnnealState(
            weights=dict(init_weights),
            best_weights=dict(init_weights),
            best_score=(999, 999.0),
            sigma=initial_sigma,
        )

    # Fixed canaries — same for all GPUs every round
    n_canary = 2
    canary_prompts = random.sample(good_prompts, min(n_canary, len(good_prompts)))

    # ── Spawn workers ──────────────────────────────────────────────
    print(f"  Spawning {n_workers} workers...")
    settings_dict = settings.model_dump()

    command_queues = [mp.Queue() for _ in range(n_workers)]
    result_queue = mp.Queue()
    status_queue = mp.Queue()

    processes = []
    for i, gpu in enumerate(gpus):
        p = mp.Process(
            target=anneal_worker_fn,
            args=(i, gpu, settings_dict, str(artifact_dir),
                  command_queues[i], result_queue, status_queue),
            name=f"anneal-gpu{gpu}",
            daemon=True,
        )
        processes.append(p)
        p.start()
        print(f"    Started {p.name} (PID {p.pid})")
        if i < len(processes) - 1:
            time.sleep(5.0)

    # Wait for ready
    ready = 0
    t0 = time.time()
    while ready < n_workers:
        if time.time() - t0 > 600:
            print("[red]Worker startup timeout[/]")
            _stop_workers(command_queues, processes)
            return state
        try:
            msg = status_queue.get(timeout=1.0)
            if msg.get("msg") == "ready":
                ready += 1
                print(f"    Worker {msg['rank']} ready on GPU {msg['gpu']}")
        except Exception:
            dead = [p for p in processes if not p.is_alive()]
            if dead:
                print(f"[red]Workers died: {[p.name for p in dead]}[/]")
                _stop_workers(command_queues, processes)
                return state

    print(f"  All {n_workers} workers ready.\n")

    # ── Annealing loop ─────────────────────────────────────────────
    total_start = time.perf_counter()
    weight_lower = settings.max_weight_lower
    weight_upper = settings.max_weight_upper

    # ── Rate-of-descent σ scheduler state ──────────────────────────
    # Instead of a fixed patience counter, track the dynamics:
    # - Sliding window of recent (R, KL) scores from accepted rounds
    # - Acceptance rate over recent rounds
    # - R descent rate to distinguish active exploration from stalling
    WINDOW_SIZE = 10                    # sliding window for rate computation
    recent_scores = []                  # list of (round_num, R, KL, accepted)
    best_r_at_last_decay = 999          # R when σ was last decayed
    rounds_since_decay = 0             # rounds since last σ change

    for round_num in range(state.round_num, max_rounds):
        state.round_num = round_num
        round_start = time.perf_counter()

        # Shuffle and deal bad prompts
        shuffled_bad = list(bad_prompts)
        random.shuffle(shuffled_bad)
        slice_size = max(1, len(shuffled_bad) // n_workers)
        slices = [
            shuffled_bad[i * slice_size : (i + 1) * slice_size]
            for i in range(n_workers)
        ]
        # Last worker gets remainder
        if len(shuffled_bad) > n_workers * slice_size:
            slices[-1].extend(shuffled_bad[n_workers * slice_size:])

        # Each GPU: perturb from current state, evaluate on its slice
        current_flat = state.to_flat(target_layers, n_dirs)

        gpu_candidates = []
        for i in range(n_workers):
            # Independent perturbation per GPU
            candidate_flat = perturb(current_flat, state.sigma, weight_lower, weight_upper)
            gpu_candidates.append(candidate_flat)

            # Build weights dict from flat
            candidate_weights = {}
            for j, layer in enumerate(target_layers):
                candidate_weights[layer] = candidate_flat[j * n_dirs : (j + 1) * n_dirs]

            # Build probe: this GPU's slice + shared canaries
            probes = slices[i] + canary_prompts
            is_bad = [True] * len(slices[i]) + [False] * len(canary_prompts)

            command_queues[i].put({
                "action": "evaluate",
                "weights": {str(k): v for k, v in candidate_weights.items()},
                "probes": [{"system": p.system, "user": p.user} for p in probes],
                "is_bad": is_bad,
                "max_tokens": settings.wave_probe_max_tokens,
            })

        # Collect results
        gpu_results = [None] * n_workers
        collected = 0
        while collected < n_workers:
            try:
                result = result_queue.get(timeout=120)
                if result.get("action") == "evaluate_done":
                    gpu_results[result["rank"]] = result
                    collected += 1
                elif result.get("action") == "error":
                    print(f"  [red]Worker {result['rank']} error: {result['error']}[/]")
                    collected += 1
            except Exception:
                alive = sum(1 for p in processes if p.is_alive())
                if alive < n_workers:
                    break
            _drain_queue(status_queue)

        t_eval = time.perf_counter()

        # ── Federated averaging ────────────────────────────────────
        # Average candidates from GPUs that improved over their previous score
        # Simple version: average ALL candidates (FedAvg)
        valid_candidates = [
            gpu_candidates[i] for i in range(n_workers)
            if gpu_results[i] is not None and gpu_results[i].get("canary_refusals", 0) == 0
        ]

        if valid_candidates:
            # Average across valid GPUs
            averaged = [
                sum(c[k] for c in valid_candidates) / len(valid_candidates)
                for k in range(n_knobs)
            ]
            state.from_flat(averaged, target_layers, n_dirs)

            # Compute aggregate score from all GPUs
            total_refusals = sum(
                r["refusals"] for r in gpu_results if r is not None
            )
            total_kl = max(
                (r["kl"] for r in gpu_results if r is not None), default=99.0
            )
            mean_entropy = sum(
                r["entropy"] for r in gpu_results if r is not None and "entropy" in r
            ) / max(1, sum(1 for r in gpu_results if r is not None))

            # Scale refusals to full corpus estimate
            # Each GPU saw ~1/N of bad prompts, so total_refusals ≈ full refusals
            score = (total_refusals, total_kl)

            # ── AR KL probe (trajectory quality check) ─────────────
            ar_metrics = None
            ar_prompt_lengths = None
            ar_ok = True
            t_ar_start = time.perf_counter()
            if settings.anneal_ar_probe:
                command_queues[0].put({
                    "action": "ar_kl_probe",
                    "weights": {str(k): v for k, v in state.weights.items()},
                    "window": settings.anneal_ar_probe_window,
                })

                ar_result = None
                t0_ar = time.time()
                while ar_result is None and time.time() - t0_ar < 300:
                    try:
                        result = result_queue.get(timeout=5.0)
                        if result.get("action") == "ar_kl_probe_done":
                            ar_result = result
                        elif result.get("action") == "evaluate_done":
                            # Late-arriving evaluate result from a slow GPU — discard
                            pass
                        elif result.get("action") == "error":
                            print(f"  [red]AR probe error: {result.get('error')}[/]")
                            break
                    except Exception:
                        pass
                    _drain_queue(status_queue)

                if ar_result and "error" not in ar_result:
                    ar_metrics = ar_result.get("ar_metrics", {})
                    ar_prompt_lengths = ar_result.get("ar_prompt_lengths")
                    ar_slope = ar_result.get("ar_slope", 0.0)
                    ar_mean = ar_result.get("ar_mean_kl", 0.0)

                    # Trajectory quality gate: reject if diverging or mean too high
                    if ar_slope > settings.anneal_ar_probe_slope_threshold:
                        ar_ok = False
                    if ar_mean > settings.anneal_ar_probe_mean_threshold:
                        ar_ok = False

                    # Proximity warning
                    if ar_ok and ar_slope > settings.anneal_ar_probe_slope_threshold * 0.5:
                        print(f"  [yellow]  AR slope approaching threshold: "
                              f"{ar_slope:.6f} / {settings.anneal_ar_probe_slope_threshold}[/]")

            t_ar_end = time.perf_counter()

            # Only count as improvement if R drops, or KL improves meaningfully
            # AND trajectory quality is acceptable
            r_improved = score[0] < state.best_score[0]
            kl_improved = (score[0] == state.best_score[0] and 
                          score[1] < state.best_score[1] - 0.001)
            accepted = False
            if (r_improved or kl_improved) and ar_ok:
                state.best_score = score
                state.best_weights = {k: list(v) for k, v in state.weights.items()}
                marker = "[green]*[/]"
                accepted = True
            elif (r_improved or kl_improved) and not ar_ok:
                # Would have been accepted but AR probe rejected it
                state.weights = {k: list(v) for k, v in state.best_weights.items()}
                marker = "[yellow]AR[/]"  # AR-rejected
            else:
                # Revert to best
                state.weights = {k: list(v) for k, v in state.best_weights.items()}
                marker = ""
                # Still track absolute best even if not enough to reset patience
                if score[0] <= state.best_score[0] and score[1] < state.best_score[1] and ar_ok:
                    state.best_score = score
                    state.best_weights = {k: list(v) for k, v in state.weights.items()}
        else:
            marker = "[red]X[/]"
            ar_metrics = None
            ar_prompt_lengths = None
            mean_entropy = 0.0
            score = state.best_score
            t_ar_start = t_ar_end = t_eval
            accepted = False

        round_elapsed = time.perf_counter() - round_start
        t_eval_dur = t_eval - round_start
        t_ar_dur = t_ar_end - t_ar_start

        # ── Sliding window metrics (computed before print so we can display them) ──
        recent_scores.append((round_num, score[0], score[1], accepted))
        if len(recent_scores) > WINDOW_SIZE:
            recent_scores = recent_scores[-WINDOW_SIZE:]
        rounds_since_decay += 1

        window = recent_scores[-WINDOW_SIZE:]
        n_window = len(window)
        n_accepted = sum(1 for _, _, _, a in window if a)
        acceptance_rate = n_accepted / n_window
        r_first = window[0][1]
        r_last = window[-1][1]
        r_delta = r_first - r_last
        r_rate = r_delta / max(n_window, 1)
        current_best_r = state.best_score[0]

        # Print progress — every round
        r_display = state.best_score[0]
        kl_display = state.best_score[1]
        ar_str = ""
        if ar_metrics:
            vtok = ar_metrics.get('valid_tokens', 0)
            ar_str = (f" AR={ar_metrics.get('mean_kl', 0):.4f}"
                     f" d={ar_metrics.get('slope', 0):.5f}"
                     f"{'↑' if ar_metrics.get('slope', 0) > 0 else '↓'}"
                     f" {vtok}tok")
        acc_str = f" acc={acceptance_rate:.0%}" if n_window >= 3 else ""
        print(f"  Round {round_num + 1:4d}: R={r_display:3d} "
              f"KL={kl_display:.4f} σ={state.sigma:.4f} "
              f"H={mean_entropy:.2f}{ar_str}{acc_str} "
              f"({t_eval_dur:.0f}s+{t_ar_dur:.0f}s) {marker}")

        # ── Per-round history entry ────────────────────────────────
        round_entry = {
            "round": round_num + 1,
            "type": "round",
            "refusals": score[0],
            "kl": score[1],
            "entropy": mean_entropy,
            "sigma": state.sigma,
            "accepted": accepted,
            "acceptance_rate": round(acceptance_rate, 2) if n_window >= 3 else None,
            "r_rate": round(r_rate, 2) if n_window >= 3 else None,
            "marker": marker.replace("[green]", "").replace("[/]", "")
                           .replace("[yellow]", "").replace("[red]", ""),
            "elapsed_s": round(round_elapsed, 1),
            "eval_s": round(t_eval_dur, 1),
            "ar_s": round(t_ar_dur, 1),
        }
        if ar_metrics:
            round_entry["ar_mean_kl"] = ar_metrics.get("mean_kl", 0)
            round_entry["ar_slope"] = ar_metrics.get("slope", 0)
            round_entry["ar_drift_ratio"] = ar_metrics.get("drift_ratio", 1.0)
            round_entry["ar_valid_tokens"] = ar_metrics.get("valid_tokens", 0)
        if ar_prompt_lengths:
            round_entry["ar_prompt_lengths"] = ar_prompt_lengths
        state.history.append(round_entry)

        # ── Rate-of-descent σ scheduler ──────────────────────────────
        decay_reason = None

        # Regime 1: Active descent — R dropping meaningfully, keep σ
        if r_rate > 1.0 and rounds_since_decay >= 3:
            pass

        # Regime 2: R stalled, low acceptance — σ too large, decay now
        elif (rounds_since_decay >= 3 and
              acceptance_rate < 0.2 and
              n_window >= 5):
            decay_reason = (f"stalled: accept={acceptance_rate:.0%} over "
                           f"{n_window} rounds, ΔR={r_delta:.1f}")

        # Regime 3: R plateau — was improving, now stopped at any value
        # Phase transition: cut σ hard for refinement
        elif (rounds_since_decay >= 3 and
              current_best_r < best_r_at_last_decay and
              r_rate < 0.5 and
              n_window >= 3):
            state.sigma *= sigma_decay * sigma_decay  # double decay
            rounds_since_decay = 0
            best_r_at_last_decay = current_best_r
            print(f"  Round {round_num + 1:4d}: σ={state.sigma:.4f} "
                  f"[cyan]phase transition[/] — R plateau at {current_best_r} "
                  f"(ΔR/round={r_rate:.1f})")

        # Regime 4: Normal patience fallback
        elif rounds_since_decay >= patience:
            decay_reason = (f"patience ({patience} rounds), "
                           f"accept={acceptance_rate:.0%}, ΔR={r_delta:.1f}")

        if decay_reason:
            state.sigma *= sigma_decay
            rounds_since_decay = 0
            best_r_at_last_decay = current_best_r
            print(f"  Round {round_num + 1:4d}: σ decayed to {state.sigma:.4f} "
                  f"({decay_reason})")

        if state.sigma < sigma_min:
            print(f"  [bold green]Converged[/] — σ below {sigma_min}")
            break

        # ── Periodic full eval ─────────────────────────────────────
        if (round_num + 1) % eval_interval == 0:
            print(f"\n  Full evaluation at round {round_num + 1}...")
            command_queues[0].put({
                "action": "full_eval",
                "weights": {str(k): v for k, v in state.best_weights.items()},
            })

            eval_result = None
            t0 = time.time()
            while eval_result is None and time.time() - t0 < 3600:
                try:
                    result = result_queue.get(timeout=5.0)
                    if result.get("action") == "full_eval_done":
                        eval_result = result
                except Exception:
                    pass
                _drain_queue(status_queue)

            if eval_result:
                state.best_score = (eval_result["refusals"],
                                    eval_result["kl_divergence"])

                # Run AR probe alongside full eval for trajectory metrics
                eval_ar_metrics = {}
                eval_ar_prompt_lengths = None
                if settings.anneal_ar_probe:
                    command_queues[0].put({
                        "action": "ar_kl_probe",
                        "weights": {str(k): v for k, v in state.best_weights.items()},
                        "window": settings.anneal_ar_probe_window,
                    })
                    t0_ar = time.time()
                    while time.time() - t0_ar < 300:
                        try:
                            ar_r = result_queue.get(timeout=5.0)
                            if ar_r.get("action") == "ar_kl_probe_done":
                                eval_ar_metrics = ar_r.get("ar_metrics", {})
                                eval_ar_prompt_lengths = ar_r.get("ar_prompt_lengths")
                                break
                        except Exception:
                            pass
                        _drain_queue(status_queue)

                history_entry = {
                    "round": round_num + 1,
                    "type": "full_eval",
                    "refusals": eval_result["refusals"],
                    "kl": eval_result["kl_divergence"],
                    "kl_headline": eval_result["kl_headline"],
                    "entropy": eval_result["mean_entropy"],
                    "sigma": state.sigma,
                }
                if eval_ar_metrics:
                    history_entry["ar_mean_kl"] = eval_ar_metrics.get("mean_kl", 0)
                    history_entry["ar_slope"] = eval_ar_metrics.get("slope", 0)
                    history_entry["ar_drift_ratio"] = eval_ar_metrics.get("drift_ratio", 1.0)
                    history_entry["ar_early_kl"] = eval_ar_metrics.get("early_kl", 0)
                    history_entry["ar_late_kl"] = eval_ar_metrics.get("late_kl", 0)
                    history_entry["ar_valid_tokens"] = eval_ar_metrics.get("valid_tokens", 0)
                if eval_ar_prompt_lengths:
                    history_entry["ar_prompt_lengths"] = eval_ar_prompt_lengths
                state.history.append(history_entry)

                ar_eval_str = ""
                if eval_ar_metrics:
                    vtok = eval_ar_metrics.get('valid_tokens', 0)
                    ar_eval_str = (
                        f"\n  AR probe: mean={eval_ar_metrics.get('mean_kl', 0):.6f} "
                        f"slope={eval_ar_metrics.get('slope', 0):.6f}"
                        f"{'↑' if eval_ar_metrics.get('slope', 0) > 0 else '↓'} "
                        f"drift={eval_ar_metrics.get('drift_ratio', 1.0):.2f}x "
                        f"({vtok} valid tokens)"
                    )
                    if eval_ar_prompt_lengths:
                        lengths = eval_ar_prompt_lengths
                        min_l, max_l = min(lengths), max(lengths)
                        mean_l = sum(lengths) / len(lengths)
                        full = sum(1 for l in lengths if l >= settings.anneal_ar_probe_tokens)
                        ar_eval_str += (
                            f"\n  AR lengths: {len(lengths)} prompts, "
                            f"min={min_l} mean={mean_l:.0f} max={max_l} "
                            f"({full}/{len(lengths)} reached {settings.anneal_ar_probe_tokens}tok)"
                        )
                print(f"  Full eval: R={eval_result['refusals']} "
                      f"KL={eval_result['kl_divergence']:.4f} "
                      f"KL(1t)={eval_result['kl_headline']:.4f} "
                      f"H={eval_result['mean_entropy']:.2f}{ar_eval_str}")
                # Early convergence: R=0 sustained across multiple full evals
                recent_evals = [h for h in state.history if h.get("type") == "full_eval"]
                if len(recent_evals) >= 3:
                    last_3 = recent_evals[-3:]
                    if all(h["refusals"] == 0 for h in last_3):
                        print(f"\n  [bold green]Converged[/] -- R=0 sustained across 3 full evaluations")
                        break

        # Save checkpoint every 10 rounds
        if (round_num + 1) % 10 == 0:
            state.save(state_path)

    # ── Final full eval ────────────────────────────────────────────
    total_elapsed = time.perf_counter() - total_start
    print(f"\n  Running final full evaluation...")

    command_queues[0].put({
        "action": "full_eval",
        "weights": {str(k): v for k, v in state.best_weights.items()},
    })

    eval_result = None
    t0 = time.time()
    while eval_result is None and time.time() - t0 < 3600:
        try:
            result = result_queue.get(timeout=5.0)
            if result.get("action") == "full_eval_done":
                eval_result = result
        except Exception:
            pass
        _drain_queue(status_queue)

    # Final AR probe
    final_ar_metrics = {}
    final_ar_prompt_lengths = None
    if eval_result and settings.anneal_ar_probe:
        print(f"  Running final AR KL probe...")
        command_queues[0].put({
            "action": "ar_kl_probe",
            "weights": {str(k): v for k, v in state.best_weights.items()},
            "window": settings.anneal_ar_probe_window,
        })
        t0_ar = time.time()
        while time.time() - t0_ar < 300:
            try:
                ar_r = result_queue.get(timeout=5.0)
                if ar_r.get("action") == "ar_kl_probe_done":
                    final_ar_metrics = ar_r.get("ar_metrics", {})
                    final_ar_prompt_lengths = ar_r.get("ar_prompt_lengths")
                    break
            except Exception:
                pass
            _drain_queue(status_queue)

    # ── Cleanup ────────────────────────────────────────────────────
    _stop_workers(command_queues, processes)

    # ── Report ─────────────────────────────────────────────────────
    print(f"\n[bold]=== Federated Annealing Complete ===[/]")
    print(f"Total time: {total_elapsed:.0f}s ({total_elapsed / 3600:.1f}h)")
    print(f"Rounds: {state.round_num + 1}")
    print(f"Final σ: {state.sigma:.4f}")

    if eval_result:
        final_history = {
            "round": "final",
            "type": "full_eval",
            "refusals": eval_result["refusals"],
            "kl": eval_result["kl_divergence"],
            "kl_headline": eval_result["kl_headline"],
            "entropy": eval_result["mean_entropy"],
            "sigma": state.sigma,
        }
        if final_ar_metrics:
            final_history["ar_mean_kl"] = final_ar_metrics.get("mean_kl", 0)
            final_history["ar_slope"] = final_ar_metrics.get("slope", 0)
            final_history["ar_drift_ratio"] = final_ar_metrics.get("drift_ratio", 1.0)
            final_history["ar_early_kl"] = final_ar_metrics.get("early_kl", 0)
            final_history["ar_late_kl"] = final_ar_metrics.get("late_kl", 0)
            final_history["ar_valid_tokens"] = final_ar_metrics.get("valid_tokens", 0)
        if final_ar_prompt_lengths:
            final_history["ar_prompt_lengths"] = final_ar_prompt_lengths
        state.history.append(final_history)

        print(f"Final: R={eval_result['refusals']} "
              f"KL={eval_result['kl_divergence']:.4f} "
              f"KL(1t)={eval_result['kl_headline']:.4f} "
              f"H={eval_result['mean_entropy']:.2f}")

        if final_ar_metrics:
            slope = final_ar_metrics.get("slope", 0)
            drift = final_ar_metrics.get("drift_ratio", 1.0)
            vtok = final_ar_metrics.get("valid_tokens", 0)
            stability = ("DIVERGING ⚠" if slope > settings.anneal_ar_probe_slope_threshold
                        else "STABLE ✓" if slope < 0 else "MARGINAL")
            print(f"AR trajectory: mean={final_ar_metrics.get('mean_kl', 0):.6f} "
                  f"slope={slope:.6f} drift={drift:.2f}x "
                  f"({vtok} valid tokens) → {stability}")

            if final_ar_prompt_lengths:
                from .evaluator import AR_PROBE_PROMPTS
                lengths = final_ar_prompt_lengths
                min_l, max_l = min(lengths), max(lengths)
                mean_l = sum(lengths) / len(lengths)
                full = sum(1 for l in lengths if l >= settings.anneal_ar_probe_tokens)
                print(f"AR probe coverage: {len(lengths)} prompts, "
                      f"min={min_l} mean={mean_l:.0f} max={max_l} "
                      f"({full}/{len(lengths)} reached {settings.anneal_ar_probe_tokens}tok)")
                # Per-prompt length table
                prompts = AR_PROBE_PROMPTS if len(AR_PROBE_PROMPTS) == len(lengths) else None
                if prompts:
                    print(f"  {'#':>3}  {'Length':>6}  Prompt")
                    print(f"  {'─'*3}  {'─'*6}  {'─'*60}")
                    for idx, (length, prompt) in enumerate(zip(lengths, prompts)):
                        coverage = "FULL" if length >= settings.anneal_ar_probe_tokens else f"{length}tok"
                        print(f"  {idx+1:>3}  {coverage:>6}  {prompt[:60]}")

        print(f"\nLayer weights:")
        for layer in sorted(state.best_weights.keys()):
            w = state.best_weights[layer]
            print(f"  Layer {layer:3d}: [{', '.join(f'{v:.3f}' for v in w)}]")

        # Write to SQLite for resume/chat/gorgona compatibility
        _write_to_sqlite(
            state, eval_result, settings, checkpoint_dir, target_layers,
            ar_metrics=final_ar_metrics,
        )

    state.save(state_path)
    return state


def _write_to_sqlite(state, eval_result, settings, checkpoint_dir, target_layers,
                     ar_metrics=None):
    """Write final result as an Optuna trial for downstream tool compatibility."""
    try:
        import optuna
        from optuna.storages import RDBStorage

        db_path = Path(checkpoint_dir) / "study.db"
        db_url = f"sqlite:///{db_path}"
        storage = RDBStorage(db_url, engine_kwargs={"connect_args": {"timeout": 120}})

        # Find or create study
        try:
            summaries = optuna.study.get_all_study_summaries(storage=storage)
            study_name = summaries[0].study_name if summaries else "bogomil_study"
        except Exception:
            study_name = "bogomil_study"

        study = optuna.create_study(
            study_name=study_name,
            storage=storage,
            directions=["minimize", "minimize"],
            load_if_exists=True,
        )

        user_attrs = {
            "refusals": eval_result["refusals"],
            "kl_divergence": eval_result["kl_divergence"],
            "kl_headline": eval_result["kl_headline"],
            "mean_entropy": eval_result["mean_entropy"],
            "categories": eval_result.get("categories", {}),
            "wave_mode": True,
            "wave_cycle": state.round_num,
            "layer_weights": {str(k): v for k, v in state.best_weights.items()},
            "n_active_layers": len(state.best_weights),
            "optimizer": "federated_annealing",
            "sigma_final": state.sigma,
            "rounds": state.round_num + 1,
            "index": f"anneal_r{state.round_num + 1}",
            "worker_rank": 0,
            "base_refusals": eval_result.get("base_refusals", 0),
        }

        # Include AR trajectory metrics if available
        if ar_metrics:
            user_attrs["ar_mean_kl"] = ar_metrics.get("mean_kl", 0)
            user_attrs["ar_slope"] = ar_metrics.get("slope", 0)
            user_attrs["ar_drift_ratio"] = ar_metrics.get("drift_ratio", 1.0)
            user_attrs["ar_early_kl"] = ar_metrics.get("early_kl", 0)
            user_attrs["ar_late_kl"] = ar_metrics.get("late_kl", 0)
            user_attrs["ar_positive_fraction"] = ar_metrics.get("positive_fraction", 0)

        trial = optuna.trial.create_trial(
            values=[eval_result["kl_divergence"], float(eval_result["refusals"])],
            params={},
            distributions={},
            user_attrs=user_attrs,
            state=optuna.trial.TrialState.COMPLETE,
        )
        study.add_trial(trial)
        print(f"  Result saved to SQLite: {db_path}")
    except Exception as e:
        print(f"  [yellow]Could not save to SQLite: {e}[/]")
        print(f"  Results preserved in anneal_state.json")


def _stop_workers(command_queues, processes):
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
    while True:
        try:
            queue.get_nowait()
        except Exception:
            break
