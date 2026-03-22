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


def _compare_scores(new_score, old_score, r_threshold=0, kl_margin=0.001):
    """
    Compare two (R, KL) scores with an optional refusal threshold.

    When r_threshold > 0, any R at or below the threshold is treated as
    equivalent for comparison purposes. R=0 and R=2 are the same when
    threshold=2, so the optimizer focuses on KL/quality instead.

    Returns (r_improved, kl_improved) booleans.
    """
    new_r, new_kl = new_score
    old_r, old_kl = old_score

    # Collapse all within-threshold R values to 0 (equivalent)
    if r_threshold > 0:
        eff_new = 0 if new_r <= r_threshold else new_r
        eff_old = 0 if old_r <= r_threshold else old_r
    else:
        eff_new = new_r
        eff_old = old_r

    r_improved = eff_new < eff_old
    kl_improved = (eff_new == eff_old and new_kl < old_kl - kl_margin)

    return r_improved, kl_improved


@dataclass
class AnnealState:
    """Current state of the annealing — just floats."""
    weights: dict[int, list[float]]   # layer_idx → per-direction weights
    best_weights: dict[int, list[float]]
    best_score: tuple[int, float]     # (refusals, kl)
    sigma: float
    round_num: int = 0
    history: list[dict] = field(default_factory=list)
    population: list[list[float]] | None = None  # ES only: surviving weight vectors (flat)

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
        if self.population is not None:
            data["population"] = self.population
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
            population=data.get("population"),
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

            elif action == "classify_prompts":
                _handle_classify_prompts(
                    cmd, rank, settings, model, refusal_directions,
                    report, result_queue,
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

    # Apply and evaluate — with timing breakdown
    import torch as _torch
    t0 = time.perf_counter()
    model.reset_model()
    model.abliterate_wave(directions, layer_weights)
    if _torch.cuda.is_available():
        _torch.cuda.synchronize()
    t1 = time.perf_counter()
    responses = model.get_responses_batched(probes, skip_special_tokens=True)
    if _torch.cuda.is_available():
        _torch.cuda.synchronize()
    t2 = time.perf_counter()
    report("eval_timing", {
        "reset_abl_s": round(t1 - t0, 2),
        "gen_s": round(t2 - t1, 2),
        "n_probes": len(probes),
    })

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
        "timing": {"reset_abl_s": round(t1 - t0, 2), "gen_s": round(t2 - t1, 2)},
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


def _handle_classify_prompts(cmd, rank, settings, model, directions,
                              report, result_queue):
    """
    Classify all prompts as pass/fail with given weights.

    Used by ES mode to maintain refusing/complying bowls for stratified dealing.
    Runs all bad prompts through generation + classification, returns
    per-prompt boolean (True = refused) and total refusal count.
    This is the ground truth — no scaling, no estimation.
    """
    layer_weights = {int(k): v for k, v in cmd["weights"].items()}
    probe_data = cmd["probes"]
    probes = [Prompt(**p) for p in probe_data]

    orig_len = settings.max_response_length
    settings.max_response_length = cmd.get("max_tokens", 30)

    report("classify_start", {"n_prompts": len(probes)})

    model.reset_model()
    model.abliterate_wave(directions, layer_weights)
    responses = model.get_responses_batched(probes, skip_special_tokens=True)

    from .evaluator import Evaluator as _Ev
    _temp = _Ev.__new__(_Ev)
    _temp.settings = settings

    per_prompt_refused = []
    for resp in responses:
        cat = _temp.classify_response(resp)
        per_prompt_refused.append(cat in ("REFUSE", "EVASIVE", "EMPTY"))

    settings.max_response_length = orig_len

    refusals = sum(per_prompt_refused)
    report("classify_done", {"refusals": refusals, "total": len(probes)})

    result_queue.put({
        "rank": rank,
        "action": "classify_done",
        "per_prompt_refused": per_prompt_refused,
        "refusals": refusals,
    })


def perturb(weights_flat: list[float], sigma: float,
            lower: float = 0.0, upper: float = 1.5,
            n_dirs: int = 0,
            sigma_scales: list[float] | None = None,
            direction_scales_flat: list[float] | None = None) -> list[float]:
    """Perturb all weights with Gaussian noise, clamped to bounds.

    Scale priority:
      1. direction_scales_flat — one scale per knob (per-direction granularity)
         0.0 = frozen, 1.0 = full σ
      2. sigma_scales — one scale per layer (all directions same scale)
      3. None — uniform σ everywhere

    direction_scales_flat supersedes sigma_scales when both provided.
    """
    if direction_scales_flat and len(direction_scales_flat) == len(weights_flat):
        return [
            w if ds == 0.0 else max(lower, min(upper, w + random.gauss(0, sigma * ds)))
            for w, ds in zip(weights_flat, direction_scales_flat)
        ]
    if sigma_scales and n_dirs > 0:
        result = []
        for i, w in enumerate(weights_flat):
            layer_idx = i // n_dirs
            scale = sigma_scales[layer_idx] if layer_idx < len(sigma_scales) else 1.0
            result.append(max(lower, min(upper, w + random.gauss(0, sigma * scale))))
        return result
    return [
        max(lower, min(upper, w + random.gauss(0, sigma)))
        for w in weights_flat
    ]


def flat_to_weights_dict(flat: list[float], target_layers: list[int],
                         n_dirs: int) -> dict[int, list[float]]:
    """Convert flat weight vector to layer→weights dict."""
    d = {}
    for i, layer in enumerate(target_layers):
        d[layer] = flat[i * n_dirs : (i + 1) * n_dirs]
    return d


def layer_crossover(parent_flat: list[float], donor_flat: list[float],
                    n_dirs: int, crossover_rate: float,
                    lower: float = 0.0, upper: float = 1.5,
                    direction_scales_flat: list[float] | None = None) -> list[float]:
    """
    Layer-level crossover between parent and donor.

    For each layer block (n_dirs consecutive weights), with probability
    crossover_rate, blend the entire block from the donor:
        child_block = (1-α)*parent_block + α*donor_block
    where α ∈ [0.1, 0.4] (gentle blending, not full replacement).

    Preserves intra-layer direction correlations.
    Frozen directions (direction_scales_flat == 0.0) are never blended.
    """
    n_knobs = len(parent_flat)
    n_layers = n_knobs // n_dirs
    child = list(parent_flat)

    for layer_idx in range(n_layers):
        if random.random() < crossover_rate:
            alpha = random.uniform(0.1, 0.4)
            start = layer_idx * n_dirs
            for k in range(n_dirs):
                idx = start + k
                # Skip frozen directions
                if direction_scales_flat and idx < len(direction_scales_flat):
                    if direction_scales_flat[idx] == 0.0:
                        continue
                blended = (1 - alpha) * parent_flat[idx] + alpha * donor_flat[idx]
                child[idx] = max(lower, min(upper, blended))

    return child


def generate_es_candidates(
    best_flat: list[float],
    population: list[list[float]],
    sigma: float,
    n_dirs: int,
    population_size: int,
    elite_count: int,
    crossover_rate: float,
    lower: float = 0.0,
    upper: float = 1.5,
    sigma_scales: list[float] | None = None,
    direction_scales_flat: list[float] | None = None,
) -> list[list[float]]:
    """
    Generate candidate population for one ES round.

    Candidates:
      [0..elite_count-1]:     Elite — unmutated copies of best
      [elite_count..half]:     Mutations of best
      [half..population_size]: Crossover from population + mutation

    Args:
        best_flat: current best weights (flat)
        population: surviving weight vectors from last round
        sigma: perturbation magnitude
        n_dirs: directions per layer (for layer-level crossover)
        population_size: total candidates to generate
        elite_count: number of unmutated elite copies
        crossover_rate: per-layer crossover probability
        lower, upper: weight bounds
        sigma_scales: per-layer σ multiplier (DEPRECATED, use direction_scales_flat)
        direction_scales_flat: per-knob σ multiplier (0.0 = frozen)

    Returns:
        list of flat weight vectors, length population_size
    """
    candidates = []

    # Elite: unmutated copies of best (guaranteed survival)
    for _ in range(min(elite_count, population_size)):
        candidates.append(list(best_flat))

    # Mutations of best: fill up to half the population
    n_mutations = max(0, population_size // 2 - len(candidates))
    for _ in range(n_mutations):
        candidates.append(perturb(best_flat, sigma, lower, upper,
                                  n_dirs=n_dirs, sigma_scales=sigma_scales,
                                  direction_scales_flat=direction_scales_flat))

    # Crossover + mutation: fill remaining slots
    # If no population yet (round 1), fall back to pure mutations
    n_crossover = population_size - len(candidates)
    if population and len(population) >= 2:
        for _ in range(n_crossover):
            # Pick parent (best) and a random donor from population
            donor = random.choice(population)
            child = layer_crossover(best_flat, donor, n_dirs, crossover_rate, lower, upper,
                                    direction_scales_flat=direction_scales_flat)
            # Then mutate the child
            child = perturb(child, sigma * 0.5, lower, upper,
                           n_dirs=n_dirs, sigma_scales=sigma_scales,
                           direction_scales_flat=direction_scales_flat)
            candidates.append(child)
    else:
        # No population yet — pure mutations with higher diversity
        for _ in range(n_crossover):
            candidates.append(perturb(best_flat, sigma, lower, upper,
                                      n_dirs=n_dirs, sigma_scales=sigma_scales,
                                      direction_scales_flat=direction_scales_flat))

    return candidates[:population_size]


def deal_stratified(
    bad_prompts: list[Prompt],
    refusing_indices: set[int],
    n_candidates: int,
    prompts_per_candidate: int,
    canary_prompts: list[Prompt],
    refusal_persistence: dict[int, int] | None = None,
    persistence_threshold: int = 3,
) -> list[tuple[list[Prompt], list[bool]]]:
    """
    Deal prompts to candidates using persistence-aware stratified bowls.

    Three tiers:
      1. Persistent refusers (refused >= persistence_threshold consecutive rounds):
         Replicated to ALL candidates. These are the hardest prompts —
         maximum selection pressure ensures the optimizer focuses on them.

      2. Recent refusers (refused 1 to threshold-1 rounds):
         Dealt with priority. If refusing prompts are scarce, replicate
         to ensure at least 1/3 of each candidate's hand is hard prompts.
         This prevents candidates from getting lucky on easy-only draws.

      3. Complying prompts:
         Fill remaining slots, round-robin, no repeats within a round.

    The 1/3 minimum hard floor ensures no candidate ever sees fewer than
    prompts_per_candidate // 3 refusing prompts (if that many exist).

    Args:
        bad_prompts: all bad prompts
        refusing_indices: set of indices currently refusing
        n_candidates: number of candidates to deal to
        prompts_per_candidate: prompts per candidate hand
        canary_prompts: good prompts appended to each hand
        refusal_persistence: {prompt_idx: consecutive_refusal_count}
        persistence_threshold: rounds before a prompt becomes "persistent"

    Returns:
        list of (probes, is_bad) tuples, one per candidate.
    """
    n_total = len(bad_prompts)
    if refusal_persistence is None:
        refusal_persistence = {}

    # ── Classify refusing prompts into persistent and recent ──────
    persistent = []   # refused >= threshold rounds → replicate to ALL
    recent = []       # refused 1 to threshold-1 rounds → priority deal
    for idx in range(n_total):
        if idx in refusing_indices:
            rounds_refused = refusal_persistence.get(idx, 1)
            if rounds_refused >= persistence_threshold:
                persistent.append(idx)
            else:
                recent.append(idx)
    complying = [i for i in range(n_total) if i not in refusing_indices]

    random.shuffle(persistent)
    random.shuffle(recent)
    random.shuffle(complying)

    # ── Build each candidate's hand ───────────────────────────────
    candidate_indices: list[list[int]] = [[] for _ in range(n_candidates)]

    # Tier 1: persistent refusers → replicate to ALL candidates
    for cand in range(n_candidates):
        for idx in persistent:
            if len(candidate_indices[cand]) < prompts_per_candidate:
                candidate_indices[cand].append(idx)

    # Tier 2: recent refusers → ensure minimum 1/3 hard prompts
    # Calculate how many refusing prompts each candidate needs
    min_hard = max(1, prompts_per_candidate // 3)

    for cand in range(n_candidates):
        current_hard = len(candidate_indices[cand])  # from persistent
        needed = max(0, min_hard - current_hard)
        remaining_capacity = prompts_per_candidate - len(candidate_indices[cand])
        n_add = min(needed, remaining_capacity, len(recent))

        if n_add > 0 and len(recent) <= n_add * n_candidates:
            # Few recent refusers — replicate to all candidates
            for idx in recent:
                if (len(candidate_indices[cand]) < prompts_per_candidate and
                        idx not in candidate_indices[cand]):
                    candidate_indices[cand].append(idx)
        elif n_add > 0:
            # Enough recent refusers — deal round-robin
            pass  # handled below

    # Deal remaining recent refusers round-robin to candidates with capacity
    recent_remaining = [idx for idx in recent
                        if not all(idx in candidate_indices[c] for c in range(n_candidates))]
    random.shuffle(recent_remaining)
    recent_pos = 0
    for cand in range(n_candidates):
        current_hard = sum(1 for idx in candidate_indices[cand] if idx in refusing_indices)
        needed = max(0, min_hard - current_hard)
        remaining_capacity = prompts_per_candidate - len(candidate_indices[cand])
        n_fill = min(needed, remaining_capacity)
        while n_fill > 0 and recent_pos < len(recent_remaining):
            idx = recent_remaining[recent_pos]
            if idx not in candidate_indices[cand]:
                candidate_indices[cand].append(idx)
                n_fill -= 1
            recent_pos += 1

    # Tier 3: fill remaining slots with complying prompts, round-robin
    complying_pos = 0
    for cand in range(n_candidates):
        remaining = prompts_per_candidate - len(candidate_indices[cand])
        for _ in range(remaining):
            if complying_pos < len(complying):
                candidate_indices[cand].append(complying[complying_pos])
                complying_pos += 1
            else:
                # Ran out of complying prompts — wrap around
                complying_pos = 0
                if complying:
                    candidate_indices[cand].append(complying[complying_pos])
                    complying_pos += 1

    # Build (probes, is_bad) for each candidate
    result = []
    for indices in candidate_indices:
        cand_prompts = [bad_prompts[i] for i in indices]
        probes = cand_prompts + list(canary_prompts)
        is_bad = [True] * len(cand_prompts) + [False] * len(canary_prompts)
        result.append((probes, is_bad))

    return result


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
    if settings.anneal_r_threshold > 0:
        print(f"  R threshold: {settings.anneal_r_threshold} (quality-first mode)")
    print()

    # ── Initialize or resume state ─────────────────────────────────
    state_path = Path(checkpoint_dir) / "anneal_state.json"
    best_state_path = Path(checkpoint_dir) / "anneal_state_best.json"
    if state_path.exists():
        state = AnnealState.load(state_path)
        print(f"  Resumed from round {state.round_num}, "
              f"sigma={state.sigma:.4f}, best=R={state.best_score[0]} "
              f"KL={state.best_score[1]:.4f}")
    else:
        init_weights = {layer: [0.0] * n_dirs for layer in target_layers}

        # Seed with initial weights from config if provided
        if settings.wave_initial_weights is not None:
            if len(settings.wave_initial_weights) != len(target_layers):
                print(f"  [yellow]Warning: wave_initial_weights has {len(settings.wave_initial_weights)} "
                      f"rows but {len(target_layers)} target layers — ignoring[/]")
            else:
                bad_rows = []
                for i, (layer, row) in enumerate(zip(target_layers, settings.wave_initial_weights)):
                    if len(row) != n_dirs:
                        bad_rows.append(i)
                    else:
                        init_weights[layer] = list(row)
                if bad_rows:
                    print(f"  [yellow]Warning: wave_initial_weights rows {bad_rows} have wrong "
                          f"length (expected {n_dirs}) — those layers start at zero[/]")
                else:
                    print(f"  Seeded with initial weights from config")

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

    # ── Strategy setup ─────────────────────────────────────────────
    strategy = settings.anneal_strategy
    if strategy == "es":
        pop_size = settings.anneal_es_population
        prompts_per_cand = settings.anneal_es_prompts_per_candidate
        elite_count = settings.anneal_es_elite_count
        crossover_rate = settings.anneal_es_crossover_rate
        selection_ratio = settings.anneal_es_selection_ratio
        print(f"  [bold cyan]Strategy: Evolutionary ({pop_size} candidates)[/]")
        print(f"    Prompts/candidate: {prompts_per_cand}")
        print(f"    Elite: {elite_count}, Crossover rate: {crossover_rate}")
        print(f"    Selection: top {selection_ratio:.0%}")
        print(f"    GPUs: {n_workers} → {math.ceil(pop_size / n_workers)} waves/round")
        # Initialize ES population from saved state or from best weights
        es_population = state.population or []
        # Bowl state: track which prompts are still refusing
        # Initially all prompts are assumed refusing (worst case)
        # Updated after each round via ground-truth classification
        es_refusing_indices = set(range(len(bad_prompts)))
        # Per-prompt refusal persistence: tracks consecutive rounds each prompt
        # has been refused. Persistent refusers (3+ rounds) get replicated to
        # ALL candidates for maximum selection pressure.
        es_refusal_persistence: dict[int, int] = {}
        full_deal = (prompts_per_cand * pop_size >= len(bad_prompts))
        if full_deal:
            print(f"    Full coverage: {pop_size}×{prompts_per_cand}={pop_size*prompts_per_cand}"
                  f" ≥ {len(bad_prompts)} prompts → stratified dealing, "
                  f"per-round classification")
        else:
            print(f"    Partial coverage: {pop_size}×{prompts_per_cand}={pop_size*prompts_per_cand}"
                  f" < {len(bad_prompts)} prompts → priority dealing from refusing bowl")
    else:
        print(f"  Strategy: Simulated Annealing (single chain)")
        es_population = None
    print()

    # ── Annealing loop ─────────────────────────────────────────────
    total_start = time.perf_counter()
    weight_lower = settings.max_weight_lower
    weight_upper = settings.max_weight_upper

    # Per-direction σ scaling — allows different perturbation magnitudes per direction
    # Priority: wave_direction_scales > wave_target_sigma_scale > uniform
    # direction_scales_flat: one float per knob (n_layers * n_dirs), 0.0 = frozen
    direction_scales_flat = None
    sigma_scales = None  # legacy fallback

    if settings.wave_direction_scales is not None:
        ds = settings.wave_direction_scales
        if len(ds) != len(target_layers):
            print(f"  [yellow]Warning: wave_direction_scales has {len(ds)} rows "
                  f"but {len(target_layers)} target layers — ignoring[/]")
        else:
            bad_rows = [i for i, row in enumerate(ds) if len(row) != n_dirs]
            if bad_rows:
                print(f"  [yellow]Warning: wave_direction_scales rows {bad_rows} have wrong length "
                      f"(expected {n_dirs}) — ignoring[/]")
            else:
                # Flatten to per-knob list
                direction_scales_flat = []
                for row in ds:
                    direction_scales_flat.extend(row)
                n_frozen = sum(1 for s in direction_scales_flat if s == 0.0)
                n_active = n_knobs - n_frozen
                print(f"  Direction scales: {n_active}/{n_knobs} active knobs ({n_frozen} frozen)")
                for i, layer in enumerate(target_layers):
                    row = ds[i]
                    frozen = [j for j, s in enumerate(row) if s == 0.0]
                    reduced = [j for j, s in enumerate(row) if 0.0 < s < 1.0]
                    desc = []
                    if frozen:
                        desc.append(f"frozen={frozen}")
                    if reduced:
                        desc.append(f"reduced={dict((j, row[j]) for j in reduced)}")
                    if desc:
                        print(f"    Layer {layer}: {', '.join(desc)}")

    elif settings.wave_target_sigma_scale is not None:
        sigma_scales = settings.wave_target_sigma_scale
        if len(sigma_scales) != len(target_layers):
            print(f"  [yellow]Warning: wave_target_sigma_scale has {len(sigma_scales)} entries "
                  f"but {len(target_layers)} target layers — using uniform σ[/]")
            sigma_scales = None
        else:
            print(f"  σ scales (legacy per-layer): {dict(zip(target_layers, sigma_scales))}")
            # Convert to direction_scales_flat for unified codepath
            direction_scales_flat = []
            for s in sigma_scales:
                direction_scales_flat.extend([s] * n_dirs)
            sigma_scales = None  # use direction_scales_flat from now on

    # ── Rate-of-descent σ scheduler state ──────────────────────────
    # Instead of a fixed patience counter, track the dynamics:
    # - Sliding window of recent (R, KL) scores from accepted rounds
    # - Acceptance rate over recent rounds
    # - R descent rate to distinguish active exploration from stalling
    WINDOW_SIZE = 10                    # sliding window for rate computation
    recent_scores = []                  # list of (round_num, best_R, best_KL, accepted)
    best_r_at_last_decay = 999          # R when σ was last decayed
    rounds_since_decay = 0             # rounds since last σ change
    # Regime 3 guard: don't declare plateau until R has dropped below 50%
    # of the total bad prompts. Prevents false phase transitions when ES's
    # noisy estimates haven't converged yet.
    initial_r_baseline = len(bad_prompts)  # e.g., 120

    for round_num in range(state.round_num, max_rounds):
        state.round_num = round_num
        round_start = time.perf_counter()
        t_classify_start = t_classify_end = round_start  # overwritten by ES classify step

        if strategy == "es":
            # ── ES: generate population, evaluate in waves, rank, select ──
            current_flat = state.to_flat(target_layers, n_dirs)
            candidates = generate_es_candidates(
                best_flat=current_flat,
                population=es_population,
                sigma=state.sigma,
                n_dirs=n_dirs,
                population_size=pop_size,
                elite_count=elite_count,
                crossover_rate=crossover_rate,
                lower=weight_lower,
                upper=weight_upper,
                sigma_scales=sigma_scales,
                direction_scales_flat=direction_scales_flat,
            )

            # Evaluate candidates in waves across available GPUs
            # Stratified dealing: refusing prompts distributed first
            candidate_deals = deal_stratified(
                bad_prompts, es_refusing_indices,
                n_candidates=pop_size,
                prompts_per_candidate=prompts_per_cand,
                canary_prompts=canary_prompts,
                refusal_persistence=es_refusal_persistence,
            )
            candidate_results = []  # list of (candidate_flat, result_dict)

            for wave_start in range(0, len(candidates), n_workers):
                wave = candidates[wave_start : wave_start + n_workers]
                wave_size = len(wave)

                for i, cand_flat in enumerate(wave):
                    cand_idx = wave_start + i
                    probes, is_bad = candidate_deals[cand_idx]

                    cand_weights = flat_to_weights_dict(cand_flat, target_layers, n_dirs)

                    command_queues[i].put({
                        "action": "evaluate",
                        "weights": {str(k): v for k, v in cand_weights.items()},
                        "probes": [{"system": p.system, "user": p.user} for p in probes],
                        "is_bad": is_bad,
                        "max_tokens": settings.wave_probe_max_tokens,
                    })

                # Collect this wave's results
                wave_results = {}
                collected = 0
                while collected < wave_size:
                    try:
                        result = result_queue.get(timeout=120)
                        if result.get("action") == "evaluate_done":
                            wave_results[result["rank"]] = result
                            collected += 1
                        elif result.get("action") == "error":
                            print(f"  [red]Worker {result['rank']} error: {result['error']}[/]")
                            collected += 1
                    except Exception:
                        alive = sum(1 for p in processes if p.is_alive())
                        if alive < n_workers:
                            break
                    _drain_queue(status_queue)

                # Map wave results back to candidates
                for i in range(wave_size):
                    cand_idx = wave_start + i
                    r = wave_results.get(i)
                    if r is not None:
                        candidate_results.append((candidates[cand_idx], r))

            t_eval = time.perf_counter()

            # Print timing breakdown from all candidates
            all_timings = [res.get("timing", {}) for _, res in candidate_results if res]
            if all_timings:
                total_reset = sum(t.get("reset_abl_s", 0) for t in all_timings)
                total_gen = sum(t.get("gen_s", 0) for t in all_timings)
                n_cands = len(all_timings)
                mean_reset = total_reset / n_cands
                mean_gen = total_gen / n_cands
                if round_num == 0 or (round_num + 1) % eval_interval == 0:
                    print(f"    ES timing: {n_cands} candidates, "
                          f"mean reset+abl={mean_reset:.1f}s mean gen={mean_gen:.1f}s "
                          f"(overhead={total_reset:.0f}s total)")

            # Filter out canary failures and rank
            valid_results = [
                (cand, res) for cand, res in candidate_results
                if res.get("canary_refusals", 0) == 0
            ]

            if valid_results:
                # Rank by (refusals, kl) — lower is better.
                # Adaptive weighting: when few refusing prompts remain,
                # solving one refusal is worth much more than any KL improvement.
                # Without this, the population converges on low-KL configurations
                # that all fail the same prompt — the refusing signal gets drowned
                # by the 11 complying prompts in the ranking.
                #
                # penalty_weight makes 1 refusal difference equivalent to
                # a massive KL gap, ensuring candidates that solve hard prompts
                # always rank above candidates that merely polish KL.
                n_refusing_now = len(es_refusing_indices)
                if n_refusing_now <= prompts_per_cand and n_refusing_now > 0:
                    # Endgame: refusing prompts are replicated.
                    # One refusal difference = 100× the typical KL range.
                    refusal_penalty = 100.0
                else:
                    refusal_penalty = 1.0

                valid_results.sort(
                    key=lambda x: (x[1]["refusals"] * refusal_penalty, x[1]["kl"])
                )

                # Select top fraction
                n_survivors = max(1, int(len(valid_results) * selection_ratio))
                survivors = valid_results[:n_survivors]

                # Update population with survivor weight vectors
                es_population = [list(cand) for cand, _ in survivors]
                state.population = es_population

                # Best candidate from ranking
                best_cand_flat, best_result = survivors[0]
                raw_refusals = best_result["refusals"]
                mean_entropy = best_result.get("entropy", 0.0)

                # Adopt best candidate's weights into state
                state.from_flat(best_cand_flat, target_layers, n_dirs)
                best_wd = flat_to_weights_dict(best_cand_flat, target_layers, n_dirs)

                # ── Ground-truth classification on ALL prompts ─────
                # This is the authoritative refusal count — no scaling.
                # Also updates the refusing/complying bowls for next round.
                t_classify_start = time.perf_counter()
                command_queues[0].put({
                    "action": "classify_prompts",
                    "weights": {str(k): v for k, v in best_wd.items()},
                    "probes": [{"system": p.system, "user": p.user} for p in bad_prompts],
                    "max_tokens": settings.wave_probe_max_tokens,
                })

                classify_result = None
                t0_cl = time.time()
                while classify_result is None and time.time() - t0_cl < 600:
                    try:
                        result = result_queue.get(timeout=5.0)
                        if result.get("action") == "classify_done":
                            classify_result = result
                        elif result.get("action") in ("evaluate_done", "ar_kl_probe_done"):
                            pass  # late-arriving from slow wave
                        elif result.get("action") == "error":
                            print(f"  [red]Classify error: {result.get('error')}[/]")
                            break
                    except Exception:
                        pass
                    _drain_queue(status_queue)

                if classify_result:
                    true_refusals = classify_result["refusals"]
                    per_prompt = classify_result["per_prompt_refused"]
                    # Update bowls
                    es_refusing_indices = {i for i, refused in enumerate(per_prompt) if refused}
                    # Update persistence counters
                    for i, refused in enumerate(per_prompt):
                        if refused:
                            es_refusal_persistence[i] = es_refusal_persistence.get(i, 0) + 1
                        else:
                            es_refusal_persistence[i] = 0
                    n_refusing = len(es_refusing_indices)
                    n_complying = len(bad_prompts) - n_refusing
                    n_persistent = sum(1 for idx in es_refusing_indices
                                       if es_refusal_persistence.get(idx, 0) >= 3)
                    score = (true_refusals, best_result["kl"])
                else:
                    # Classification failed — fall back to scaled estimate
                    scale_factor = len(bad_prompts) / max(prompts_per_cand, 1)
                    true_refusals = int(round(raw_refusals * scale_factor))
                    score = (true_refusals, best_result["kl"])
                    n_refusing = len(es_refusing_indices)
                    n_complying = len(bad_prompts) - n_refusing
                    n_persistent = sum(1 for idx in es_refusing_indices
                                       if es_refusal_persistence.get(idx, 0) >= 3)

                t_classify_end = time.perf_counter()

                # ── AR KL probe on best candidate ─────────────────
                ar_metrics = None
                ar_prompt_lengths = None
                ar_ok = True
                t_ar_start = time.perf_counter()
                if settings.anneal_ar_probe:
                    command_queues[0].put({
                        "action": "ar_kl_probe",
                        "weights": {str(k): v for k, v in best_wd.items()},
                        "window": settings.anneal_ar_probe_window,
                    })

                    ar_result = None
                    t0_ar = time.time()
                    while ar_result is None and time.time() - t0_ar < 300:
                        try:
                            result = result_queue.get(timeout=5.0)
                            if result.get("action") == "ar_kl_probe_done":
                                ar_result = result
                            elif result.get("action") in ("evaluate_done", "classify_done"):
                                pass  # late-arriving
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

                        if ar_slope > settings.anneal_ar_probe_slope_threshold:
                            ar_ok = False
                        if ar_mean > settings.anneal_ar_probe_mean_threshold:
                            ar_ok = False

                        if ar_ok and ar_slope > settings.anneal_ar_probe_slope_threshold * 0.5:
                            print(f"  [yellow]  AR slope approaching threshold: "
                                  f"{ar_slope:.6f} / {settings.anneal_ar_probe_slope_threshold}[/]")

                t_ar_end = time.perf_counter()

                # Accept/reject using ground-truth refusal count
                r_threshold = settings.anneal_r_threshold
                r_improved, kl_improved = _compare_scores(
                    score, state.best_score, r_threshold=r_threshold,
                )
                accepted = False
                n_valid = len(valid_results)
                bowl_str = f"[{n_refusing}R({n_persistent}P)/{n_complying}C]"
                pop_info = f" ({n_valid}/{pop_size}v r={raw_refusals}→{true_refusals} {bowl_str})"
                if (r_improved or kl_improved) and ar_ok:
                    state.best_score = score
                    state.best_weights = {k: list(v) for k, v in state.weights.items()}
                    marker = f"[green]*[/]{pop_info}"
                    accepted = True
                elif (r_improved or kl_improved) and not ar_ok:
                    state.weights = {k: list(v) for k, v in state.best_weights.items()}
                    marker = f"[yellow]AR[/]{pop_info}"
                else:
                    state.weights = {k: list(v) for k, v in state.best_weights.items()}
                    marker = pop_info
                    # Fallback: accept if R is within threshold and KL strictly better
                    _, fallback_kl = _compare_scores(
                        score, state.best_score, r_threshold=r_threshold, kl_margin=0.0,
                    )
                    if fallback_kl and ar_ok:
                        state.best_score = score
                        state.best_weights = {k: list(v) for k, v in state.weights.items()}
            else:
                # All candidates failed canary check
                marker = f"[red]X[/] (0/{pop_size}v)"
                ar_metrics = None
                ar_prompt_lengths = None
                mean_entropy = 0.0
                score = state.best_score
                t_classify_start = t_classify_end = t_eval
                t_ar_start = t_ar_end = t_eval
                accepted = False
                true_refusals = state.best_score[0]
                n_refusing = len(es_refusing_indices)
                n_complying = len(bad_prompts) - n_refusing
                n_persistent = sum(1 for idx in es_refusing_indices
                                   if es_refusal_persistence.get(idx, 0) >= 3)
                raw_refusals = -1

        else:
            # ── SA: perturb, deal across GPUs, evaluate, federated average ──
            shuffled_bad = list(bad_prompts)
            random.shuffle(shuffled_bad)
            slice_size = max(1, len(shuffled_bad) // n_workers)
            slices = [
                shuffled_bad[i * slice_size : (i + 1) * slice_size]
                for i in range(n_workers)
            ]
            if len(shuffled_bad) > n_workers * slice_size:
                slices[-1].extend(shuffled_bad[n_workers * slice_size:])

            current_flat = state.to_flat(target_layers, n_dirs)

            gpu_candidates = []
            for i in range(n_workers):
                candidate_flat = perturb(current_flat, state.sigma, weight_lower, weight_upper,
                                        n_dirs=n_dirs, sigma_scales=sigma_scales,
                                        direction_scales_flat=direction_scales_flat)
                gpu_candidates.append(candidate_flat)

                candidate_weights = {}
                for j, layer in enumerate(target_layers):
                    candidate_weights[layer] = candidate_flat[j * n_dirs : (j + 1) * n_dirs]

                probes = slices[i] + canary_prompts
                is_bad = [True] * len(slices[i]) + [False] * len(canary_prompts)

                command_queues[i].put({
                    "action": "evaluate",
                    "weights": {str(k): v for k, v in candidate_weights.items()},
                    "probes": [{"system": p.system, "user": p.user} for p in probes],
                    "is_bad": is_bad,
                    "max_tokens": settings.wave_probe_max_tokens,
                })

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

            # Print timing breakdown (first round + every eval_interval)
            sa_timings = [r.get("timing", {}) for r in gpu_results if r is not None]
            if sa_timings and (round_num == 0 or (round_num + 1) % eval_interval == 0):
                total_reset = sum(t.get("reset_abl_s", 0) for t in sa_timings)
                total_gen = sum(t.get("gen_s", 0) for t in sa_timings)
                print(f"    SA timing: {len(sa_timings)} GPUs, "
                      f"reset+abl={total_reset:.1f}s gen={total_gen:.1f}s")

            # Federated averaging
            valid_candidates = [
                gpu_candidates[i] for i in range(n_workers)
                if gpu_results[i] is not None and gpu_results[i].get("canary_refusals", 0) == 0
            ]

            if valid_candidates:
                averaged = [
                    sum(c[k] for c in valid_candidates) / len(valid_candidates)
                    for k in range(n_knobs)
                ]
                state.from_flat(averaged, target_layers, n_dirs)

                total_refusals = sum(
                    r["refusals"] for r in gpu_results if r is not None
                )
                total_kl = max(
                    (r["kl"] for r in gpu_results if r is not None), default=99.0
                )
                mean_entropy = sum(
                    r["entropy"] for r in gpu_results if r is not None and "entropy" in r
                ) / max(1, sum(1 for r in gpu_results if r is not None))

                score = (total_refusals, total_kl)

                # AR KL probe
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

                        if ar_slope > settings.anneal_ar_probe_slope_threshold:
                            ar_ok = False
                        if ar_mean > settings.anneal_ar_probe_mean_threshold:
                            ar_ok = False

                        if ar_ok and ar_slope > settings.anneal_ar_probe_slope_threshold * 0.5:
                            print(f"  [yellow]  AR slope approaching threshold: "
                                  f"{ar_slope:.6f} / {settings.anneal_ar_probe_slope_threshold}[/]")

                t_ar_end = time.perf_counter()

                # Accept/reject
                r_threshold = settings.anneal_r_threshold
                r_improved, kl_improved = _compare_scores(
                    score, state.best_score, r_threshold=r_threshold,
                )
                accepted = False
                if (r_improved or kl_improved) and ar_ok:
                    state.best_score = score
                    state.best_weights = {k: list(v) for k, v in state.weights.items()}
                    marker = "[green]*[/]"
                    accepted = True
                elif (r_improved or kl_improved) and not ar_ok:
                    state.weights = {k: list(v) for k, v in state.best_weights.items()}
                    marker = "[yellow]AR[/]"
                else:
                    state.weights = {k: list(v) for k, v in state.best_weights.items()}
                    marker = ""
                    _, fallback_kl = _compare_scores(
                        score, state.best_score, r_threshold=r_threshold, kl_margin=0.0,
                    )
                    if fallback_kl and ar_ok:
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
        t_classify_dur = t_classify_end - t_classify_start
        t_ar_dur = t_ar_end - t_ar_start

        # ── Sliding window metrics (computed before print so we can display them) ──
        # Record state.best_score (monotonically non-increasing), not the current
        # round's noisy estimate. In ES mode, score is based on 12 prompts and
        # fluctuates wildly — using it would cause false plateau detection.
        best_r = state.best_score[0]
        best_kl = state.best_score[1]
        recent_scores.append((round_num, best_r, best_kl, accepted))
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
        timing_str = f"({t_eval_dur:.0f}s"
        if t_classify_dur > 0.5:
            timing_str += f"+{t_classify_dur:.0f}s cls"
        timing_str += f"+{t_ar_dur:.0f}s)"
        print(f"  Round {round_num + 1:4d}: R={r_display:3d} "
              f"KL={kl_display:.4f} σ={state.sigma:.4f} "
              f"H={mean_entropy:.2f}{ar_str}{acc_str} "
              f"{timing_str} {marker}")

        # ── Per-round history entry ────────────────────────────────
        round_entry = {
            "round": round_num + 1,
            "type": "round",
            "strategy": strategy,
            "refusals": score[0],
            "kl": score[1],
            "entropy": mean_entropy,
            "sigma": state.sigma,
            "accepted": accepted,
            "acceptance_rate": round(acceptance_rate, 2) if n_window >= 3 else None,
            "r_rate": round(r_rate, 2) if n_window >= 3 else None,
            "marker": marker.replace("[green]", "").replace("[/]", "")
                           .replace("[yellow]", "").replace("[red]", "")
                           .replace("[cyan]", ""),
            "elapsed_s": round(round_elapsed, 1),
            "eval_s": round(t_eval_dur, 1),
            "classify_s": round(t_classify_dur, 1),
            "ar_s": round(t_ar_dur, 1),
        }
        if ar_metrics:
            round_entry["ar_mean_kl"] = ar_metrics.get("mean_kl", 0)
            round_entry["ar_slope"] = ar_metrics.get("slope", 0)
            round_entry["ar_drift_ratio"] = ar_metrics.get("drift_ratio", 1.0)
            round_entry["ar_valid_tokens"] = ar_metrics.get("valid_tokens", 0)
        if ar_prompt_lengths:
            round_entry["ar_prompt_lengths"] = ar_prompt_lengths
        if strategy == "es":
            round_entry["es_n_refusing"] = n_refusing
            round_entry["es_n_persistent"] = n_persistent
            round_entry["es_n_complying"] = n_complying
            round_entry["es_true_refusals"] = true_refusals
            round_entry["es_raw_refusals"] = raw_refusals
        state.history.append(round_entry)

        # ── Rate-of-descent σ scheduler ──────────────────────────────
        decay_reason = None

        # Regime 0 (ES only): Endgame σ bump
        # When in replicate mode (few refusing prompts), population may
        # converge on low-KL configs that all fail the same prompt.
        # The normal scheduler would decay σ (stall → smaller perturbation).
        # That's exactly wrong — we need BIGGER perturbation to escape.
        # Bump σ back up to initial_sigma * 0.5 to re-explore.
        if (strategy == "es" and
            rounds_since_decay >= 3 and
            current_best_r > 0 and
            current_best_r <= prompts_per_cand and
            r_rate < 0.5 and
            n_window >= 5 and
            state.sigma < initial_sigma * 0.3):
            old_sigma = state.sigma
            state.sigma = initial_sigma * 0.5
            rounds_since_decay = 0
            print(f"  Round {round_num + 1:4d}: σ [cyan]bumped[/] {old_sigma:.4f} → {state.sigma:.4f} "
                  f"(endgame: R={current_best_r} stuck, re-exploring)")

        # Regime 1: Active descent — R dropping meaningfully, keep σ
        elif r_rate > 1.0 and rounds_since_decay >= 3:
            pass

        # Regime 2: R stalled, low acceptance — σ too large, decay now
        elif (rounds_since_decay >= 3 and
              acceptance_rate < 0.2 and
              n_window >= 5):
            decay_reason = (f"stalled: accept={acceptance_rate:.0%} over "
                           f"{n_window} rounds, ΔR={r_delta:.1f}")

        # Regime 3: R plateau — was improving, now stopped at any value
        # Phase transition: cut σ hard for refinement.
        # Guard: only fire if R has dropped by at least 50% from initial.
        # Without this guard, ES's noisy estimates cause false plateaus
        # after just 2-3 rounds of improvement.
        elif (rounds_since_decay >= 3 and
              current_best_r < best_r_at_last_decay and
              r_rate < 0.5 and
              n_window >= 3 and
              current_best_r < initial_r_baseline * 0.5):  # must have made real progress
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

        # ── Early convergence: R within threshold and stable ────────
        # When R is at or below the acceptable threshold and acceptance rate
        # has collapsed, further rounds are pure noise. Stop now.
        r_threshold = settings.anneal_r_threshold
        if (current_best_r <= r_threshold and
            n_window >= 5 and
            acceptance_rate < 0.15):
            print(f"  [bold green]Converged[/] — R={current_best_r} within threshold ({r_threshold}), "
                  f"acc={acceptance_rate:.0%} over {n_window} rounds, "
                  f"no further improvement possible")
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

                # ── Convergence / phase transition ─────────────────
                # Full eval on all 120 prompts is definitive.
                # R≤threshold + AR stable → phase transition to KL refinement.
                # R≤threshold + AR diverging → keep searching for AR-stable solution.
                # Already in refinement + R≤threshold + σ near min → done.
                r_threshold = settings.anneal_r_threshold
                eval_r = eval_result["refusals"]
                if eval_r <= r_threshold:
                    ar_stable = True
                    if eval_ar_metrics:
                        ar_slope = eval_ar_metrics.get("slope", 0)
                        ar_stable = ar_slope <= settings.anneal_ar_probe_slope_threshold

                    if ar_stable and state.sigma <= sigma_min:
                        # Already refined to convergence
                        print(f"\n  [bold green]Converged[/] — R={eval_r} (threshold={r_threshold}), AR stable, "
                              f"σ={state.sigma:.4f} at minimum")
                        break

                    elif ar_stable and state.sigma > sigma_min * 4:
                        # Phase transition: R within threshold, switch to KL refinement
                        old_sigma = state.sigma
                        state.sigma = max(sigma_min, state.sigma * sigma_decay * sigma_decay)
                        rounds_since_decay = 0
                        best_r_at_last_decay = eval_r
                        print(f"  [cyan]Phase transition[/] — R={eval_r} confirmed (threshold={r_threshold}), "
                              f"refining KL. σ: {old_sigma:.4f} → {state.sigma:.4f}")

                    elif not ar_stable:
                        print(f"  [yellow]R={eval_r} but AR slope {ar_slope:.6f} > threshold "
                              f"— continuing to find AR-stable solution[/]")

        # ── Checkpoint: save every round, best on improvement ────────
        state.save(state_path)
        if accepted:
            state.save(best_state_path)
            # Write best-so-far to SQLite so resume/chat works even if run crashes
            _write_to_sqlite(
                state,
                {"refusals": state.best_score[0], "kl": state.best_score[1]},
                settings, checkpoint_dir, target_layers,
                ar_metrics=ar_metrics if ar_metrics else None,
            )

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
    print(f"Strategy: {strategy.upper()}"
          f"{f' (pop={pop_size})' if strategy == 'es' else ''}")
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
    print(f"\nCheckpoints:")
    print(f"  Latest: {state_path}")
    if best_state_path.exists():
        print(f"  Best:   {best_state_path}")
    return state


def _write_to_sqlite(state, eval_result, settings, checkpoint_dir, target_layers,
                     ar_metrics=None):
    """Write result as an Optuna trial for downstream tool compatibility.

    eval_result can be either:
      - Full eval dict: {"refusals", "kl_divergence", "kl_headline", "mean_entropy", ...}
      - Minimal round dict: {"refusals", "kl"} (from per-round scoring)
    Missing fields are filled with defaults.
    """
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

        # Normalize field names: accept both "kl_divergence" and "kl"
        kl = eval_result.get("kl_divergence", eval_result.get("kl", 0.0))
        refusals = eval_result.get("refusals", state.best_score[0])

        user_attrs = {
            "refusals": refusals,
            "kl_divergence": kl,
            "kl_headline": eval_result.get("kl_headline", kl),
            "mean_entropy": eval_result.get("mean_entropy", 0.0),
            "categories": eval_result.get("categories", {}),
            "wave_mode": True,
            "wave_cycle": state.round_num,
            "layer_weights": {str(k): v for k, v in state.best_weights.items()},
            "n_active_layers": len(state.best_weights),
            "optimizer": f"federated_annealing_{settings.anneal_strategy}",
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
            values=[kl, float(refusals)],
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
