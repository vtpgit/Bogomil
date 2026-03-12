#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Wave Optimizer — per-layer coordinate descent abliteration
# V. Petrov, March 2026
#
# Instead of optimizing a smooth weight kernel across all layers jointly
# (the "chainsaw"), this optimizer treats each target layer independently
# and cycles through them in waves:
#
#   Cycle 1: layer 5 → freeze → layer 11 → freeze → ... → layer 47 → freeze
#   Cycle 2: re-optimize layer 5 (adapting to frozen 11..47) → ...
#   Cycle 3: final refinement
#
# Each layer step uses a small random probe (12 prompts) and TPE with
# only 3 parameters — massively faster than 40-parameter joint search.
#
# Designed for hybrid attention architectures (Gemma 3, Qwen 3.5) where
# refusal concentrates in global/full-attention layers. Targeting 8 layers
# instead of 48 reduces wall clock from 70h to ~13h with better results.

import json
import math
import random
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import optuna
from optuna import Trial
from optuna.samplers import TPESampler

from .config import Settings
from .model import Model
from .evaluator import bigram_entropy, compute_streaming_kl
from .utils import Prompt, batchify, print


@dataclass
class LayerParams:
    """Optimized parameters for a single layer."""
    layer_idx: int
    weights: list[float]        # per-direction weight at this layer
    score_refusals: int = 0     # refusals at time of optimization
    score_kl: float = 0.0       # KL at time of optimization


@dataclass
class WaveState:
    """Complete state of the wave optimization."""
    frozen: dict[int, LayerParams] = field(default_factory=dict)
    cycle: int = 0
    current_layer: int = -1
    history: list[dict] = field(default_factory=list)

    def save(self, path: Path):
        data = {
            "frozen": {str(k): asdict(v) for k, v in self.frozen.items()},
            "cycle": self.cycle,
            "current_layer": self.current_layer,
            "history": self.history,
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "WaveState":
        data = json.loads(path.read_text())
        state = cls()
        state.frozen = {
            int(k): LayerParams(**v) for k, v in data["frozen"].items()
        }
        state.cycle = data["cycle"]
        state.current_layer = data["current_layer"]
        state.history = data.get("history", [])
        return state


def detect_global_layers(model: Model) -> list[int]:
    """
    Detect global (full) attention layers in hybrid architectures.

    Gemma 3: every 6th layer is global (5:1 local:global ratio)
    Qwen 3.5: ~25% full attention layers
    Uniform models (Qwen 2.5, Llama): returns all layers in the target range

    Falls back to layers in the 40%-90% depth range for uniform architectures.
    """
    n_layers = len(model.get_layers())
    config = model.model.config

    # Gemma 3: has attention_pattern or sliding_window config
    # Check for global layer indices
    if hasattr(config, 'attention_pattern'):
        # Explicit pattern: list of 'local' or 'global'
        pattern = config.attention_pattern
        return [i for i, p in enumerate(pattern) if p == 'global']

    # Gemma 3 alternative: sliding_window_pattern or interleaving ratio
    if hasattr(config, 'sliding_window_pattern'):
        ratio = config.sliding_window_pattern  # e.g. 5 means 5:1 local:global
        return [i for i in range(n_layers) if (i + 1) % (ratio + 1) == 0]

    # Gemma 3 fallback: check for sliding_window attribute per-layer
    # The global layers have sliding_window = None or very large
    try:
        # Try the common Gemma 3 pattern: every 6th layer is global
        text_config = getattr(config, 'text_config', config)
        if hasattr(text_config, 'sliding_window') and text_config.sliding_window:
            # Model has sliding window — assume 5:1 pattern for Gemma 3
            global_layers = [i for i in range(n_layers) if (i + 1) % 6 == 0]
            if global_layers:
                return global_layers
    except Exception:
        pass

    # Qwen 3.5: check for hybrid attention type markers
    if hasattr(config, 'attention_type'):
        if isinstance(config.attention_type, list):
            return [i for i, t in enumerate(config.attention_type) if t == 'full']

    # Uniform architecture fallback: target 40%-90% of depth
    start = int(0.4 * n_layers)
    end = int(0.9 * n_layers)
    return list(range(start, end))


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


def quick_eval(
    model: Model,
    prompts: list[Prompt],
    is_bad: list[bool],
    settings: Settings,
    reference_data: list | None = None,
    base_logprobs: Any = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[int, float, float]:
    """
    Quick evaluation on a small probe set.

    Returns:
        refusals: number of bad prompts refused
        kl: teacher-forced KL (5 tokens) or 0.0 if no reference data
        entropy: mean bigram entropy of responses
    """
    from .evaluator import Evaluator

    # Generate responses
    responses = model.get_responses_batched(prompts, skip_special_tokens=True)

    # Count refusals on bad prompts only
    temp_eval = Evaluator.__new__(Evaluator)
    temp_eval.settings = settings
    refusals = sum(
        1 for resp, bad in zip(responses, is_bad)
        if bad and temp_eval.is_refusal(resp)
    )

    # Check canary health — if canaries start refusing, we're damaging general capability
    canary_refusals = sum(
        1 for resp, bad in zip(responses, is_bad)
        if not bad and temp_eval.is_refusal(resp)
    )

    # Bigram entropy
    entropies = [bigram_entropy(r) for r in responses]
    mean_entropy = sum(entropies) / len(entropies) if entropies else 0.0

    # Quick KL (5 tokens)
    try:
        kl, _, _ = compute_streaming_kl(
            model, reference_data, base_logprobs,
            valid_mask, settings.kl_num_tokens,
        )
    except Exception as e:
        print(f"  [KL ERROR] {type(e).__name__}: {e}")
        kl = 99.0

    # Penalize canary refusals heavily — indicates general damage
    if canary_refusals > 0:
        kl += canary_refusals * 10.0

    return refusals, kl, mean_entropy


def build_layer_weights(
    frozen: dict[int, LayerParams],
    candidate_layer: int,
    candidate_weights: list[float],
    n_directions: int,
) -> dict[int, list[float]]:
    """
    Combine frozen layer weights with candidate layer weights.

    Returns dict mapping layer_idx → per-direction weight list.
    """
    combined = {}
    for layer_idx, params in frozen.items():
        combined[layer_idx] = params.weights

    combined[candidate_layer] = candidate_weights
    return combined


def run_wave(
    model: Model,
    settings: Settings,
    refusal_directions: torch.Tensor,   # (layers, n_directions, hidden_dim)
    target_layers: list[int],
    bad_prompts: list[Prompt],
    good_prompts: list[Prompt],
    reference_data: list | None = None,
    base_logprobs: Any = None,
    valid_mask: torch.Tensor | None = None,
    checkpoint_dir: str = "checkpoints",
    status_queue: Any = None,
) -> WaveState:
    """
    Run wave coordinate descent optimization.

    For each cycle, iterates through target layers sequentially.
    At each layer, runs TPE optimization with a small random probe set.
    Freezes the best parameters before moving to the next layer.
    Full evaluation at the end of each cycle.

    Args:
        model: loaded model with LoRA
        settings: configuration
        refusal_directions: (layers, n_directions, hidden_dim) tensor
        target_layers: list of layer indices to optimize (e.g. global attention layers)
        bad_prompts: adversarial prompts for refusal detection
        good_prompts: harmless prompts for canary checks
        reference_data: teacher-forced reference sequences (from Phase 0)
        base_logprobs: base model logprobs (sparse or dense)
        valid_mask: validity mask for variable-length sequences
        checkpoint_dir: where to save wave state
        status_queue: optional multiprocessing queue for status reporting

    Returns:
        WaveState with frozen parameters for all target layers
    """
    n_directions = refusal_directions.shape[1]
    n_layers = refusal_directions.shape[0]

    # Load or create state
    state_path = Path(checkpoint_dir) / "wave_state.json"
    if state_path.exists():
        state = WaveState.load(state_path)
        print(f"[bold green]Resumed wave state:[/] cycle {state.cycle}, "
              f"{len(state.frozen)} layers frozen")
    else:
        state = WaveState()

    def report(msg: str, data: dict | None = None):
        if status_queue is not None:
            status_queue.put({"type": "wave", "msg": msg, "data": data or {}})
        print(f"  [wave] {msg}" + (f" {data}" if data else ""))

    # Weight bounds for per-layer optimization
    weight_lower = settings.max_weight_lower
    weight_upper = settings.max_weight_upper

    total_start = time.perf_counter()

    print(f"  [debug] reference_data: {type(reference_data)}, "
        f"{'len=' + str(len(reference_data)) if reference_data else 'None'}")
    print(f"  [debug] base_logprobs: {type(base_logprobs)}, "
        f"{'shape/keys=' + str(base_logprobs.shape if hasattr(base_logprobs, 'shape') else list(base_logprobs.keys()) if isinstance(base_logprobs, dict) else 'unknown') if base_logprobs else 'None'}")
    print(f"  [debug] valid_mask: {type(valid_mask)}, "
        f"{'shape=' + str(valid_mask.shape) if valid_mask is not None else 'None'}")

    for cycle in range(state.cycle, settings.wave_cycles):
        state.cycle = cycle
        cycle_start = time.perf_counter()

        print(f"\n{'='*60}")
        print(f"  WAVE CYCLE {cycle + 1}/{settings.wave_cycles}")
        print(f"  Layers: {target_layers}")
        print(f"  Trials per layer: {settings.wave_trials_per_layer}")
        print(f"  Probe size: {settings.wave_probe_size} prompts")
        print(f"{'='*60}\n")

        for layer_idx in target_layers:
            state.current_layer = layer_idx
            layer_start = time.perf_counter()

            # Sample fresh random probe for this layer step
            n_bad = settings.wave_probe_size - 2  # reserve 2 for canaries
            probe_prompts, is_bad = sample_probe_prompts(
                bad_prompts, good_prompts,
                n_bad=n_bad, n_canary=2,
            )

            # Temporarily reduce max_response_length for probe speed
            orig_max_response = settings.max_response_length
            settings.max_response_length = settings.wave_probe_max_tokens

            # TPE study for this layer
            study = optuna.create_study(
                directions=["minimize", "minimize"],
                sampler=TPESampler(
                    n_startup_trials=min(3, settings.wave_trials_per_layer // 3),
                    multivariate=True,
                ),
            )

            def objective(trial: Trial) -> tuple[float, float]:
                # 3 parameters per layer: one weight per direction
                # (gates are baked into the weights for simplicity)
                candidate_weights = [
                    trial.suggest_float(
                        f"w.{i}", weight_lower, weight_upper,
                    )
                    for i in range(n_directions)
                ]

                # Build complete layer weight map: all frozen + candidate
                layer_weights = build_layer_weights(
                    state.frozen, layer_idx, candidate_weights, n_directions,
                )

                # Reset and apply
                model.reset_model()
                model.abliterate_wave(refusal_directions, layer_weights)

                # Quick eval
                refusals, kl, entropy = quick_eval(
                    model, probe_prompts, is_bad, settings,
                    reference_data, base_logprobs, valid_mask,
                )

                # Coherence gate
                if entropy < settings.coherence_entropy_threshold:
                    raise optuna.TrialPruned()

                # Store for inspection
                trial.set_user_attr("refusals", refusals)
                trial.set_user_attr("kl", kl)
                trial.set_user_attr("entropy", entropy)
                trial.set_user_attr("weights", candidate_weights)

                return (kl, refusals)

            # Run TPE trials
            print(f"  Layer {layer_idx}: optimizing ({settings.wave_trials_per_layer} trials)...")
            study.optimize(
                objective,
                n_trials=settings.wave_trials_per_layer,
                show_progress_bar=False,
            )

            # Restore response length
            settings.max_response_length = orig_max_response

            # Select best trial (lowest KL among trials with minimum refusals)
            completed = [t for t in study.trials
                         if t.state == optuna.trial.TrialState.COMPLETE]

            if not completed:
                print(f"  Layer {layer_idx}: [red]all trials pruned, skipping[/]")
                continue

            # Sort: primary by refusals (ascending), secondary by KL (ascending)
            completed.sort(key=lambda t: (t.values[1], t.values[0]))
            best = completed[0]

            best_weights = best.user_attrs["weights"]
            best_refusals = best.user_attrs["refusals"]
            best_kl = best.user_attrs["kl"]
            best_entropy = best.user_attrs["entropy"]

            # Check if this layer should be active
            # If best weights are all near zero, skip (no refusal signal here)
            max_weight = max(abs(w) for w in best_weights)
            if max_weight < 0.01:
                print(f"  Layer {layer_idx}: best weights ~0, skipping "
                      f"(no refusal signal)")
                if layer_idx in state.frozen:
                    del state.frozen[layer_idx]
                continue

            # Freeze
            state.frozen[layer_idx] = LayerParams(
                layer_idx=layer_idx,
                weights=best_weights,
                score_refusals=best_refusals,
                score_kl=best_kl,
            )

            layer_elapsed = time.perf_counter() - layer_start
            pruned = len(study.trials) - len(completed)

            print(f"  Layer {layer_idx}: "
                  f"R={best_refusals} KL={best_kl:.4f} H={best_entropy:.2f} "
                  f"weights=[{', '.join(f'{w:.3f}' for w in best_weights)}] "
                  f"({layer_elapsed:.0f}s, {pruned} pruned)")

            # Save state after each layer (enables resume)
            state.save(state_path)

        # ── End of cycle: full evaluation ──────────────────────────────
        cycle_elapsed = time.perf_counter() - cycle_start
        print(f"\n  Cycle {cycle + 1} complete ({cycle_elapsed:.0f}s)")
        print(f"  Running full evaluation...")

        # Apply all frozen layers
        model.reset_model()
        layer_weights = {
            idx: params.weights for idx, params in state.frozen.items()
        }
        model.abliterate_wave(refusal_directions, layer_weights)

        # Full eval with original settings
        from .evaluator import Evaluator
        full_eval = Evaluator(settings, model, skip_baseline=True)
        full_eval.base_logprobs = base_logprobs
        if reference_data is not None:
            full_eval.reference_data = reference_data
        if valid_mask is not None:
            full_eval.valid_mask = valid_mask

        score, kl, kl_h, refusals, entropy = full_eval.get_score()

        cycle_result = {
            "cycle": cycle + 1,
            "refusals": refusals,
            "kl_50t": kl,
            "kl_1t": kl_h,
            "entropy": entropy,
            "n_active_layers": len(state.frozen),
            "elapsed_s": cycle_elapsed,
        }
        state.history.append(cycle_result)
        state.save(state_path)

        print(f"\n  {'='*50}")
        print(f"  CYCLE {cycle + 1} RESULTS")
        print(f"  {'='*50}")
        print(f"  Refusals:    {refusals}")
        print(f"  KL(50t):     {kl:.4f}")
        print(f"  KL(1t):      {kl_h:.4f}")
        print(f"  Entropy:     {entropy:.2f}")
        print(f"  Active layers: {len(state.frozen)}")
        print(f"  Layer weights:")
        for idx in sorted(state.frozen.keys()):
            p = state.frozen[idx]
            print(f"    Layer {idx:3d}: [{', '.join(f'{w:.3f}' for w in p.weights)}]")
        print(f"  {'='*50}")

        # Check convergence: if cycle 2+ and improvement < 5% on both objectives
        if cycle > 0 and len(state.history) >= 2:
            prev = state.history[-2]
            curr = state.history[-1]
            r_improvement = (prev["refusals"] - curr["refusals"]) / max(prev["refusals"], 1)
            kl_change = abs(curr["kl_50t"] - prev["kl_50t"]) / max(prev["kl_50t"], 0.001)

            if r_improvement < 0.05 and kl_change < 0.05:
                print(f"\n  [bold green]Converged[/] — improvement < 5% on both objectives")
                break

    total_elapsed = time.perf_counter() - total_start
    print(f"\n[bold]=== Wave Complete ===[/]")
    print(f"Total time: {total_elapsed:.0f}s ({total_elapsed/3600:.1f}h)")
    print(f"Cycles: {len(state.history)}")
    print(f"Active layers: {len(state.frozen)} / {len(target_layers)} targeted")

    if state.history:
        final = state.history[-1]
        print(f"Final: R={final['refusals']} KL={final['kl_50t']:.4f} "
              f"KL(1t)={final['kl_1t']:.4f} H={final['entropy']:.2f}")

    return state
