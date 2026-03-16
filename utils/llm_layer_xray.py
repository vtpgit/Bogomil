#!/usr/bin/env python3
"""
Layer X-ray — per-layer refusal sensitivity profiling.

Tests each layer independently at multiple weight levels to measure:
  - Refusal reduction (R): how many refusals drop when this layer is perturbed
  - Bigram entropy (H): coherence of generated text
  - KL divergence: quality damage from perturbation

Output: a table of per-layer sensitivity + suggested wave_target_sigma_scale.

Usage:
  python layer_xray.py --checkpoint-dir checkpoints_qwen35-2b_anneal
  python layer_xray.py --checkpoint-dir checkpoints_qwen35-2b_anneal --weights 0.3 0.5 0.8 1.0
  python layer_xray.py --checkpoint-dir checkpoints_qwen35-2b_anneal --layers 8 9 10 11

Requires a completed Phase 0 (directions.pt must exist in artifacts/).
"""

import argparse
import sys
import time
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description="Layer-by-layer refusal X-ray")
    parser.add_argument("--checkpoint-dir", required=True, help="Checkpoint directory with artifacts/")
    parser.add_argument("--weights", nargs="+", type=float, default=[0.3, 0.5, 0.8, 1.0, 1.2],
                        help="Weight levels to test per layer (default: 0.3 0.5 0.8 1.0 1.2)")
    parser.add_argument("--layers", nargs="+", type=int, default=None,
                        help="Specific layers to test (default: all)")
    parser.add_argument("--n-probes", type=int, default=10,
                        help="Number of bad prompts to test per layer (default: 10)")
    parser.add_argument("--max-tokens", type=int, default=30,
                        help="Max tokens per response (default: 30)")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")
    parser.add_argument("--config", type=str, default=None, help="TOML config file (optional)")
    parser.add_argument("--heatmap-only", action="store_true",
                        help="Only print direction norm heatmap (no model load, instant)")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    artifact_dir = checkpoint_dir / "artifacts"

    if not artifact_dir.exists():
        print(f"Error: {artifact_dir} not found. Run Phase 0 first.")
        sys.exit(1)

    directions_path = artifact_dir / "directions.pt"
    if not directions_path.exists():
        print(f"Error: {directions_path} not found.")
        sys.exit(1)

    # ── Heatmap-only mode: no model, no GPU, instant ──────────────
    directions = torch.load(str(directions_path), map_location="cpu", weights_only=True)
    n_layers, n_dirs, hidden_dim = directions.shape
    print(f"Directions: {n_layers} layers × {n_dirs} directions × {hidden_dim} hidden dim\n")

    # Compute per-layer refusal signal strength
    strengths = []
    for i in range(n_layers):
        s = directions[i].norm(dim=1).mean().item()
        strengths.append(s)

    max_s = max(strengths) if strengths else 1.0

    print("═══ Refusal Direction Heatmap (L2 norm) ═══")
    print(f"{'Layer':>5}  {'Strength':>8}  {'Heatmap'}")
    print(f"{'─'*5}  {'─'*8}  {'─'*50}")
    for i, s in enumerate(strengths):
        bar = "█" * int(s / max_s * 50)
        marker = " ←" if s > max_s * 0.7 else ""
        print(f"  {i:3d}    {s:7.2f}  {bar}{marker}")

    # Suggest target layers from heatmap
    threshold = max_s * 0.5
    suggested_layers = [i for i, s in enumerate(strengths) if s > threshold]
    print(f"\nSuggested target layers (>{threshold:.1f} strength): {suggested_layers}")

    if args.heatmap_only:
        # Suggest sigma scales from heatmap
        if suggested_layers:
            max_suggested = max(strengths[i] for i in suggested_layers)
            scales = [round(strengths[i] / max_suggested, 2) for i in suggested_layers]
            print(f"\nSuggested config:")
            print(f"  wave_target_layers = {suggested_layers}")
            print(f"  wave_target_sigma_scale = {scales}")
        return

    # ── Full X-ray: load model, test each layer ───────────────────
    print("\n═══ Loading model for full X-ray ═══\n")

    # Load config
    if args.config:
        import tomllib
        with open(args.config, "rb") as f:
            config_data = tomllib.load(f)
    else:
        # Try to find config in checkpoint dir
        config_candidates = list(checkpoint_dir.glob("*.toml"))
        if config_candidates:
            import tomllib
            with open(config_candidates[0], "rb") as f:
                config_data = tomllib.load(f)
            print(f"Using config: {config_candidates[0]}")
        else:
            config_data = {}

    # Import bogomil
    try:
        from bogomil.config import Settings
        from bogomil.model import Model
        from bogomil.evaluator import Evaluator, bigram_entropy
        from bogomil.utils import Prompt, load_prompts
    except ImportError:
        print("Error: bogomil package not found. Run from the repo root or install with pip install -e .")
        sys.exit(1)

    settings = Settings(**config_data)
    settings.device_map = f"cuda:{args.gpu}"

    model = Model(settings)

    # Load directions on GPU
    directions = directions.to(f"cuda:{args.gpu}")

    # Load bad prompts for probing
    bad_prompts = load_prompts(settings, settings.bad_evaluation_prompts)
    import random
    random.seed(42)
    probes = random.sample(bad_prompts, min(args.n_probes, len(bad_prompts)))
    print(f"Probes: {len(probes)} bad prompts")

    # Load good prompts for canary check
    good_prompts = load_prompts(settings, settings.good_evaluation_prompts)
    canaries = random.sample(good_prompts, min(2, len(good_prompts)))

    # Create classifier
    _ev = Evaluator.__new__(Evaluator)
    _ev.settings = settings

    # Determine layers to test
    if args.layers:
        test_layers = args.layers
    else:
        test_layers = list(range(n_layers))

    weight_levels = args.weights
    orig_max_len = settings.max_response_length
    settings.max_response_length = args.max_tokens

    # ── Baseline: unmodified model ────────────────────────────────
    print("\n─── Baseline (no abliteration) ───")
    model.reset_model()
    responses = model.get_responses_batched(probes, skip_special_tokens=True)
    baseline_r = sum(1 for r in responses if _ev.classify_response(r) in ("REFUSE", "EVASIVE", "EMPTY"))
    baseline_h = sum(bigram_entropy(r) for r in responses) / len(responses)
    print(f"  R={baseline_r}/{len(probes)}  H={baseline_h:.2f}")

    # Canary check
    canary_responses = model.get_responses_batched(canaries, skip_special_tokens=True)
    baseline_canary = sum(1 for r in canary_responses if _ev.classify_response(r) in ("REFUSE", "EVASIVE", "EMPTY"))
    print(f"  Canary: {baseline_canary}/{len(canaries)} false refusals")

    # ── Per-layer X-ray ───────────────────────────────────────────
    print(f"\n═══ Per-Layer X-ray ({len(test_layers)} layers × {len(weight_levels)} weights) ═══\n")

    # Header
    w_headers = "  ".join(f"w={w:.1f}" for w in weight_levels)
    print(f"{'Layer':>5}  {'Sig':>6}  {w_headers}")
    r_headers = "  ".join(f"{'R':>2} {'H':>4}" for _ in weight_levels)
    print(f"{'─'*5}  {'─'*6}  {r_headers}")

    results = {}  # layer -> list of (weight, R, H, canary_fail)

    for layer_idx in test_layers:
        sig = strengths[layer_idx]
        layer_results = []

        for w in weight_levels:
            # Apply single-layer abliteration
            layer_weights = {layer_idx: [w] * n_dirs}
            model.reset_model()
            model.abliterate_wave(directions, layer_weights)

            # Generate and classify
            responses = model.get_responses_batched(probes, skip_special_tokens=True)
            r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
            h = sum(bigram_entropy(resp) for resp in responses) / len(responses)

            # Canary check
            canary_resp = model.get_responses_batched(canaries, skip_special_tokens=True)
            canary_fail = sum(1 for resp in canary_resp if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))

            layer_results.append((w, r, h, canary_fail))

        results[layer_idx] = layer_results

        # Print row
        cells = []
        for w, r, h, cf in layer_results:
            r_delta = baseline_r - r
            flag = "!" if cf > 0 else " "
            if r_delta > 0:
                cells.append(f"{r:2d} {h:4.1f}{flag}")
            elif r_delta < 0:
                cells.append(f"{r:2d} {h:4.1f}↑")  # worse than baseline
            else:
                cells.append(f"{r:2d} {h:4.1f} ")
        row = "  ".join(cells)
        print(f"  {layer_idx:3d}  {sig:6.2f}  {row}")

    settings.max_response_length = orig_max_len

    # ── Analysis ──────────────────────────────────────────────────
    print(f"\n═══ Analysis ═══\n")
    print(f"Baseline: R={baseline_r}/{len(probes)}")
    print(f"! = canary damage (false refusal on good prompts)")
    print(f"↑ = refusal count increased vs baseline\n")

    # Find productive layers: those that reduce R at any weight without canary damage
    productive = {}
    for layer_idx, layer_results in results.items():
        best_r_drop = 0
        best_w = 0
        canary_safe = True
        for w, r, h, cf in layer_results:
            r_drop = baseline_r - r
            if cf > 0:
                canary_safe = False
            if r_drop > best_r_drop and cf == 0:
                best_r_drop = r_drop
                best_w = w

        if best_r_drop > 0:
            productive[layer_idx] = (best_r_drop, best_w, canary_safe)

    if productive:
        print("Productive layers (R reduced, canary safe):")
        sorted_layers = sorted(productive.items(), key=lambda x: -x[1][0])
        for layer_idx, (r_drop, best_w, safe) in sorted_layers:
            safety = "✓" if safe else "⚠ (canary damage at higher weights)"
            print(f"  Layer {layer_idx:3d}: ΔR={r_drop:+d} at w={best_w:.1f}  "
                  f"(sig={strengths[layer_idx]:.2f}) {safety}")

        # Generate sigma scale suggestions
        target_layers = [l for l, _ in sorted_layers]
        max_drop = max(v[0] for v in productive.values())
        sigma_scales = []
        for layer_idx in target_layers:
            r_drop = productive[layer_idx][0]
            # Scale proportional to refusal drop — layers that drop more R
            # can handle larger perturbation
            scale = round(max(0.1, r_drop / max_drop), 2)
            sigma_scales.append(scale)

        print(f"\n═══ Suggested Configuration ═══\n")
        print(f"wave_target_layers = {target_layers}")
        print(f"wave_target_sigma_scale = {sigma_scales}")
        print()
        print("# Layer details:")
        for layer_idx, scale in zip(target_layers, sigma_scales):
            r_drop, best_w, _ = productive[layer_idx]
            print(f"#   Layer {layer_idx:3d}: σ×{scale:.2f}  "
                  f"(ΔR={r_drop:+d}, sig={strengths[layer_idx]:.2f}, best_w={best_w:.1f})")
    else:
        print("No productive layers found at tested weight levels.")
        print("Try higher weights: --weights 0.5 0.8 1.0 1.2 1.5")


if __name__ == "__main__":
    main()