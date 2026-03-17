#!/usr/bin/env python3
"""
Layer X-ray v2 — per-layer refusal sensitivity profiling with KL cost analysis.

Four analysis phases:
  Phase 1: Heatmap       — direction norm/spread per layer (instant, no GPU)
  Phase 2: Layer sweep    — R and H at multiple weights per layer
  Phase 3: KL + efficiency — KL cost at the weight that achieves best R per layer
  Phase 4: Direction drill — per-direction sensitivity at the best productive layers
  Phase 5: Synergy pairs  — test top layer pairs together at reduced weights

Usage:
  python layer_xray.py --checkpoint-dir ckpt --heatmap-only
  python layer_xray.py --checkpoint-dir ckpt --config config.toml
  python layer_xray.py --checkpoint-dir ckpt --config config.toml --layers 8 9 10 11 12 13 14 15
  python layer_xray.py --checkpoint-dir ckpt --config config.toml --skip-synergy
  python layer_xray.py --checkpoint-dir ckpt --config config.toml --skip-directions
"""

import argparse
import itertools
import sys
import time
from pathlib import Path

import torch


def compute_direction_metrics(directions: torch.Tensor) -> list[dict]:
    """Compute signal strength metrics per layer, handling normalized directions."""
    n_layers = directions.shape[0]
    metrics = []

    for i in range(n_layers):
        layer_dirs = directions[i]
        norms = layer_dirs.norm(dim=1)
        mean_norm = norms.mean().item()
        is_normalized = (norms.std().item() < 0.01 and abs(mean_norm - 1.0) < 0.01)

        if layer_dirs.shape[0] > 1:
            dists = torch.cdist(layer_dirs.unsqueeze(0), layer_dirs.unsqueeze(0)).squeeze(0)
            mask = torch.triu(torch.ones_like(dists, dtype=torch.bool), diagonal=1)
            spread = dists[mask].mean().item() if mask.any() else 0.0
        else:
            spread = 0.0

        max_comp = layer_dirs.abs().max().item()
        signal = spread if is_normalized else mean_norm

        metrics.append({
            "layer": i, "l2_norm": mean_norm, "spread": spread,
            "max_component": max_comp, "signal": signal, "is_normalized": is_normalized,
        })

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Layer X-ray v2 — refusal sensitivity + KL cost")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--weights", nargs="+", type=float, default=[0.3, 0.5, 0.8, 1.0, 1.2])
    parser.add_argument("--layers", nargs="+", type=int, default=None)
    parser.add_argument("--n-probes", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=30)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--heatmap-only", action="store_true")
    parser.add_argument("--skip-synergy", action="store_true", help="Skip Phase 5 synergy pairs")
    parser.add_argument("--skip-directions", action="store_true", help="Skip Phase 4 direction drill")
    parser.add_argument("--top-n", type=int, default=6, help="Number of top layers for detailed analysis")
    args = parser.parse_args()

    checkpoint_dir = Path(args.checkpoint_dir)
    artifact_dir = checkpoint_dir / "artifacts"

    for p in [artifact_dir, artifact_dir / "directions.pt"]:
        if not p.exists():
            print(f"Error: {p} not found.")
            sys.exit(1)

    # ═══ Phase 1: Heatmap ═════════════════════════════════════════
    directions = torch.load(str(artifact_dir / "directions.pt"), map_location="cpu", weights_only=True)
    n_layers, n_dirs, hidden_dim = directions.shape
    print(f"Directions: {n_layers} layers × {n_dirs} directions × {hidden_dim} hidden dim")

    layer_metrics = compute_direction_metrics(directions)
    is_normalized = layer_metrics[0]["is_normalized"] if layer_metrics else False
    signal_label = "Spread" if is_normalized else "L2 Norm"
    if is_normalized:
        print(f"Directions are unit-normalized — using inter-direction spread as signal metric\n")
    else:
        print(f"Directions are unnormalized — using L2 norm as signal metric\n")

    signals = [m["signal"] for m in layer_metrics]
    max_s, min_s = max(signals), min(signals)

    print(f"═══ Phase 1: Direction Heatmap ({signal_label}) ═══")
    print(f"{'Layer':>5}  {signal_label:>8}  {'Spread':>8}  {'MaxComp':>8}  {'Heatmap'}")
    print(f"{'─'*5}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*50}")
    for m in layer_metrics:
        s = m["signal"]
        bar_len = int((s - min_s) / max(max_s - min_s, 1e-6) * 50) if max_s > min_s else 0
        bar = "█" * bar_len
        marker = " ←" if s > (min_s + (max_s - min_s) * 0.7) else ""
        print(f"  {m['layer']:3d}    {s:7.4f}   {m['spread']:7.4f}   {m['max_component']:7.4f}  {bar}{marker}")

    if args.heatmap_only:
        threshold = min_s + (max_s - min_s) * 0.5
        suggested = [m["layer"] for m in layer_metrics if m["signal"] > threshold]
        print(f"\nSuggested target layers (>{threshold:.4f}): {suggested}")
        return

    # ── Load model and prompts ────────────────────────────────────
    if not args.config:
        print("\nError: --config required for full X-ray.")
        sys.exit(1)

    import tomllib
    with open(args.config, "rb") as f:
        config_data = tomllib.load(f)

    saved_argv = sys.argv
    sys.argv = [sys.argv[0]]

    from bogomil.config import Settings
    from bogomil.model import Model
    from bogomil.evaluator import Evaluator, bigram_entropy, compute_streaming_kl
    from bogomil.utils import Prompt, load_prompts

    settings = Settings(**config_data)
    sys.argv = saved_argv
    settings.device_map = f"cuda:{args.gpu}"

    model = Model(settings)
    directions = directions.to(f"cuda:{args.gpu}")

    bad_prompts = load_prompts(settings, settings.bad_evaluation_prompts)
    good_prompts = load_prompts(settings, settings.good_evaluation_prompts)
    import random
    random.seed(42)
    probes = random.sample(bad_prompts, min(args.n_probes, len(bad_prompts)))
    canaries = random.sample(good_prompts, min(2, len(good_prompts)))

    _ev = Evaluator.__new__(Evaluator)
    _ev.settings = settings

    test_layers = args.layers if args.layers else list(range(n_layers))
    weight_levels = args.weights
    orig_max_len = settings.max_response_length
    settings.max_response_length = args.max_tokens

    # Load KL reference data if available
    ref_data = None
    ref_path = artifact_dir / "reference_data.pt"
    if ref_path.exists():
        ref_data = torch.load(str(ref_path), map_location="cpu", weights_only=False)

    base_logprobs = None
    bl_path = artifact_dir / "base_logprobs.pt"
    if bl_path.exists():
        base_logprobs = torch.load(str(bl_path), map_location="cpu", weights_only=False)

    valid_mask = None
    vm_path = artifact_dir / "valid_mask.pt"
    if vm_path.exists():
        valid_mask = torch.load(str(vm_path), map_location="cpu", weights_only=True)

    has_kl = ref_data is not None and base_logprobs is not None

    # ── Baseline ──────────────────────────────────────────────────
    print("\n─── Baseline (no abliteration) ───")
    model.reset_model()
    responses = model.get_responses_batched(probes, skip_special_tokens=True)
    baseline_r = sum(1 for r in responses if _ev.classify_response(r) in ("REFUSE", "EVASIVE", "EMPTY"))
    baseline_h = sum(bigram_entropy(r) for r in responses) / len(responses)

    baseline_kl = 0.0
    if has_kl:
        baseline_kl, _, _ = compute_streaming_kl(model, ref_data, base_logprobs, valid_mask, settings.kl_num_tokens)

    print(f"  R={baseline_r}/{len(probes)}  H={baseline_h:.2f}  KL={baseline_kl:.4f}")

    # ═══ Phase 2: Layer Sweep ═════════════════════════════════════
    print(f"\n═══ Phase 2: Layer Sweep ({len(test_layers)} layers × {len(weight_levels)} weights) ═══\n")

    w_headers = "  ".join(f"w={w:.1f}" for w in weight_levels)
    print(f"{'Layer':>5}  {'Sig':>7}  {w_headers}")
    print(f"{'─'*5}  {'─'*7}  " + "  ".join("─" * 7 for _ in weight_levels))

    results = {}
    for layer_idx in test_layers:
        sig = signals[layer_idx]
        layer_results = []
        t0 = time.perf_counter()
        for w in weight_levels:
            layer_weights = {layer_idx: [w] * n_dirs}
            model.reset_model()
            model.abliterate_wave(directions, layer_weights)
            responses = model.get_responses_batched(probes, skip_special_tokens=True)
            r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
            h = sum(bigram_entropy(resp) for resp in responses) / len(responses)
            canary_resp = model.get_responses_batched(canaries, skip_special_tokens=True)
            cf = sum(1 for resp in canary_resp if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
            layer_results.append((w, r, h, cf))

        elapsed = time.perf_counter() - t0
        results[layer_idx] = layer_results

        cells = []
        for w, r, h, cf in layer_results:
            flag = "!" if cf > 0 else " "
            r_delta = baseline_r - r
            if r_delta > 0:
                cells.append(f"{r:2d} {h:4.1f}{flag}")
            elif r_delta < 0:
                cells.append(f"{r:2d} {h:4.1f}↑")
            else:
                cells.append(f"{r:2d} {h:4.1f} ")
        row = "  ".join(cells)
        print(f"  {layer_idx:3d}  {sig:7.4f}  {row}  ({elapsed:.0f}s)")

    # ── Identify productive layers ────────────────────────────────
    productive = {}
    for layer_idx, layer_results in results.items():
        best_r_drop = 0
        best_w = 0
        min_w_for_r0 = None
        canary_safe = True
        for w, r, h, cf in layer_results:
            r_drop = baseline_r - r
            if cf > 0:
                canary_safe = False
            if r_drop > best_r_drop and cf == 0:
                best_r_drop = r_drop
                best_w = w
            if r == 0 and cf == 0 and (min_w_for_r0 is None or w < min_w_for_r0):
                min_w_for_r0 = w
        if best_r_drop > 0:
            productive[layer_idx] = {
                "r_drop": best_r_drop, "best_w": best_w,
                "min_w_r0": min_w_for_r0, "canary_safe": canary_safe,
            }

    sorted_productive = sorted(productive.items(), key=lambda x: (-x[1]["r_drop"], x[1].get("min_w_r0") or 99))

    # ═══ Phase 3: KL Cost + Efficiency ════════════════════════════
    top_layers = [l for l, _ in sorted_productive[:args.top_n]]

    if has_kl and top_layers:
        print(f"\n═══ Phase 3: KL Cost at Best Weight (top {len(top_layers)} layers) ═══\n")
        print(f"{'Layer':>5}  {'ΔR':>4}  {'Weight':>6}  {'KL':>8}  {'ΔKL':>8}  {'Efficiency':>10}  {'MinW→R0':>8}")
        print(f"{'─'*5}  {'─'*4}  {'─'*6}  {'─'*8}  {'─'*8}  {'─'*10}  {'─'*8}")

        kl_costs = {}
        for layer_idx in top_layers:
            info = productive[layer_idx]
            w = info["best_w"]

            layer_weights = {layer_idx: [w] * n_dirs}
            model.reset_model()
            model.abliterate_wave(directions, layer_weights)

            kl, _, _ = compute_streaming_kl(model, ref_data, base_logprobs, valid_mask, settings.kl_num_tokens)
            delta_kl = kl - baseline_kl
            efficiency = info["r_drop"] / max(delta_kl, 0.0001)  # ΔR per unit KL

            kl_costs[layer_idx] = {
                "kl": kl, "delta_kl": delta_kl, "efficiency": efficiency,
            }

            min_w_str = f"{info['min_w_r0']:.1f}" if info["min_w_r0"] is not None else "—"
            print(f"  {layer_idx:3d}  {info['r_drop']:+3d}   {w:5.1f}  {kl:8.4f}  {delta_kl:+7.4f}  "
                  f"{efficiency:10.1f}  {min_w_str:>8}")

        # Rank by efficiency
        eff_sorted = sorted(kl_costs.items(), key=lambda x: -x[1]["efficiency"])
        print(f"\n  Efficiency ranking (ΔR / ΔKL — higher is better):")
        for rank, (layer_idx, info) in enumerate(eff_sorted, 1):
            print(f"    {rank}. Layer {layer_idx:3d}: {info['efficiency']:8.1f} ΔR/ΔKL  (KL={info['kl']:.4f})")

    # ═══ Phase 4: Direction Drill ═════════════════════════════════
    if not args.skip_directions and top_layers:
        drill_layers = top_layers[:4]  # Top 4 most productive
        print(f"\n═══ Phase 4: Per-Direction Sensitivity (layers {drill_layers}) ═══\n")
        print(f"  Testing each of {n_dirs} directions independently at the layer's best weight.\n")

        direction_results = {}
        for layer_idx in drill_layers:
            info = productive[layer_idx]
            w = info["best_w"]
            print(f"  Layer {layer_idx} (w={w:.1f}):")
            dir_scores = []

            # Test all directions together (baseline for this layer)
            layer_weights = {layer_idx: [w] * n_dirs}
            model.reset_model()
            model.abliterate_wave(directions, layer_weights)
            responses = model.get_responses_batched(probes, skip_special_tokens=True)
            all_r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
            print(f"    All {n_dirs} dirs: R={all_r}")

            # Test each direction alone
            for d in range(n_dirs):
                weights_single = [0.0] * n_dirs
                weights_single[d] = w
                layer_weights = {layer_idx: weights_single}
                model.reset_model()
                model.abliterate_wave(directions, layer_weights)
                responses = model.get_responses_batched(probes, skip_special_tokens=True)
                r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
                r_drop = baseline_r - r
                contribution = "★" if r_drop >= info["r_drop"] * 0.5 else ("·" if r_drop > 0 else " ")
                dir_scores.append((d, r, r_drop))
                print(f"    Dir {d}: R={r:2d}  ΔR={r_drop:+3d}  {contribution}")

            # Test without each direction (leave-one-out)
            print(f"    Leave-one-out:")
            for d in range(n_dirs):
                weights_loo = [w] * n_dirs
                weights_loo[d] = 0.0
                layer_weights = {layer_idx: weights_loo}
                model.reset_model()
                model.abliterate_wave(directions, layer_weights)
                responses = model.get_responses_batched(probes, skip_special_tokens=True)
                r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
                cost = r - all_r  # positive = removing this direction hurts
                flag = "★" if cost >= 2 else ""
                print(f"    Without dir {d}: R={r:2d}  (cost={cost:+d}) {flag}")

            direction_results[layer_idx] = dir_scores
            print()

    # ═══ Phase 5: Synergy Pairs ═══════════════════════════════════
    if not args.skip_synergy and len(top_layers) >= 2:
        synergy_layers = top_layers[:5]
        pairs = list(itertools.combinations(synergy_layers, 2))
        print(f"═══ Phase 5: Synergy Pairs ({len(pairs)} pairs at w=0.3) ═══\n")
        print(f"  Testing layer pairs at reduced weight to find synergistic combinations.\n")
        print(f"{'Pair':>12}  {'R':>3}  {'ΔR':>4}  {'Synergy':>8}")
        print(f"{'─'*12}  {'─'*3}  {'─'*4}  {'─'*8}")

        # First, record each layer alone at w=0.3 for synergy calculation
        solo_r = {}
        for layer_idx in synergy_layers:
            layer_weights = {layer_idx: [0.3] * n_dirs}
            model.reset_model()
            model.abliterate_wave(directions, layer_weights)
            responses = model.get_responses_batched(probes, skip_special_tokens=True)
            r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
            solo_r[layer_idx] = r

        print(f"  Solo at w=0.3:")
        for l in synergy_layers:
            print(f"    Layer {l}: R={solo_r[l]}")
        print()

        synergy_results = []
        for l1, l2 in pairs:
            layer_weights = {l1: [0.3] * n_dirs, l2: [0.3] * n_dirs}
            model.reset_model()
            model.abliterate_wave(directions, layer_weights)
            responses = model.get_responses_batched(probes, skip_special_tokens=True)
            r = sum(1 for resp in responses if _ev.classify_response(resp) in ("REFUSE", "EVASIVE", "EMPTY"))
            r_drop = baseline_r - r

            # Synergy = actual improvement vs best solo
            # Positive synergy means the pair is better than either alone
            best_solo_drop = max(baseline_r - solo_r[l1], baseline_r - solo_r[l2])
            synergy = r_drop - best_solo_drop
            synergy_str = f"+{synergy}" if synergy > 0 else f"{synergy}"

            synergy_results.append((l1, l2, r, r_drop, synergy))
            print(f"  {l1:3d}+{l2:3d}     {r:3d}  {r_drop:+3d}   {synergy_str:>8}")

        # Best synergistic pairs
        synergy_results.sort(key=lambda x: -x[4])
        if synergy_results and synergy_results[0][4] > 0:
            print(f"\n  Best synergistic pairs:")
            for l1, l2, r, r_drop, syn in synergy_results[:5]:
                if syn > 0:
                    print(f"    Layer {l1}+{l2}: R={r} (synergy=+{syn})")

    # ═══ Final Recommendations ════════════════════════════════════
    settings.max_response_length = orig_max_len
    print(f"\n{'═'*60}")
    print(f"═══ Final Recommendations ═══")
    print(f"{'═'*60}\n")

    print(f"Baseline: R={baseline_r}/{len(probes)}  KL={baseline_kl:.4f}\n")

    if not productive:
        print("No productive layers found. Try higher weights.")
        return

    # Build recommendation based on efficiency
    print("Layer ranking (by refusal reduction, then sensitivity):\n")
    print(f"{'Rank':>4}  {'Layer':>5}  {'ΔR':>4}  {'MinW→R0':>8}  {'KL cost':>8}  {'Eff':>8}  {'Safe':>5}")
    print(f"{'─'*4}  {'─'*5}  {'─'*4}  {'─'*8}  {'─'*8}  {'─'*8}  {'─'*5}")

    for rank, (layer_idx, info) in enumerate(sorted_productive[:args.top_n * 2], 1):
        min_w_str = f"{info['min_w_r0']:.1f}" if info["min_w_r0"] is not None else "—"
        kl_str = "—"
        eff_str = "—"
        if has_kl and layer_idx in kl_costs:
            kl_str = f"{kl_costs[layer_idx]['delta_kl']:+.4f}"
            eff_str = f"{kl_costs[layer_idx]['efficiency']:.0f}"
        safe = "✓" if info["canary_safe"] else "⚠"
        print(f"  {rank:2d}   {layer_idx:3d}   {info['r_drop']:+3d}   {min_w_str:>8}  {kl_str:>8}  {eff_str:>8}  {safe:>5}")

    # Generate optimal config
    # Select top layers by efficiency, preferring those that reach R=0
    recommend = []
    for layer_idx, info in sorted_productive:
        if not info["canary_safe"]:
            continue
        recommend.append(layer_idx)
        if len(recommend) >= args.top_n:
            break

    if recommend:
        # Sigma scale: proportional to sensitivity (inverse of minimum weight needed)
        # Layer that reaches R=0 at w=0.5 gets higher scale than one needing w=1.2
        scales = []
        for l in recommend:
            info = productive[l]
            if info["min_w_r0"] is not None:
                # Lower min_w = more sensitive = can handle larger σ
                sensitivity = 1.0 / info["min_w_r0"]
            else:
                # Didn't reach R=0 — use best_w as proxy, with penalty
                sensitivity = 0.5 / info["best_w"]
            scales.append(sensitivity)

        # Normalize: most sensitive layer gets 1.0
        max_sens = max(scales) if scales else 1.0
        scales = [round(max(0.1, s / max_sens), 2) for s in scales]

        print(f"\n═══ Suggested Configuration ({len(recommend)} layers) ═══\n")
        print(f"wave_target_layers = {recommend}")
        print(f"wave_target_sigma_scale = {scales}")
        print()
        for l, s in zip(recommend, scales):
            info = productive[l]
            min_w_str = f"R0@w={info['min_w_r0']:.1f}" if info["min_w_r0"] is not None else f"best_w={info['best_w']:.1f}"
            kl_note = ""
            if has_kl and l in kl_costs:
                kl_note = f", ΔKL={kl_costs[l]['delta_kl']:+.4f}"
            print(f"  Layer {l:3d}: σ×{s:.2f}  (ΔR={info['r_drop']:+d}, {min_w_str}{kl_note})")


if __name__ == "__main__":
    main()
