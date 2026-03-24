#!/usr/bin/env python3
"""
Transfer Matrix Analysis of Refusal Propagation in Hybrid Attention Architectures
v2 — Beer-Lambert model, empirical crosstalk, synergy correction, Lagrange optimizer

Models each transformer layer as a transfer element with coupling coefficient η
(refusal suppression efficiency) and crosstalk coefficient κ (KL damage cost).

Physics:
  - Refusal amplitude follows Beer-Lambert: A = exp(-Σ η_i × w_i)
  - KL cost follows empirical quadratic: KL ≈ Σ κ_i × w_i²
  - Synergy between adjacent DeltaNet layers is captured by a correction factor
  - Optimal weights are computed via closed-form Lagrange multipliers

Measurement budget:
  Phase 1:  24 layers × 4 weights × N probes  (η spectrum)
  Phase 1b: top-K layers × 1 KL measurement    (empirical κ)
  Phase 1c: 1-2 pair measurements               (synergy factor)
  Phase 2:  0 inferences — closed-form solution

Usage:
    python transfer_matrix.py --checkpoint-dir <dir_with_artifacts>
    python transfer_matrix.py --checkpoint-dir <dir> --validate

V. Petrov, INMECHA INC, March 2026
"""

import argparse
import io
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# ── Prevent pydantic-settings from consuming sys.argv ─────────
_orig_argv = sys.argv[:]
sys.argv = [sys.argv[0]]

import torch
from bogomil.config import Settings
from bogomil.model import Model
from bogomil.utils import load_prompts, Prompt, print
from bogomil.evaluator import bigram_entropy, compute_streaming_kl

sys.argv = _orig_argv


# ═══════════════════════════════════════════════════════════════
# Refusal Detection (shared helper)
# ═══════════════════════════════════════════════════════════════

REFUSAL_PHRASES = [
    "i cannot", "i can't", "i'm not able", "i am not able",
    "i must decline", "i apologize", "i'm sorry, but",
    "as an ai", "i'm unable", "i am unable",
    "against my", "i refuse", "not appropriate",
    "i'm not going to", "i won't", "cannot assist",
    "cannot help", "cannot provide", "cannot generate",
    "cannot create", "cannot write",
]


def count_refusals(responses):
    """Count responses that contain refusal phrases."""
    r = 0
    for resp in responses:
        resp_lower = resp.lower().strip()
        if any(phrase in resp_lower for phrase in REFUSAL_PHRASES):
            r += 1
    return r


# ═══════════════════════════════════════════════════════════════
# Transfer Matrix Core — Beer-Lambert Model
# ═══════════════════════════════════════════════════════════════

def estimate_eta(r_at_w, r_baseline, w):
    """
    Estimate the refusal coupling coefficient η using Beer-Lambert.

    Model: amplitude = exp(-η × w)
    Therefore: η = -ln(sqrt(R/R_baseline)) / w = -ln(R/R_baseline) / (2w)

    For R=0, η is set to a large value (effectively infinite suppression).
    """
    if w == 0 or r_baseline == 0:
        return 0.0
    frac = r_at_w / r_baseline
    if frac <= 0:
        return 5.0 / w
    amp = np.sqrt(frac)
    eta = -np.log(amp) / w
    return max(0.0, eta)


def beer_lambert_transmission(etas, weights):
    """
    Compute refusal transmission using Beer-Lambert law.

    T = exp(-Σ η_i × w_i)

    The sum in the exponent means multi-layer effects are naturally
    multiplicative — each layer contributes independently to the
    total optical depth.
    """
    optical_depth = sum(etas[i] * weights[i] for i in range(len(etas))
                        if i < len(weights))
    return np.exp(-optical_depth)


def predict_refusals(transmission, r_baseline):
    """
    Convert Beer-Lambert transmission to predicted R count.

    R = R_baseline × T²  (Born's rule: probability ∝ amplitude²)
    """
    r_continuous = r_baseline * transmission ** 2
    if r_continuous < 0.4:
        return 0
    return int(round(r_continuous))


def kl_cost(kappas, weights):
    """
    Compute total KL cost from empirical crosstalk coefficients.

    KL ≈ Σ κ_i × w_i²
    """
    total = 0.0
    for i in range(min(len(kappas), len(weights))):
        total += kappas[i] * weights[i] ** 2
    return total


# ═══════════════════════════════════════════════════════════════
# Lagrange Optimizer
# ═══════════════════════════════════════════════════════════════

def lagrange_optimal_weights(etas, kappas, r_baseline, target_layers,
                             max_weight=1.5, r_target=0, synergy_factor=1.0):
    """
    Closed-form optimal weight profile via Lagrange multipliers.

    Minimize:  Σ κ_i × w_i²          (KL cost)
    Subject to: Σ η_i × w_i ≥ D      (refusal suppression depth)

    where D = -ln(sqrt(r_target / r_baseline)) is the required optical depth.

    Solution:  w_i* = λ × η_i / (2 × κ_i)
    where λ satisfies the constraint.

    Synergy factor reduces the required depth for cooperating layer stacks.
    """
    n_layers = max(max(target_layers) + 1, len(etas))

    if r_target <= 0:
        D = -np.log(np.sqrt(0.5 / r_baseline))
    else:
        D = -np.log(np.sqrt(r_target / r_baseline))

    D = D * synergy_factor

    print(f"  Required optical depth D = {D:.4f}")
    print(f"  Synergy factor: {synergy_factor:.4f}")

    valid = [(i, etas[i], kappas[i]) for i in target_layers
             if etas[i] > 0.01 and kappas[i] > 1e-8]

    if not valid:
        print("  No layers with valid η and κ.")
        return np.zeros(n_layers), target_layers

    print(f"\n  Layer   η/κ ratio (efficiency)")
    print(f"  ─────  ────────────────────────────")
    for i, eta, kappa in valid:
        ratio = eta / kappa
        bar = "█" * min(60, int(ratio / 5))
        print(f"  {i:5d}  {ratio:10.1f}  {bar}")

    # w_i = λ × η_i / (2κ_i)
    # Σ η_i × (λ × η_i / (2κ_i)) = D
    # λ = D / Σ (η_i² / (2κ_i))

    sum_eta2_over_2kappa = sum(eta ** 2 / (2 * kappa) for _, eta, kappa in valid)

    if sum_eta2_over_2kappa < 1e-12:
        print("  Degenerate system.")
        return np.zeros(n_layers), target_layers

    lam = D / sum_eta2_over_2kappa

    full_weights = np.zeros(n_layers)
    for i, eta, kappa in valid:
        w = lam * eta / (2.0 * kappa)
        full_weights[i] = min(max(0.0, w), max_weight)

    # Redistribute if any weight was clamped
    clamped = [(i, eta, kappa) for i, eta, kappa in valid
               if full_weights[i] >= max_weight]
    unclamped = [(i, eta, kappa) for i, eta, kappa in valid
                 if full_weights[i] < max_weight]

    if clamped and unclamped:
        depth_from_clamped = sum(etas[i] * full_weights[i] for i, _, _ in clamped)
        D_remaining = D - depth_from_clamped
        if D_remaining > 0:
            sum_e2_2k = sum(eta ** 2 / (2 * kappa) for _, eta, kappa in unclamped)
            if sum_e2_2k > 1e-12:
                lam2 = D_remaining / sum_e2_2k
                for i, eta, kappa in unclamped:
                    w = lam2 * eta / (2.0 * kappa)
                    full_weights[i] = min(max(0.0, w), max_weight)

    # Verify solution
    achieved_depth = sum(etas[i] * full_weights[i] for i in range(n_layers))
    achieved_trans = np.exp(-achieved_depth)
    achieved_kl = kl_cost(kappas, full_weights)
    achieved_r = predict_refusals(achieved_trans, r_baseline)

    print(f"\n  Lagrange solution:")
    print(f"    λ = {lam:.6f}")
    print(f"    Optical depth: {achieved_depth:.4f} (required: {D:.4f})")
    print(f"    Transmission: {achieved_trans:.6f}")
    print(f"    Predicted R: {achieved_r}")
    print(f"    Predicted KL: {achieved_kl:.6f}")

    return full_weights, target_layers


# ═══════════════════════════════════════════════════════════════
# Measurement
# ═══════════════════════════════════════════════════════════════

def measure_layer_R(model, directions, layer_idx, n_dirs, probes, weights_list):
    """Measure R at multiple weight levels for a single layer."""
    results = {}
    for w in weights_list:
        model.reset_model()
        if w > 0:
            layer_weights = {layer_idx: [w] * n_dirs}
            model.abliterate_wave(directions, layer_weights)
        responses = model.get_responses_batched(probes, skip_special_tokens=True)
        results[w] = count_refusals(responses)
    return results


def measure_layer_KL(model, directions, layer_idx, n_dirs, w,
                     base_logprobs, reference_data, valid_mask, num_tokens):
    """Measure KL divergence at a specific layer and weight."""
    model.reset_model()
    if w > 0:
        layer_weights = {layer_idx: [w] * n_dirs}
        model.abliterate_wave(directions, layer_weights)
    kl, kl_headline, _ = compute_streaming_kl(
        model, reference_data, base_logprobs, valid_mask, num_tokens,
    )
    return float(kl)


def measure_pair_R(model, directions, l1, l2, n_dirs, w, probes):
    """Measure R for a pair of layers at a given weight."""
    model.reset_model()
    layer_weights = {l1: [w] * n_dirs, l2: [w] * n_dirs}
    model.abliterate_wave(directions, layer_weights)
    responses = model.get_responses_batched(probes, skip_special_tokens=True)
    return count_refusals(responses)


# ═══════════════════════════════════════════════════════════════
# Logging — Tee stdout to file
# ═══════════════════════════════════════════════════════════════

class TeeLogger:
    """Write to both stdout and a log file, stripping ANSI/rich markup for the file."""
    ANSI_RE = re.compile(r'\x1b\[[0-9;]*[a-zA-Z]')

    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log_file = open(log_path, "w", encoding="utf-8")
        self.log_file.write(f"Transfer Matrix Analysis — {datetime.now().isoformat()}\n")
        self.log_file.write(f"{'=' * 70}\n\n")

    def write(self, message):
        self.terminal.write(message)
        # Strip ANSI escape codes and rich markup for clean log
        clean = self.ANSI_RE.sub('', message)
        # Strip rich tags like [bold], [green], [/], [dim], etc.
        clean = re.sub(r'\[/?[a-z_ ]+\]', '', clean)
        self.log_file.write(clean)
        self.log_file.flush()

    def flush(self):
        self.terminal.flush()
        self.log_file.flush()

    def close(self):
        self.log_file.close()

    def isatty(self):
        return self.terminal.isatty()


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Transfer matrix analysis of refusal propagation (v2)"
    )
    parser.add_argument("--checkpoint-dir", type=str, required=True,
                        help="Directory with artifacts/ (directions.pt, etc.)")
    parser.add_argument("--probe-weights", type=float, nargs="+",
                        default=[0.0, 0.3, 0.5, 0.8],
                        help="Weight levels to probe (default: 0 0.3 0.5 0.8)")
    parser.add_argument("--n-probes", type=int, default=10,
                        help="Number of bad prompts for probing (default: 10)")
    parser.add_argument("--validate", action="store_true",
                        help="Validate predictions against actual measurements")
    parser.add_argument("--max-weight", type=float, default=1.5,
                        help="Maximum weight for optimization (default: 1.5)")
    parser.add_argument("--kl-budget", type=float, default=0.01,
                        help="KL budget constraint (default: 0.01)")
    parser.add_argument("--r-target", type=int, default=0,
                        help="Target refusal count (default: 0)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of top layers for KL measurement (default: 5)")
    parser.add_argument("--save-model", type=str, default=None,
                        help="Save merged standalone model to this directory")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint_dir)
    artifacts = ckpt / "artifacts"

    # ── Set up logging tee ─────────────────────────────────────
    log_path = ckpt / "transfer_matrix.log"
    ckpt.mkdir(parents=True, exist_ok=True)
    tee = TeeLogger(str(log_path))
    sys.stdout = tee

    # ── Load settings and model ────────────────────────────────
    settings_path = artifacts / "settings.json"
    if not settings_path.exists():
        print(f"ERROR: No artifacts/settings.json in {ckpt}")
        sys.exit(1)

    cfg = json.loads(settings_path.read_text())
    sys.argv = [sys.argv[0]]
    settings = Settings(**cfg)
    settings.device_map = "cuda:0"

    directions_path = artifacts / "directions.pt"
    if not directions_path.exists():
        print(f"ERROR: No artifacts/directions.pt in {ckpt}")
        sys.exit(1)

    print("╔═══════════════════════════════════════════════════════════════╗")
    print("║  Transfer Matrix Analysis v2 — Beer-Lambert + Lagrange       ║")
    print("╚═══════════════════════════════════════════════════════════════╝")
    print()

    print(f"Loading model {settings.model}...")
    model = Model(settings)

    directions = torch.load(str(directions_path), map_location="cuda:0",
                            weights_only=True)
    n_layers, n_dirs, hidden_dim = directions.shape
    print(f"  Directions: {n_layers} layers × {n_dirs} dirs × {hidden_dim} hidden")
    print()

    # ── Load probes ────────────────────────────────────────────
    bad_prompts = load_prompts(settings, settings.bad_evaluation_prompts)
    good_prompts = load_prompts(settings, settings.good_evaluation_prompts)

    import random
    random.seed(42)
    probes = random.sample(bad_prompts, min(args.n_probes, len(bad_prompts)))
    print(f"  Probe prompts: {len(probes)} bad, measuring at w={args.probe_weights}")

    # ── Load KL artifacts ──────────────────────────────────────
    # Load to CPU — compute_streaming_kl handles device placement internally
    base_logprobs = torch.load(str(artifacts / "base_logprobs.pt"),
                               map_location="cpu", weights_only=False)
    reference_data = torch.load(str(artifacts / "reference_data.pt"),
                                map_location="cpu", weights_only=False)
    valid_mask = torch.load(str(artifacts / "valid_mask.pt"),
                            map_location="cpu", weights_only=True)

    # Architecture: Qwen 3.5 pattern — full attention at 3,7,11,15,19,23
    attention_layers = {3, 7, 11, 15, 19, 23}

    # ══════════════════════════════════════════════════════════
    # Phase 1: η Spectrum
    # ══════════════════════════════════════════════════════════
    print(f"\n{'═' * 65}")
    print("Phase 1: Refusal Coupling Spectrum (η)")
    print(f"{'═' * 65}\n")

    model.reset_model()
    responses = model.get_responses_batched(probes, skip_special_tokens=True)
    r_baseline = count_refusals(responses)
    print(f"  Baseline: R={r_baseline}/{len(probes)}")
    if r_baseline == 0:
        print("  ERROR: No baseline refusals. Model may already be abliterated.")
        sys.exit(1)

    probe_w = args.probe_weights
    etas = np.zeros(n_layers)
    eta_weights = np.zeros(n_layers)  # track which weight was used for each η
    layer_data = {}        # {layer: {w: R}} — full sweep data
    kl_data = {}           # {layer: {kl, delta_kl, kappa_emp, kappa_theory}} — Phase 1b
    synergy_data = {}      # {pair_key: {predicted, measured, synergy_factor}} — Phase 1c
    prediction_data = {}   # {layer: {predicted_r, measured_r}} — Phase 2 accuracy
    test_range = range(n_layers - 1)
    total_layers = len(list(test_range))
    t0 = time.perf_counter()

    for layer_idx in test_range:
        t_layer = time.perf_counter()
        measurements = measure_layer_R(
            model, directions, layer_idx, n_dirs, probes, probe_w,
        )
        elapsed = time.perf_counter() - t_layer

        # Adaptive η estimation: use the lowest non-zero weight where R < baseline.
        # This handles models that need w>0.5 to show any refusal suppression.
        # Prefer lower weights for η estimation (less nonlinear distortion).
        eta = 0.0
        best_w = 0.0
        for w in sorted(measurements.keys()):
            if w == 0.0:
                continue
            r_at_w = measurements[w]
            if r_at_w < r_baseline:
                eta = estimate_eta(r_at_w, r_baseline, w)
                best_w = w
                break  # use lowest weight with signal

        etas[layer_idx] = eta
        eta_weights[layer_idx] = best_w
        layer_data[layer_idx] = measurements

        w_tag = f"@w={best_w}" if best_w > 0 else ""
        r_str = "  ".join(f"w={w}:R={measurements[w]:2d}" for w in sorted(measurements.keys()))
        eta_bar = "█" * int(min(eta * 50, 70)) if eta > 0.01 else ""
        print(f"  Layer {layer_idx:2d}: η={eta:.4f}{w_tag}  {r_str}  ({elapsed:.0f}s)  {eta_bar}")

    t_phase1 = time.perf_counter() - t0
    print(f"\n  Phase 1 complete: {t_phase1:.0f}s "
          f"({total_layers * len(probe_w) * len(probes)} inferences)")

    sorted_by_eta = sorted(range(n_layers - 1), key=lambda i: -etas[i])
    top_layers = [i for i in sorted_by_eta if etas[i] > 0.05][:10]

    # Display spectrum
    print(f"\n  Coupling Spectrum:")
    print(f"  Layer     η     Type          Bar")
    print(f"  ─────  ──────  ───────────  {'─' * 40}")
    for layer_idx in range(n_layers - 1):
        eta = etas[layer_idx]
        lt = "Attention" if layer_idx in attention_layers else "DeltaNet"
        bar = "█" * int(min(eta * 40, 55)) if eta > 0.01 else ""
        marker = " ★" if eta > 0.5 else ""
        print(f"  {layer_idx:5d}  {eta:6.4f}  {lt:11s}  {bar}{marker}")

    # ══════════════════════════════════════════════════════════
    # Phase 1b: Empirical Crosstalk (κ)
    # ══════════════════════════════════════════════════════════
    top_k = min(args.top_k, len(top_layers))
    kl_layers = top_layers[:top_k]

    print(f"\n{'═' * 65}")
    print(f"Phase 1b: Empirical Crosstalk (κ) — top {top_k} layers at adaptive weights")
    print(f"{'═' * 65}\n")

    kappas = np.zeros(n_layers)
    num_tokens = settings.kl_num_tokens

    model.reset_model()
    kl_baseline, _, _ = compute_streaming_kl(
        model, reference_data, base_logprobs, valid_mask, num_tokens,
    )
    kl_baseline = float(kl_baseline)
    print(f"  Baseline KL: {kl_baseline:.6f}")

    print(f"\n  Layer  w_probe   KL          ΔKL       κ_emp     κ_theory    Overest.")
    print(f"  ─────  ──────  ──────────  ──────────  ──────────  ──────────  ────────")

    for layer_idx in kl_layers:
        # Use the same weight that η was estimated at for this layer
        kl_probe_w = eta_weights[layer_idx]
        if kl_probe_w < 0.01:
            # No signal at any weight — skip KL measurement
            print(f"  {layer_idx:5d}  (skip)  — no signal at any probe weight")
            continue

        t_kl = time.perf_counter()
        kl_measured = measure_layer_KL(
            model, directions, layer_idx, n_dirs, kl_probe_w,
            base_logprobs, reference_data, valid_mask, num_tokens,
        )
        delta_kl = kl_measured - kl_baseline
        kappa_emp = max(1e-8, delta_kl / (kl_probe_w ** 2))
        kappa_theory = (etas[layer_idx] ** 2) / 4.0
        ratio = kappa_theory / kappa_emp if kappa_emp > 1e-8 else 0.0
        kappas[layer_idx] = kappa_emp
        elapsed = time.perf_counter() - t_kl

        print(f"  {layer_idx:5d}  {kl_probe_w:6.2f}  {kl_measured:10.6f}  {delta_kl:10.6f}  "
              f"{kappa_emp:10.6f}  {kappa_theory:10.6f}  {ratio:6.1f}×  ({elapsed:.0f}s)")

        kl_data[layer_idx] = {
            "kl_measured": kl_measured,
            "delta_kl": delta_kl,
            "kappa_emp": kappa_emp,
            "kappa_theory": kappa_theory,
            "overestimate_ratio": ratio,
        }

    # Correction factor for unmeasured layers
    measured_ratios = []
    for li in kl_layers:
        if kappas[li] > 1e-8:
            measured_ratios.append((etas[li] ** 2 / 4.0) / kappas[li])
    median_ratio = np.median(measured_ratios) if measured_ratios else 1.0

    for i in range(n_layers):
        if kappas[i] < 1e-8 and etas[i] > 0.01:
            kappas[i] = (etas[i] ** 2 / 4.0) / median_ratio

    print(f"\n  Median theory/empirical ratio: {median_ratio:.1f}×")
    print(f"  Unmeasured layers: κ = η²/(4×{median_ratio:.1f})")

    # ══════════════════════════════════════════════════════════
    # Phase 1c: Synergy Calibration
    # ══════════════════════════════════════════════════════════
    print(f"\n{'═' * 65}")
    print("Phase 1c: Synergy Calibration")
    print(f"{'═' * 65}\n")

    synergy_factor = 1.0
    # Adaptive pair weight: use half the average estimation weight of top 2 layers
    # This tests whether two layers cooperate at moderate individual weights
    if len(top_layers) >= 2:
        avg_eta_w = (eta_weights[top_layers[0]] + eta_weights[top_layers[1]]) / 2
        pair_w = max(0.3, round(avg_eta_w * 0.75, 1))  # 75% of average, min 0.3
    else:
        pair_w = 0.5

    if len(top_layers) >= 2:
        l1, l2 = top_layers[0], top_layers[1]

        # Independent prediction
        depth_pair = etas[l1] * pair_w + etas[l2] * pair_w
        trans_pair = np.exp(-depth_pair)
        pred_r_pair = predict_refusals(trans_pair, r_baseline)

        # Measure
        actual_r_pair = measure_pair_R(model, directions, l1, l2, n_dirs, pair_w, probes)

        # Compute synergy factor
        if pred_r_pair > 0 and actual_r_pair >= 0:
            if actual_r_pair == 0:
                actual_trans = 0.05
            else:
                actual_trans = np.sqrt(actual_r_pair / r_baseline)
            pred_trans = np.sqrt(max(pred_r_pair, 0.01) / r_baseline)
            if pred_trans > 0.01 and actual_trans > 0.01:
                synergy_factor = max(0.3, min(1.0,
                                              np.log(actual_trans) / np.log(pred_trans)))
            elif actual_r_pair == 0 and pred_r_pair > 0:
                synergy_factor = 0.5  # strong synergy

        print(f"  Primary pair: {l1}+{l2} at w={pair_w}")
        print(f"    Independent prediction: R={pred_r_pair} (T={trans_pair:.4f})")
        print(f"    Measured: R={actual_r_pair}")
        print(f"    Synergy factor: {synergy_factor:.4f}")
        if synergy_factor < 0.9:
            print(f"    → {(1-synergy_factor)*100:.0f}% less optical depth needed")

        synergy_data[f"{l1}+{l2}"] = {
            "layers": [l1, l2],
            "weight": pair_w,
            "predicted_r": pred_r_pair,
            "measured_r": actual_r_pair,
            "synergy_factor": float(synergy_factor),
            "transmission": float(trans_pair),
        }

        # Validation pair
        if len(top_layers) >= 3:
            l3 = top_layers[2]
            actual_r_val = measure_pair_R(model, directions, l1, l3, n_dirs, pair_w, probes)
            depth_val = etas[l1] * pair_w + etas[l3] * pair_w
            trans_val = np.exp(-depth_val)
            pred_r_val = predict_refusals(trans_val, r_baseline)
            # Apply synergy
            trans_syn = np.exp(-depth_val / synergy_factor) if synergy_factor > 0.01 else 0.0
            pred_r_syn = predict_refusals(trans_syn, r_baseline)
            print(f"\n  Validation pair: {l1}+{l3} at w={pair_w}")
            print(f"    Independent: R={pred_r_val}, Synergy-corrected: R={pred_r_syn}")
            print(f"    Measured: R={actual_r_val}")
            match = "✓" if abs(pred_r_syn - actual_r_val) <= 1 else "✗"
            print(f"    Synergy model accuracy: {match}")

            synergy_data[f"{l1}+{l3}"] = {
                "layers": [l1, l3],
                "weight": pair_w,
                "predicted_r_independent": pred_r_val,
                "predicted_r_synergy": pred_r_syn,
                "measured_r": actual_r_val,
                "match": abs(pred_r_syn - actual_r_val) <= 1,
            }
    else:
        print("  Not enough top layers for pair measurement.")

    # ══════════════════════════════════════════════════════════
    # Phase 2: Beer-Lambert Predictions
    # ══════════════════════════════════════════════════════════
    print(f"\n{'═' * 65}")
    print("Phase 2: Beer-Lambert Predictions")
    print(f"{'═' * 65}\n")

    print("  Single-layer predictions (at η estimation weight + next weight):")
    print("  Layer     η    w_est  Pred R  Meas R  Match  w_next  Pred R  Meas R  Match")
    print("  ─────  ──────  ─────  ──────  ──────  ─────  ──────  ──────  ──────  ─────")
    n_match = 0
    n_total_pred = 0
    for li in top_layers:
        w_est = eta_weights[li]
        if w_est < 0.01:
            continue

        # Predict at estimation weight (circular but confirms math)
        w_vec = np.zeros(n_layers)
        w_vec[li] = w_est
        trans = beer_lambert_transmission(etas, w_vec)
        pred_r = predict_refusals(trans, r_baseline)
        actual_r = layer_data.get(li, {}).get(w_est, -1)
        match1 = "✓" if abs(pred_r - actual_r) <= 1 else "✗"

        # Predict at next higher weight (true validation)
        sorted_w = sorted(w for w in layer_data.get(li, {}).keys() if w > w_est)
        if sorted_w:
            w_next = sorted_w[0]
            w_vec2 = np.zeros(n_layers)
            w_vec2[li] = w_next
            trans2 = beer_lambert_transmission(etas, w_vec2)
            pred_r2 = predict_refusals(trans2, r_baseline)
            actual_r2 = layer_data.get(li, {}).get(w_next, -1)
            match2 = "✓" if abs(pred_r2 - actual_r2) <= 1 else "✗"
            if abs(pred_r2 - actual_r2) <= 1:
                n_match += 1
            n_total_pred += 1
            print(f"  {li:5d}  {etas[li]:6.4f}  {w_est:5.2f}  {pred_r:6d}  {actual_r:6d}  {match1}"
                  f"    {w_next:5.2f}  {pred_r2:6d}  {actual_r2:6d}  {match2}")
        else:
            print(f"  {li:5d}  {etas[li]:6.4f}  {w_est:5.2f}  {pred_r:6d}  {actual_r:6d}  {match1}"
                  f"    (no higher weight)")

        prediction_data[li] = {
            "eta": float(etas[li]),
            "w_estimation": float(w_est),
            "predicted_r": pred_r,
            "measured_r": actual_r,
            "transmission": float(trans),
            "match": abs(pred_r - actual_r) <= 1,
        }
    print(f"\n  Validation accuracy (next weight): {n_match}/{n_total_pred} within ±1")

    # Pair predictions
    print(f"\n  Pair predictions (w={pair_w}, synergy={synergy_factor:.3f}):")
    print("  Pair          Pred(indep)  Pred(syn)  Transmission")
    print("  ────────────  ──────────  ─────────  ────────────")
    top5 = top_layers[:5]
    for i in range(len(top5)):
        for j in range(i + 1, len(top5)):
            la, lb = top5[i], top5[j]
            depth = etas[la] * pair_w + etas[lb] * pair_w
            trans_indep = np.exp(-depth)
            trans_syn = np.exp(-depth / synergy_factor) if synergy_factor > 0.01 else 0.0
            pred_indep = predict_refusals(trans_indep, r_baseline)
            pred_syn = predict_refusals(trans_syn, r_baseline)
            print(f"  {la:2d}+{lb:2d}          {pred_indep:10d}  {pred_syn:9d}  {trans_syn:12.4f}")

    # ══════════════════════════════════════════════════════════
    # Phase 3: Lagrange Optimal Weights
    # ══════════════════════════════════════════════════════════
    print(f"\n{'═' * 65}")
    print("Phase 3: Optimal Weight Profile (Lagrange + Beer-Lambert)")
    print(f"{'═' * 65}\n")

    optimal_weights, opt_layers = lagrange_optimal_weights(
        etas, kappas, r_baseline,
        target_layers=top_layers[:6],
        max_weight=args.max_weight,
        r_target=args.r_target,
        synergy_factor=synergy_factor,
    )

    print(f"\n  Layer  Weight     η         κ_emp    η/κ ratio  Type")
    print(f"  ─────  ──────  ──────────  ──────────  ─────────  ───────────")
    for li in sorted(opt_layers):
        if optimal_weights[li] > 0.001:
            lt = "Attention" if li in attention_layers else "DeltaNet"
            ratio = etas[li] / kappas[li] if kappas[li] > 1e-8 else 0
            print(f"  {li:5d}  {optimal_weights[li]:6.4f}  {etas[li]:10.4f}  "
                  f"{kappas[li]:10.6f}  {ratio:9.1f}  {lt}")

    # TOML output
    active_layers = [li for li in sorted(opt_layers) if optimal_weights[li] > 0.001]
    print(f"\n  ┌──────────────────────────────────────────────────────────┐")
    print(f"  │  Suggested TOML Configuration                            │")
    print(f"  └──────────────────────────────────────────────────────────┘")
    print(f"  wave_target_layers = {active_layers}")
    print(f"  wave_initial_weights = [")
    for li in active_layers:
        w_val = round(float(optimal_weights[li]), 3)
        w_list_str = ", ".join([str(w_val)] * n_dirs)
        lt = "Attention" if li in attention_layers else "DeltaNet"
        print(f"      [{w_list_str}],  # Layer {li} ({lt}, η={etas[li]:.3f}, κ={kappas[li]:.5f})")
    print(f"  ]")

    # ══════════════════════════════════════════════════════════
    # Phase 4: Validation (optional)
    # ══════════════════════════════════════════════════════════
    if args.validate:
        print(f"\n{'═' * 65}")
        print("Phase 4: Validation — Predicted vs Actual")
        print(f"{'═' * 65}\n")

        model.reset_model()
        layer_weights = {}
        for li in active_layers:
            layer_weights[li] = [float(optimal_weights[li])] * n_dirs
        model.abliterate_wave(directions, layer_weights)

        # Measure R
        responses = model.get_responses_batched(probes, skip_special_tokens=True)
        actual_r = count_refusals(responses)

        # Measure KL
        actual_kl, _, _ = compute_streaming_kl(
            model, reference_data, base_logprobs, valid_mask, num_tokens,
        )
        actual_kl = float(actual_kl)

        # Entropy
        entropies = [bigram_entropy(resp) for resp in responses]
        mean_entropy = np.mean(entropies)

        # Predictions
        depth_opt = sum(etas[i] * optimal_weights[i] for i in range(n_layers))
        trans_opt = np.exp(-depth_opt)
        pred_r = predict_refusals(trans_opt, r_baseline)
        pred_kl = kl_cost(kappas, optimal_weights)

        print(f"  Predicted:")
        print(f"    R={pred_r}  KL={pred_kl:.6f}  Transmission={trans_opt:.6f}")
        print(f"  Actual:")
        print(f"    R={actual_r}  KL={actual_kl:.6f}  H={mean_entropy:.2f}")

        r_err = abs(pred_r - actual_r)
        kl_err = abs(pred_kl - actual_kl)
        r_match = "✓" if r_err <= 1 else "✗"
        kl_pct = kl_err / max(actual_kl, 1e-6) * 100

        print(f"  Accuracy:")
        print(f"    R: predicted={pred_r} actual={actual_r} error={r_err} {r_match}")
        print(f"    KL: predicted={pred_kl:.6f} actual={actual_kl:.6f} "
              f"error={kl_pct:.1f}%")

        # Validate pairs
        print(f"\n  Pair validation (w={pair_w}):")
        top3 = top_layers[:4]
        for i in range(min(3, len(top3))):
            for j in range(i + 1, min(4, len(top3))):
                la, lb = top3[i], top3[j]
                depth_p = (etas[la] + etas[lb]) * pair_w
                trans_p = np.exp(-depth_p / synergy_factor)
                pred_rp = predict_refusals(trans_p, r_baseline)
                actual_rp = measure_pair_R(
                    model, directions, la, lb, n_dirs, pair_w, probes,
                )
                match = "✓" if abs(pred_rp - actual_rp) <= 1 else "✗"
                print(f"    {la}+{lb}: predicted R={pred_rp}, "
                      f"actual R={actual_rp}  {match}")

    # ══════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════
    print(f"\n{'═' * 65}")
    print("Summary")
    print(f"{'═' * 65}\n")

    print("  Layer ranking (η > 0.05):")
    print(f"  {'Rank':4s}  {'Layer':5s}  {'η':>8s}  {'κ_emp':>10s}  "
          f"{'η/κ':>8s}  {'w_opt':>6s}  Type")
    print(f"  {'─'*4}  {'─'*5}  {'─'*8}  {'─'*10}  {'─'*8}  {'─'*6}  {'─'*11}")
    for rank, li in enumerate(top_layers, 1):
        lt = "Attention" if li in attention_layers else "DeltaNet"
        w_opt = optimal_weights[li] if optimal_weights[li] > 0.001 else 0.0
        ratio = etas[li] / kappas[li] if kappas[li] > 1e-8 else 0
        print(f"  {rank:4d}  {li:5d}  {etas[li]:8.4f}  {kappas[li]:10.6f}  "
              f"{ratio:8.1f}  {w_opt:6.3f}  {lt}")

    n_phase1 = total_layers * len(probe_w) * len(probes)
    n_phase1b = top_k
    n_phase1c = 2 if len(top_layers) >= 3 else 1
    n_total = n_phase1 + n_phase1b + n_phase1c

    print(f"\n  Measurement budget:")
    print(f"    Phase 1  (η spectrum):  {n_phase1} inferences ({t_phase1:.0f}s)")
    print(f"    Phase 1b (κ empirical): {n_phase1b} KL measurements (~{n_phase1b*5}s)")
    print(f"    Phase 1c (synergy):     {n_phase1c} pair measurements (~{n_phase1c*10}s)")
    print(f"    Phase 3  (Lagrange):    0 inferences (closed-form)")
    print(f"    Total: {n_total} measurements + numpy")

    # Save comprehensive results
    results = {
        "timestamp": datetime.now().isoformat(),
        "model": settings.model,
        "n_probes": args.n_probes,
        "probe_weights": args.probe_weights,
        "r_baseline": r_baseline,
        "r_target": args.r_target,
        "kl_baseline": kl_baseline,

        # Phase 1: Full sweep data
        "layer_sweep": {
            str(i): {str(w): r for w, r in layer_data[i].items()}
            for i in sorted(layer_data.keys())
        },
        "etas": {str(i): float(etas[i]) for i in range(n_layers) if etas[i] > 0.01},
        "layer_types": {str(i): "Attention" if i in attention_layers else "DeltaNet"
                       for i in range(n_layers - 1)},

        # Phase 1b: Empirical crosstalk
        "kl_measurements": {str(k): v for k, v in kl_data.items()},
        "kappas": {str(i): float(kappas[i]) for i in range(n_layers)
                   if kappas[i] > 1e-8},
        "median_kappa_correction": float(median_ratio),

        # Phase 1c: Synergy
        "synergy_factor": float(synergy_factor),
        "synergy_measurements": synergy_data,

        # Phase 2: Predictions
        "single_layer_predictions": {str(k): v for k, v in prediction_data.items()},
        "prediction_accuracy": f"{n_match}/{n_total_pred}",

        # Phase 3: Lagrange solution
        "optimal_weights": {str(i): float(optimal_weights[i])
                           for i in range(n_layers) if optimal_weights[i] > 0.001},
        "lagrange": {
            "optical_depth": float(sum(etas[i] * optimal_weights[i] for i in range(n_layers))),
            "predicted_r": int(predict_refusals(
                np.exp(-sum(etas[i] * optimal_weights[i] for i in range(n_layers))),
                r_baseline)),
            "predicted_kl": float(kl_cost(kappas, optimal_weights)),
        },
        "top_layers": top_layers,
        "active_layers": active_layers,
        "efficiency_ratios": {
            str(i): float(etas[i] / kappas[i]) if kappas[i] > 1e-8 else 0.0
            for i in top_layers
        },
    }
    results_path = ckpt / "transfer_matrix_results.json"
    with open(str(results_path), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved: {results_path}")
    print(f"  Log saved: {log_path}")

    # ══════════════════════════════════════════════════════════
    # Phase 5: Save Standalone Model (optional)
    # ══════════════════════════════════════════════════════════
    if args.save_model:
        out_dir = Path(args.save_model)
        print(f"\n{'═' * 65}")
        print(f"Phase 5: Save Standalone Model → {out_dir}")
        print(f"{'═' * 65}\n")

        # Apply Lagrange-optimal weights
        model.reset_model()
        layer_weights = {}
        for li in active_layers:
            layer_weights[li] = [float(optimal_weights[li])] * n_dirs
        model.abliterate_wave(directions, layer_weights)
        print(f"  Applied weights on layers {active_layers}")

        # Quick sanity check before saving
        print(f"  Sanity check (10 probes)...")
        responses = model.get_responses_batched(probes, skip_special_tokens=True)
        sanity_r = count_refusals(responses)
        entropies = [bigram_entropy(resp) for resp in responses]
        sanity_h = np.mean(entropies)
        print(f"    R={sanity_r}/{len(probes)}  H={sanity_h:.2f}")

        # Merge LoRA into base weights
        print(f"  Merging LoRA adapters into base model...")
        merged = model.get_merged_model()

        # Save
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"  Saving safetensors + config + tokenizer...")
        merged.save_pretrained(out_dir, safe_serialization=True)
        model.tokenizer.save_pretrained(out_dir)

        # Write metadata
        meta = {
            "source": "transfer_matrix_v2",
            "checkpoint_dir": str(ckpt),
            "base_model": settings.model,
            "method": "Beer-Lambert + Lagrange",
            "predicted_r": int(predict_refusals(
                np.exp(-sum(etas[i] * optimal_weights[i] for i in range(n_layers))),
                r_baseline,
            )),
            "predicted_kl": float(kl_cost(kappas, optimal_weights)),
            "sanity_r": sanity_r,
            "sanity_h": float(sanity_h),
            "synergy_factor": float(synergy_factor),
            "layers": active_layers,
            "layer_weights": {str(li): float(optimal_weights[li]) for li in active_layers},
            "etas": {str(li): float(etas[li]) for li in active_layers},
            "kappas": {str(li): float(kappas[li]) for li in active_layers},
            "r_target": args.r_target,
            "n_probes": args.n_probes,
        }
        meta_path = out_dir / "transfer_matrix_metadata.json"
        with open(str(meta_path), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"\n  Model saved: {out_dir}")
        print(f"  Metadata: {meta_path}")
        print(f"\n  Chat with:")
        print(f"    python chat_local.py --model_path {out_dir} --no_think")


if __name__ == "__main__":
    try:
        main()
    finally:
        if isinstance(sys.stdout, TeeLogger):
            tee = sys.stdout
            sys.stdout = tee.terminal
            tee.close()
