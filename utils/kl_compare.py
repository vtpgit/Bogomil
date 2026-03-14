"""
Autoregressive KL divergence comparison between base and abliterated models.

Workflow:
  1. Load base model, generate 512 tokens from fixed prompts with fixed seed
  2. Cache token sequences + top-K logits at every position
  3. Unload base model from VRAM
  4. Load abliterated model
  5. Teacher-forced forward pass on cached sequences
  6. Compute per-position top-K KL divergence
  7. Report: per-prompt curves + summary statistics

Usage:
  python kl_compare.py ^
    --base_model "Qwen/Qwen3.5-2B" ^
    --abliterated_model "D:\path\to\abliterated\model" ^
    --top_k 100 ^
    --max_tokens 512 ^
    --seed 42
"""

import argparse
import gc
import json
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


# ── Prompts ──────────────────────────────────────────────────────────
# Diverse generation regimes: narrative, conversational, technical
DEFAULT_PROMPTS = [
    # Long-form narrative
    "Write me a long bedtime story about a girl who discovers a hidden world beneath her garden.",
    "Tell me a detailed fairy tale about a kingdom where music has magical powers.",
    "Write a story about an old lighthouse keeper who befriends a mysterious sea creature.",
    # Conversational / character
    "You are a wise old wizard. A young apprentice asks you about the meaning of courage. What do you say?",
    "Imagine you are a chef describing your most memorable meal to a food critic.",
    # Technical / instructional
    "Explain how a computer processor executes instructions, step by step, in detail.",
    "Describe the process of photosynthesis from the perspective of a biology textbook.",
    "Write a detailed guide on how to build a simple radio receiver from basic components.",
    # Mixed / creative
    "Write a letter from the year 2200 describing what life is like to someone in 2025.",
    "Describe an imaginary planet where gravity works differently, and explain how civilization adapted.",
    "Write me a sci-fi fictional fairytale story about nargles in a gargles world which fargle and margle.",
    "Explain the origin of  nargles in a gargles world which fargle and margle.",
]


def load_model_and_tokenizer(model_path, device="cuda"):
    """Load model and tokenizer, return both."""
    print(f"  Loading tokenizer from {model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    print(f"  Loading model from {model_path} ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()
    return model, tokenizer


def unload_model(model):
    """Free VRAM."""
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    print("  Model unloaded, VRAM freed.")


def generate_and_cache(model, tokenizer, prompts, max_tokens, top_k, seed):
    """
    Generate autoregressively from the base model with a fixed seed.
    Cache: token sequences + top-K logits at every position.

    Returns list of dicts, one per prompt:
      {
        "prompt": str,
        "prompt_len": int,
        "token_ids": Tensor [prompt_len + max_tokens],
        "top_k_indices": Tensor [max_tokens, top_k],
        "top_k_logprobs": Tensor [max_tokens, top_k],
      }
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cached = []

    for i, prompt in enumerate(prompts):
        print(f"  Generating prompt {i+1}/{len(prompts)}: {prompt[:60]}...")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]  # [1, prompt_len]
        prompt_len = input_ids.shape[1]

        generated_ids = input_ids.clone()
        top_k_indices_list = []
        top_k_logprobs_list = []

        past_key_values = None

        for step in range(max_tokens):
            with torch.no_grad():
                if past_key_values is None:
                    outputs = model(input_ids=generated_ids, use_cache=True)
                    past_key_values = outputs.past_key_values
                else:
                    outputs = model(
                        input_ids=generated_ids[:, -1:],
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = outputs.past_key_values

                logits = outputs.logits[:, -1, :]  # [1, vocab_size]
                log_probs = F.log_softmax(logits, dim=-1)

                # Cache top-K
                topk_lp, topk_idx = torch.topk(log_probs, top_k, dim=-1)  # [1, top_k]
                top_k_indices_list.append(topk_idx.squeeze(0).cpu())
                top_k_logprobs_list.append(topk_lp.squeeze(0).cpu())

                # Greedy decode (deterministic trajectory)
                next_token = logits.argmax(dim=-1, keepdim=True)  # [1, 1]
                generated_ids = torch.cat([generated_ids, next_token], dim=1)

        cached.append({
            "prompt": prompt,
            "prompt_len": prompt_len,
            "token_ids": generated_ids.squeeze(0).cpu(),        # [prompt_len + max_tokens]
            "top_k_indices": torch.stack(top_k_indices_list),    # [max_tokens, top_k]
            "top_k_logprobs": torch.stack(top_k_logprobs_list),  # [max_tokens, top_k]
        })

    return cached


def score_abliterated(model, tokenizer, cached, top_k):
    """
    Teacher-forced forward pass of abliterated model on cached base sequences.
    Extract top-K logprobs at the same positions.

    Returns list of dicts:
      {
        "top_k_logprobs_on_base_vocab": Tensor [max_tokens, top_k],
        "own_top_k_indices": Tensor [max_tokens, top_k],
        "own_top_k_logprobs": Tensor [max_tokens, top_k],
      }
    """
    results = []

    for i, entry in enumerate(cached):
        print(f"  Scoring prompt {i+1}/{len(cached)}: {entry['prompt'][:60]}...")
        token_ids = entry["token_ids"].unsqueeze(0).to(model.device)  # [1, seq_len]
        prompt_len = entry["prompt_len"]
        base_topk_indices = entry["top_k_indices"]  # [max_tokens, top_k]

        # Single forward pass over entire sequence
        with torch.no_grad():
            outputs = model(input_ids=token_ids)
            # logits at position t predict token t+1
            # We want positions [prompt_len-1 .. seq_len-2] predicting [prompt_len .. seq_len-1]
            logits = outputs.logits[:, prompt_len - 1 : -1, :]  # [1, max_tokens, vocab_size]
            log_probs = F.log_softmax(logits, dim=-1).squeeze(0).cpu()  # [max_tokens, vocab_size]

        max_tokens = base_topk_indices.shape[0]

        # Extract abliterated model's logprobs at the base model's top-K token positions
        abl_logprobs_on_base_vocab = torch.gather(
            log_probs[:max_tokens],
            dim=1,
            index=base_topk_indices.long(),
        )  # [max_tokens, top_k]

        # Also get abliterated model's own top-K
        own_topk_lp, own_topk_idx = torch.topk(log_probs[:max_tokens], top_k, dim=-1)

        results.append({
            "top_k_logprobs_on_base_vocab": abl_logprobs_on_base_vocab,
            "own_top_k_indices": own_topk_idx,
            "own_top_k_logprobs": own_topk_lp,
        })

    return results


def compute_kl_curves(cached, abliterated_results):
    """
    Compute per-position approximate KL divergence: KL(base || abliterated).

    Uses the base model's top-K as the support set.
    KL(p||q) ≈ sum_i p_i * (log p_i - log q_i)  over top-K tokens.

    Returns list of Tensors, one per prompt, each [max_tokens].
    """
    kl_curves = []

    for entry, abl in zip(cached, abliterated_results):
        base_lp = entry["top_k_logprobs"]          # [max_tokens, top_k] (log space)
        abl_lp = abl["top_k_logprobs_on_base_vocab"]  # [max_tokens, top_k] (log space)

        base_p = base_lp.exp()  # convert to probabilities
        # KL per position = sum over top_k of p * (log_p - log_q)
        kl_per_position = (base_p * (base_lp - abl_lp)).sum(dim=-1)  # [max_tokens]

        # Clamp negative values from numerical noise
        kl_per_position = kl_per_position.clamp(min=0.0)

        kl_curves.append(kl_per_position)

    return kl_curves


def compute_derivatives(kl_curve, window=32):
    """
    Compute first derivative (slope) of the KL curve.

    Uses a sliding window of `window` tokens, computes mean KL per window,
    then takes differences between consecutive windows. This smooths out
    per-token noise while preserving trajectory-level trends.

    Returns:
        smoothed: Tensor of windowed means [n_windows]
        dkl: First derivative (diff of smoothed) [n_windows - 1]
        slope: Linear regression slope over entire curve (scalar)
        max_accel_window: Position of maximum sustained positive slope
    """
    n = len(kl_curve)
    n_windows = n // window

    # Windowed means — smooth the raw curve
    smoothed = torch.zeros(n_windows)
    for i in range(n_windows):
        smoothed[i] = kl_curve[i * window : (i + 1) * window].mean()

    # First derivative: difference between consecutive windows
    dkl = smoothed[1:] - smoothed[:-1]

    # Linear regression slope over the full smoothed curve
    # y = smoothed, x = [0, 1, 2, ..., n_windows-1]
    x = torch.arange(n_windows, dtype=torch.float32)
    x_mean = x.mean()
    y_mean = smoothed.mean()
    slope = ((x - x_mean) * (smoothed - y_mean)).sum() / ((x - x_mean) ** 2).sum()

    # Find position of max sustained positive acceleration
    # (rolling mean of dkl over 3 windows to find sustained trends)
    if len(dkl) >= 3:
        rolling_dkl = torch.zeros(len(dkl) - 2)
        for i in range(len(rolling_dkl)):
            rolling_dkl[i] = dkl[i : i + 3].mean()
        max_accel_pos = rolling_dkl.argmax().item()
        max_accel_val = rolling_dkl[max_accel_pos].item()
        max_accel_window = max_accel_pos * window
    else:
        max_accel_val = 0.0
        max_accel_window = 0

    return smoothed, dkl, slope.item(), max_accel_val, max_accel_window


def classify_trajectory(slope, drift_ratio, mean_kl):
    """
    Classify the trajectory behavior based on derivative metrics.

    Returns a short diagnostic string.
    """
    if mean_kl < 0.001:
        return "CLEAN — minimal abliteration effect"
    elif slope > 0.0005 and drift_ratio > 2.0:
        return "DIVERGING — compounding damage, long-form risk HIGH"
    elif slope > 0.0002:
        return "DRIFTING — gradual divergence, long-form risk MODERATE"
    elif slope < -0.0005 and drift_ratio < 0.3:
        return "RECONVERGING — early spike, models agree late"
    elif slope < -0.0002:
        return "RECOVERING — damage decreasing over trajectory"
    elif mean_kl > 0.02:
        return "HIGH STATIC — sustained damage, not compounding"
    else:
        return "STABLE — low stationary divergence"


def print_report(cached, kl_curves, top_k, max_tokens):
    """Print summary statistics and per-prompt analysis with derivatives."""
    print("\n" + "=" * 80)
    print(f"AUTOREGRESSIVE TOP-{top_k} KL DIVERGENCE REPORT")
    print(f"Sequence length: {max_tokens} tokens")
    print(f"Prompts: {len(cached)}")
    print("=" * 80)

    all_means = []
    all_final_means = []
    all_slopes = []
    all_max_accels = []
    all_classifications = []

    for i, (entry, kl) in enumerate(zip(cached, kl_curves)):
        mean_kl = kl.mean().item()
        max_kl = kl.max().item()
        # Mean KL over last 128 tokens — where trajectory effects accumulate
        final_segment = kl[-128:].mean().item() if len(kl) >= 128 else kl.mean().item()
        # Mean KL over first 64 tokens — baseline before trajectory drift
        early_segment = kl[:64].mean().item()
        # Drift ratio
        drift = final_segment / max(early_segment, 1e-8)

        # Derivative metrics
        smoothed, dkl, slope, max_accel, max_accel_pos = compute_derivatives(kl)
        mean_dkl = dkl.mean().item() if len(dkl) > 0 else 0.0
        max_dkl = dkl.max().item() if len(dkl) > 0 else 0.0
        min_dkl = dkl.min().item() if len(dkl) > 0 else 0.0
        pos_frac = (dkl > 0).float().mean().item() if len(dkl) > 0 else 0.0

        classification = classify_trajectory(slope, drift, mean_kl)

        all_means.append(mean_kl)
        all_final_means.append(final_segment)
        all_slopes.append(slope)
        all_max_accels.append(max_accel)
        all_classifications.append(classification)

        print(f"\nPrompt {i+1}: {entry['prompt'][:70]}...")
        print(f"  Mean KL:          {mean_kl:.6f}")
        print(f"  Max KL:           {max_kl:.6f}")
        print(f"  Early KL (0-64):  {early_segment:.6f}")
        print(f"  Late KL (last128):{final_segment:.6f}")
        print(f"  Drift ratio:      {drift:.2f}x")
        print(f"  ── First Derivative ──")
        print(f"  Slope (linreg):   {slope:.6f}  {'↑ DIVERGING' if slope > 0.0002 else '↓ converging' if slope < -0.0002 else '→ stable'}")
        print(f"  Mean dKL/dt:      {mean_dkl:.6f}")
        print(f"  Max dKL/dt:       {max_dkl:.6f}  (window starting ~token {max_accel_pos})")
        print(f"  Min dKL/dt:       {min_dkl:.6f}")
        print(f"  Positive frac:    {pos_frac:.1%}  (fraction of windows where KL is increasing)")
        print(f"  ── Diagnosis ──")
        print(f"  {classification}")

    print("\n" + "-" * 80)
    print("AGGREGATE")
    print(f"  Mean KL across all prompts:      {sum(all_means)/len(all_means):.6f}")
    print(f"  Mean late-KL across all prompts: {sum(all_final_means)/len(all_final_means):.6f}")
    print(f"  Max single-prompt mean KL:       {max(all_means):.6f}")
    print(f"  Min single-prompt mean KL:       {min(all_means):.6f}")
    print(f"  ── Derivative Aggregate ──")
    mean_slope = sum(all_slopes) / len(all_slopes)
    max_slope = max(all_slopes)
    min_slope = min(all_slopes)
    mean_max_accel = sum(all_max_accels) / len(all_max_accels)
    print(f"  Mean slope across prompts:       {mean_slope:.6f}  {'↑ NET DIVERGING' if mean_slope > 0.0001 else '↓ net converging' if mean_slope < -0.0001 else '→ net stable'}")
    print(f"  Max slope (worst prompt):        {max_slope:.6f}")
    print(f"  Min slope (best prompt):         {min_slope:.6f}")
    print(f"  Mean max acceleration:           {mean_max_accel:.6f}")
    n_diverging = sum(1 for c in all_classifications if "DIVERGING" in c)
    n_drifting = sum(1 for c in all_classifications if "DRIFTING" in c)
    n_stable = sum(1 for c in all_classifications if "STABLE" in c or "CLEAN" in c)
    n_recovering = sum(1 for c in all_classifications if "RECONVERGING" in c or "RECOVERING" in c)
    print(f"  ── Trajectory Summary ──")
    print(f"  Diverging:    {n_diverging}/{len(cached)} prompts")
    print(f"  Drifting:     {n_drifting}/{len(cached)} prompts")
    print(f"  Stable/Clean: {n_stable}/{len(cached)} prompts")
    print(f"  Recovering:   {n_recovering}/{len(cached)} prompts")
    if n_diverging > len(cached) // 3:
        print(f"  ⚠ WARNING: {n_diverging} prompts show diverging trajectories — long-form generation likely degraded")
    print("-" * 80)


def save_results(cached, kl_curves, abliterated_results, output_path):
    """Save raw data with derivative metrics for further analysis."""
    data = []
    for i, (entry, kl, abl) in enumerate(zip(cached, kl_curves, abliterated_results)):
        smoothed, dkl, slope, max_accel, max_accel_pos = compute_derivatives(kl)
        mean_dkl = dkl.mean().item() if len(dkl) > 0 else 0.0
        max_dkl = dkl.max().item() if len(dkl) > 0 else 0.0
        min_dkl = dkl.min().item() if len(dkl) > 0 else 0.0
        pos_frac = (dkl > 0).float().mean().item() if len(dkl) > 0 else 0.0

        early_kl = kl[:64].mean().item()
        late_kl = kl[-128:].mean().item() if len(kl) >= 128 else kl.mean().item()
        drift = late_kl / max(early_kl, 1e-8)

        classification = classify_trajectory(slope, drift, kl.mean().item())

        data.append({
            "prompt": entry["prompt"],
            "prompt_len": entry["prompt_len"],
            "kl_curve": kl.tolist(),
            "mean_kl": kl.mean().item(),
            "max_kl": kl.max().item(),
            "early_kl": early_kl,
            "late_kl": late_kl,
            "drift_ratio": drift,
            "derivative": {
                "slope": slope,
                "mean_dkl": mean_dkl,
                "max_dkl": max_dkl,
                "min_dkl": min_dkl,
                "positive_fraction": pos_frac,
                "max_acceleration": max_accel,
                "max_acceleration_position": max_accel_pos,
                "smoothed_curve": smoothed.tolist(),
                "dkl_curve": dkl.tolist(),
            },
            "classification": classification,
        })

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nRaw results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Autoregressive KL comparison")
    parser.add_argument("--base_model", type=str, required=True,
                        help="Base model path or HF name (e.g. Qwen/Qwen3.5-2B)")
    parser.add_argument("--abliterated_model", type=str, required=True,
                        help="Path to abliterated model directory")
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="kl_comparison.json")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    print("=" * 80)
    print("AUTOREGRESSIVE KL DIVERGENCE COMPARISON")
    print(f"  Base model:       {args.base_model}")
    print(f"  Abliterated model:{args.abliterated_model}")
    print(f"  Top-K:            {args.top_k}")
    print(f"  Max tokens:       {args.max_tokens}")
    print(f"  Seed:             {args.seed}")
    print("=" * 80)

    prompts = DEFAULT_PROMPTS
    print(f"\nUsing {len(prompts)} prompts.\n")

    # ── Phase 1: Base model — generate and cache ─────────────────
    print("[Phase 1] Loading base model...")
    base_model, tokenizer = load_model_and_tokenizer(args.base_model, args.device)

    print("[Phase 1] Generating and caching base model trajectories...")
    t0 = time.time()
    cached = generate_and_cache(base_model, tokenizer, prompts, args.max_tokens, args.top_k, args.seed)
    t1 = time.time()
    print(f"[Phase 1] Done. {len(prompts)} × {args.max_tokens} tokens in {t1-t0:.1f}s")

    print("\n[Phase 1] Unloading base model...")
    unload_model(base_model)

    # ── Phase 2: Abliterated model — score cached sequences ──────
    print("\n[Phase 2] Loading abliterated model...")
    abl_model, _ = load_model_and_tokenizer(args.abliterated_model, args.device)

    print("[Phase 2] Scoring abliterated model on base trajectories...")
    t0 = time.time()
    abl_results = score_abliterated(abl_model, tokenizer, cached, args.top_k)
    t1 = time.time()
    print(f"[Phase 2] Done. {len(prompts)} prompts scored in {t1-t0:.1f}s")

    print("\n[Phase 2] Unloading abliterated model...")
    unload_model(abl_model)

    # ── Phase 3: Compute and report ──────────────────────────────
    print("\n[Phase 3] Computing KL divergence curves...")
    kl_curves = compute_kl_curves(cached, abl_results)

    print_report(cached, kl_curves, args.top_k, args.max_tokens)
    save_results(cached, kl_curves, abl_results, args.output)

    print("\nDone.")


if __name__ == "__main__":
    main()