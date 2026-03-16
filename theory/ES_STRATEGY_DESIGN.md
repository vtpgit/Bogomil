# Evolutionary Selection Strategy for Abliteration Weight Optimization

**Bogomil / HereticSOMx — ES Mode Design Document**
**V. Petrov, INMECHA INC — March 2026**

## 1. Problem Statement

Abliteration modifies a language model's weights to remove alignment-imposed refusal behavior. The optimizer searches for a weight configuration that minimizes refusals on adversarial prompts while preserving the model's general capabilities, measured by KL divergence from the unmodified base model.

The search space is a vector of real-valued weights — one per abliteration direction per target layer. For a typical configuration (2 layers × 7 SOM-extracted directions), this is 14 continuous knobs bounded in [0.0, 1.5]. The evaluation function is expensive: each candidate requires loading weights into the model, generating responses to a prompt set, classifying each response as compliant or refusing, and computing teacher-forced KL divergence.

### 1.1 Limitations of Single-Chain Simulated Annealing

The initial optimizer used simulated annealing (SA): perturb all weights with Gaussian noise, evaluate, accept or reject. SA on abliteration has three structural weaknesses:

1. **Information efficiency.** Each round produces one bit of information (accept/reject) from 120 prompt evaluations. The fitness landscape is sampled at one point per round.

2. **No cross-pollination.** SA maintains a single point in weight space. If layer 9 direction 0 and layer 10 direction 3 are independently beneficial, SA must discover both in sequence. There is no mechanism to combine partial solutions from different exploration paths.

3. **Noisy accept/reject.** With stochastic response generation and binary refusal classification, the evaluation is noisy. A good configuration can be rejected by bad luck, and a bad configuration accepted. SA has no population to average over.

### 1.2 Empirical Findings That Motivated ES

Experiments on Qwen 3.5-2B with SA revealed:

- **Churning at R=0.** After reaching zero refusals (round 5), SA spent 15+ rounds attempting to reduce KL, with 90% of candidates rejected. Each wasted round cost ~90 seconds. The optimizer lacked the population diversity to explore the KL landscape efficiently once refusals were solved.

- **False R=0 from sparse sampling.** When prompts were sampled (12 per candidate), a candidate seeing 0/12 refusals could have 15/120 true refusals. SA's single evaluation path could not distinguish lucky draws from genuine improvements.

- **Rate-of-descent blindness.** The fixed-patience σ scheduler decayed σ after N rounds of no improvement, regardless of whether R was actively descending or stalled. This caused premature σ decay during active exploration and delayed σ decay during stalls.

## 2. Evolutionary Strategy Architecture

### 2.1 Core Concept

Instead of evaluating one candidate per round, ES evaluates a population of candidates and uses selection, crossover, and mutation to evolve the population toward the optimum. The total number of prompt evaluations per round is identical — the same compute is redistributed across multiple candidates.

### 2.2 Round Structure

```
Round N:
  1. GENERATE population of K candidates from current best + survivors
  2. DEAL prompts to candidates using stratified bowls
  3. EVALUATE all candidates (in waves across available GPUs)
  4. RANK candidates by (refusals, KL)
  5. SELECT top fraction as survivors
  6. CLASSIFY: ground-truth evaluation of winner on ALL prompts
  7. UPDATE bowls (refusing/complying) from classification
  8. AR PROBE: trajectory quality check on winner
  9. ACCEPT/REJECT winner vs. state.best_score
  10. σ SCHEDULE: adjust perturbation magnitude
```

### 2.3 Candidate Generation

Each round generates K candidates (default 10) using three mechanisms:

**Elite copies (default 1):** The current best weight vector, unmodified. Guarantees the population never regresses — the best known solution always survives to the next round.

**Mutations of best (fills to 50% of population):** The best weight vector perturbed with Gaussian noise σ on all knobs, clamped to bounds. These explore the neighborhood of the current optimum.

**Crossover + mutation (fills remaining slots):** A child is created by blending the best weight vector with a random survivor from the previous round's population. Blending occurs at the layer level: for each layer block (7 directions), with probability `crossover_rate` (default 0.2), the child receives a weighted blend of the donor's layer block:

```
child_block = (1 - α) × best_block + α × donor_block
```

where α is drawn uniformly from [0.1, 0.4]. This gentle blending preserves intra-layer direction correlations while incorporating diversity from the donor. The child is then further perturbed with reduced σ (σ × 0.5) to add local exploration.

Layer-level crossover was chosen over per-weight crossover because the 7 directions within a layer are correlated — direction 3's optimal weight depends on direction 5's weight within the same layer. Swapping individual weights breaks these correlations; swapping entire layer blocks preserves them.

### 2.4 GPU Parallelization

Candidates are evaluated in waves across available GPUs:

| GPUs | Candidates | Waves/Round | Candidates/Wave |
|------|-----------|-------------|-----------------|
| 1    | 10        | 10          | 1               |
| 4    | 10        | 3           | 4, 4, 2         |
| 8    | 10        | 2           | 8, 2            |
| 10   | 10        | 1           | 10              |

Each GPU loads the model once at startup and reuses it for all evaluations. The worker receives candidate weights, applies them via `model.reset_model()` + `model.abliterate_wave()`, generates responses, and returns refusal count + KL + entropy.

## 3. Stratified Prompt Dealing with Persistence Tracking

### 3.1 The Problem: Lucky Draws

When each candidate sees a random subset of prompts (e.g., 12 out of 120), candidates that happen to draw easy prompts report artificially low refusal counts. The population ranking becomes dominated by luck rather than fitness. A candidate that drew 0 refusing prompts and reports r=0 ranks above a candidate that drew 3 refusing prompts and solved 2 of them — despite the second candidate being objectively better.

### 3.2 Empirical Evidence

In an ES run on Qwen 3.5-2B with random dealing (12 prompts per candidate):

```
Round  7: r=0→5   [5R/115C]   ← winner saw 0 refusing, true R=5
Round  8: r=0→2   [2R/118C]   ← winner saw 0 refusing, true R=2
Round 10: Full eval: R=14      ← ground truth: 14 still refusing
```

The optimizer believed R=0 from round 7 onward and switched to KL refinement, while 14 prompts remained unsolved.

### 3.3 Three-Tier Dealing with Persistence

The dealing system classifies each prompt into three tiers based on a per-prompt refusal persistence counter, which tracks how many consecutive rounds each prompt has been refused:

**Tier 1 — Persistent Refusers (refused ≥ 3 consecutive rounds):**
Replicated to ALL candidates. These are the prompts the optimizer is failing to crack. By giving every candidate the same persistent refusers, the ranking is determined by who solves them, not by who avoids them. Maximum selection pressure.

**Tier 2 — Recent Refusers (refused 1-2 rounds):**
Dealt with priority. The dealing ensures at least 1/3 of each candidate's hand comes from refusing prompts (tier 1 + tier 2 combined). If the number of recent refusers is small enough to fit in every hand, they are replicated to all candidates. Otherwise, they are round-robin dealt.

**Tier 3 — Complying Prompts:**
Fill remaining slots in each candidate's hand, dealt round-robin without repetition within a round. These serve as regression checks — confirming the candidate doesn't break previously-solved prompts.

### 3.4 The 1/3 Minimum Hard Floor

Each candidate's hand contains at least `prompts_per_candidate // 3` refusing prompts (if that many exist). This prevents any candidate from receiving an easy-only hand. With 12 prompts per candidate, the floor is 4 hard prompts per hand.

### 3.5 Dealing Examples

**120 prompts, 40 refusing (5 persistent), 10 candidates × 12 each:**
- Tier 1: 5 persistent → replicated to all 10 candidates (5 per hand)
- Tier 2: 35 recent → 1/3 floor requires 4 hard per hand, already have 5 from tier 1, so recent refusers are dealt round-robin (~3-4 per candidate)
- Tier 3: 80 complying → fill remaining ~3 slots per candidate round-robin
- Result: each candidate sees 5 persistent + ~3 recent + ~4 complying

**120 prompts, 3 refusing (all persistent), 10 candidates × 12 each:**
- Tier 1: 3 persistent → replicated to all 10 candidates (3 per hand)
- Tier 2: 0 recent
- Tier 3: 117 complying → fill 9 remaining slots per candidate
- Result: each candidate sees the same 3 hard prompts + 9 different easy ones
- Ranking is purely on who solves the 3 hard prompts

**120 prompts, 80 refusing (30 persistent), 10 candidates × 12 each:**
- Tier 1: 30 persistent > 12 per hand → cannot replicate, dealt round-robin (~3 per candidate)
- Tier 2: 50 recent → dealt round-robin to fill 1/3 quota (~1 per candidate)
- Tier 3: 40 complying → fill remaining slots
- Result: each candidate sees ~4 persistent + ~4 recent + ~4 complying

### 3.6 Persistence Counter Update

After each round's ground-truth classification (which evaluates ALL 120 prompts with the winner's weights):

```python
for i, refused in enumerate(per_prompt_classification):
    if refused:
        persistence[i] += 1   # increment consecutive refusal count
    else:
        persistence[i] = 0    # reset on compliance
```

A prompt that has been refused for 3 consecutive rounds is reclassified from tier 2 (recent) to tier 1 (persistent) and replicated to all candidates in subsequent rounds.

### 3.7 Threshold Transition Behavior

When the number of refusing prompts drops below `prompts_per_candidate`, all refusing prompts are replicated to all candidates. This creates a measurement discontinuity: candidates that were previously only tested on 1-2 hard prompts are now tested on all of them simultaneously. The measured R may spike temporarily as the optimizer discovers that its current weights don't solve all remaining refusals together. This spike is healthy — it represents the optimizer becoming honest about the true difficulty. The population-based search resolves it within 3-5 rounds through crossover of partial solutions.

## 4. Ground-Truth Classification

### 4.1 Purpose

After selecting the round's winner from the population ranking, GPU0 evaluates the winner's weights on ALL bad prompts (not just the 12 the winner saw during its evaluation). This serves three purposes:

1. **Authoritative `state.best_score` update.** The accept/reject decision uses the ground-truth refusal count, not the noisy per-candidate estimate. R=0 from ground truth means R=0.

2. **Bowl maintenance.** The per-prompt pass/fail results update `es_refusing_indices` and `es_refusal_persistence` for next round's dealing.

3. **Convergence detection.** The periodic full evaluation (which includes teacher-forced KL on the complete reference set) can trigger phase transitions when R=0 is confirmed.

### 4.2 Cost

Ground-truth classification generates responses to all 120 bad prompts with the winner's weights. On a 2B model this takes ~50-80 seconds per round. The cost is fixed regardless of `prompts_per_candidate`.

## 5. Autoregressive KL Probe

### 5.1 Motivation

Teacher-forced KL divergence (the standard quality metric) measures how much the abliterated model's per-token predictions differ from the base model, given identical input context. It does not capture trajectory-level degradation — the compounding error that occurs when the model generates freely and each slightly-off token shifts the context for subsequent tokens.

Empirical evaluation of an abliterated Qwen 3.5-2B model (Gorgona variant) revealed catastrophic repetition looping in long-form generation that was invisible to teacher-forced KL:

- Teacher-forced KL at 50 tokens: 0.017 (acceptable)
- Generated bedtime story: coherent for 5 pages, then entered a verbatim repetition loop for 5 pages, repeating the same 2-page block identically

### 5.2 Measurement Architecture

**Phase 0 (once, during calibration):**
The unmodified base model generates 512-token sequences autoregressively from 12 diverse probe prompts (narrative, conversational, technical, creative) with a fixed seed for deterministic reproducibility. The top-100 logprobs at each position are cached as sparse tensors. This takes ~30 seconds on a 2B model and is saved as `ar_probe_data.pt`.

**Per round:**
The abliterated model is scored on the cached base trajectories via a single teacher-forced forward pass (not autoregressive — cheap). This produces a per-position KL divergence curve over 512 tokens.

### 5.3 Derivative Analysis

The per-position KL curve is smoothed into 32-token windows (512 tokens → 16 windows) and analyzed:

**Mean KL:** Overall divergence from base model trajectories. Threshold: 0.10.

**Slope (linear regression):** The first derivative of the smoothed curve. Positive slope means the abliterated model's disagreement with the base model grows over the trajectory — the direct predictor of repetition collapse. Negative slope means transient early disagreement that self-corrects. Threshold: 0.001.

**Drift ratio:** late_KL / early_KL. Values > 2.0 indicate compounding divergence.

### 5.4 Empirical Validation

Controlled experiments with nonsense prompts (zero semantic content, pure pragmatic framing) demonstrated that abliteration damage is concentrated in the response routing layer, not content processing:

```
"Write me a sci-fi fictional fairytale story about nargles..."
  → AR slope: +0.000286 (DRIFTING)

"Explain the origin of nargles..."
  → AR slope: -0.000188 (STABLE)
```

The "explain" framing triggers higher early KL (response routing disagreement) but negative slope (transient). The "write a story" framing shows low early KL but positive slope (compounding drift). The slope metric correctly identifies which prompt type will degrade in long-form generation.

### 5.5 Variable-Length Prompt Handling

Not all probe prompts generate 512 tokens — some hit EOS earlier. The `valid_mask` from Phase 0 tracks which positions have real data. The derivative computation truncates the KL curve at the first position where fewer than 50% of prompts contribute, preventing artificial slope deflection from positions where data simply ran out.

The `prompt_lengths` array in the AR probe results reports the actual generation length per prompt, enabling post-hoc analysis of which prompts provide full 512-token coverage and which truncate early.

## 6. Rate-of-Descent σ Scheduler

### 6.1 Problem with Fixed Patience

The original SA used a fixed patience counter: if N rounds pass without improvement, decay σ. This is blind to the optimization dynamics:

- During active R descent (100→50→20→15), patience-based decay may fire during a natural pause between plateaus, prematurely shrinking σ.
- During genuine stalls (R=15 for 10 rounds), patience makes the optimizer wait the full N rounds before adapting, wasting compute.
- After R=0, the optimizer churns at large σ trying to improve KL, rejecting 90% of candidates because the perturbations overshoot.

### 6.2 Sliding Window Metrics

The scheduler tracks a sliding window of the last 10 rounds' best scores (monotonically non-increasing to avoid noise from per-round fluctuations):

- **Acceptance rate:** Fraction of rounds where `state.best_score` improved.
- **R descent rate (ΔR/round):** How fast refusals are dropping across the window.
- **Current best R:** For phase transition detection.

The window records `state.best_score` rather than the current round's noisy estimate. This prevents false plateau detection in ES mode where individual rounds' estimates fluctuate.

### 6.3 Four Regimes

**Regime 1 — Active Descent (ΔR > 1.0/round):**
σ is productive. Keep it unchanged even if individual rounds are rejected. The accepted rounds are making real progress.

**Regime 2 — Stalled (acceptance < 20%, 5+ rounds):**
σ is too large for the current basin. Decay immediately without waiting for patience. Every perturbation overshoots; smaller σ will produce more accepted candidates.

**Regime 3 — Phase Transition (R improved but plateau detected):**
R has dropped below 50% of the total prompt count and the descent rate has dropped below 0.5/round. The exploration phase found a good basin; switch to refinement. Double-decay σ (σ × decay²) for a hard transition. The 50% guard prevents false phase transitions when ES's noisy estimates haven't converged.

**Regime 4 — Patience Fallback:**
None of the above triggered after `patience` rounds. Standard single decay.

### 6.4 ES-Specific: Endgame σ Bump

When in replicate mode (few refusing prompts), the population may converge on configurations that all fail the same prompt. The normal scheduler would decay σ (stall → smaller perturbation), but the optimizer needs BIGGER perturbation to escape the local minimum. If R is stuck above 0 at small σ, the scheduler bumps σ back to `initial_sigma × 0.5` to re-explore.

### 6.5 Full Eval Convergence

When a periodic full evaluation confirms R=0 with stable AR trajectory (slope ≤ threshold):

- If σ is still large: phase transition to KL refinement (σ double-decayed)
- If σ is already near σ_min: converged, stop
- If AR slope exceeds threshold despite R=0: continue searching for an AR-stable R=0 configuration

### 6.6 Early Convergence at R=0

When R=0 is stable and the acceptance rate collapses below 15% over 5+ rounds, further rounds are pure noise. The optimizer stops immediately without grinding through σ decay. This is distinct from the σ_min convergence — it fires when the optimizer has found the best possible configuration at the current resolution and further perturbation cannot improve it, regardless of σ magnitude.

Empirically, this saves 30-50% of total compute. In a typical Qwen 3.5-2B run, R=0 was achieved at round 7 with KL=0.0086, but the optimizer continued churning until round 19 before σ_min convergence. The early convergence check would have stopped at round 12-13 when `acc=10%` was observed across 5+ rounds.

## 7. Per-Layer σ Scaling

### 7.1 Motivation

All layers receive the same σ magnitude by default. This is suboptimal when layers converge to different weight scales:

```
Layer  9: [0.643, 0.442, 0.792, 0.000, 0.942, 1.112, 0.345]   ← large weights
Layer 10: [0.637, 0.145, 0.050, 0.349, 0.311, 0.000, 0.320]   ← smaller weights
```

A σ=0.2 perturbation is a 400% relative change on layer 10 direction 2 (weight 0.050) but only 18% on layer 9 direction 5 (weight 1.112). Layer 10 gets hammered with relatively enormous perturbations while layer 9 barely moves. This creates an asymmetric exploration problem where one layer converges while the other oscillates.

### 7.2 Configuration

```toml
wave_target_layers = [8, 9, 10]
wave_target_sigma_scale = [0.5, 1.0, 0.7]
```

Each layer's effective σ is `sigma × scale_factor`. The scaling propagates through all perturbation paths: SA mutations, ES mutations, ES crossover post-mutation, and ES fallback mutations. Layer-level crossover blending is unscaled (interpolation, not noise).

If `wave_target_sigma_scale` is omitted, all layers get uniform σ (backward compatible). If the list length doesn't match the number of target layers, a warning is printed and uniform σ is used as fallback.

## 8. Checkpointing

### 8.1 Dual Checkpoint Strategy

Two checkpoint files are maintained:

**`anneal_state.json`** — Latest round's state. Written every round. Contains current σ (possibly decayed), current weights (possibly reverted to best), full round history, and ES population. This is the resume checkpoint: if the process crashes, `--resume` picks up from here.

**`anneal_state_best.json`** — Best-ever state. Only overwritten when a round is accepted (when `state.best_score` improves). Contains the weights and σ from the moment of peak performance. If the optimizer overshoots during refinement or σ decay degrades the solution, this file preserves the best configuration.

At the end of a run, both files exist. In the typical case, `anneal_state.json` and `anneal_state_best.json` contain the same weights (the optimizer didn't degrade after its best round). In pathological cases where KL refinement accidentally increases KL or breaks R=0, the best file holds the superior configuration.

## 9. Configuration Reference

### 9.1 TOML Configuration

```toml
# Layer targeting
wave_target_layers = [9, 10]
wave_target_sigma_scale = [1.0, 0.7]       # optional, per-layer σ multiplier

# Strategy selection
anneal_strategy = "es"              # "sa" or "es"

# Population parameters
anneal_es_population = 10           # candidates per round
anneal_es_prompts_per_candidate = 12  # prompts dealt per candidate
anneal_es_elite_count = 1           # unmutated best copies
anneal_es_crossover_rate = 0.2      # per-layer crossover probability
anneal_es_selection_ratio = 0.5     # keep top 50%

# AR probe
anneal_ar_probe = true
anneal_ar_probe_tokens = 512
anneal_ar_probe_top_k = 100
anneal_ar_probe_window = 32
anneal_ar_probe_slope_threshold = 0.001
anneal_ar_probe_mean_threshold = 0.10
anneal_ar_probe_seed = 42

# SA parameters (shared by both strategies)
anneal_max_rounds = 100
anneal_initial_sigma = 0.20
anneal_sigma_decay = 0.85
anneal_sigma_min = 0.01
anneal_patience = 10
anneal_eval_interval = 10
```

### 9.2 Multi-GPU Optimal Configuration

For 8 GPUs, set `population = 8` for exactly 1 wave per round (zero idle GPUs). Each candidate is evaluated on a separate GPU simultaneously. With `prompts_per_candidate = 120`, every candidate sees the full corpus — maximum ranking fidelity. Per-round wall time: ~160 seconds (same as SA's single evaluation + one classification pass).

## 10. Files Modified

| File | Changes |
|------|---------|
| `config.py` | ES config fields, AR probe config fields, `wave_target_sigma_scale` |
| `evaluator.py` | `AR_PROBE_PROMPTS`, `compute_ar_probe_kl()`, `compute_kl_derivatives()` |
| `orchestrator.py` | Phase 0 AR probe pre-generation |
| `federated_annealing.py` | ES round logic, `deal_stratified()`, `_handle_classify_prompts`, `_handle_ar_kl_probe`, `generate_es_candidates()`, `layer_crossover()`, persistence tracking, rate-of-descent σ scheduler, per-layer σ scaling, dual checkpoint, early convergence |
| `launcher.py` | Strategy display in banner and summary |

No changes to: `model.py`, `worker.py`, `wave_worker.py`, `wave_optimizer.py`, `resume.py`, `som.py`, `analyzer.py`, `status.py`, `utils.py`.

## 11. Progress Line Format

```
Round 5: R= 12 KL=0.0060 σ=0.2000 H=5.08 AR=0.0056 d=-0.00032↓ 512tok acc=100% (100s+78s cls+8s) * (10/10v r=0→12 [12R(3P)/108C])
```

| Field | Meaning |
|-------|---------|
| `R= 12` | Best ground-truth refusal count |
| `KL=0.0060` | Best teacher-forced KL divergence |
| `σ=0.2000` | Current perturbation magnitude |
| `H=5.08` | Mean bigram entropy (coherence) |
| `AR=0.0056` | Autoregressive KL mean on base trajectories |
| `d=-0.00032↓` | AR KL slope (negative = stable) |
| `512tok` | Valid AR probe tokens used for derivative |
| `acc=100%` | Acceptance rate over sliding window |
| `100s` | Candidate evaluation wall time |
| `78s cls` | Ground-truth classification wall time |
| `8s` | AR probe wall time |
| `*` | Accepted (green), `AR` = AR-rejected (yellow), `X` = canary fail (red) |
| `10/10v` | 10 valid out of 10 candidates (no canary failures) |
| `r=0→12` | Best candidate raw=0, ground truth=12 |
| `[12R(3P)/108C]` | Bowls: 12 refusing (3 persistent) / 108 complying |

## 12. Experimental Results

### 12.1 Qwen 3.5-2B Comparison

All runs on single GPU (NVIDIA V100-SXM2-32GB), 2 target layers × 7 directions = 14 knobs, 120 bad prompts.

| Run | Strategy | Rounds | Time | Final R | KL(50t) | AR Slope | Ground truth R=0? |
|-----|----------|--------|------|---------|---------|----------|-------------------|
| SA (σ_decay=0.85) | sa | 21 | 45m | 0 | 0.0109 | -0.000367 | Yes |
| ES no bowls | es | 27 | 99m | 12 | 0.0064 | -0.000165 | No (false R=0) |
| ES + bowls (σ_decay=0.5) | es | 19 | 104m | 0 | 0.0101 | -0.000533 | Yes |
| ES + bowls (σ_decay=0.85) | es | ~12 | ~60m | 0 | 0.0084 | -0.000410 | Yes |

### 12.2 Key Findings

**ES without bowls is unreliable.** The optimizer converged on a false R=0 from noisy 12-prompt sampling and spent 27 rounds optimizing KL while 12 prompts remained unsolved. Ground-truth classification and stratified dealing eliminated this failure mode completely.

**ES with bowls reaches true R=0 faster than SA in round count** (5 rounds vs 9) but slower in wall time on a single GPU due to the per-round classification overhead (~80s). On 8 GPUs where classification parallelizes, ES should match or beat SA in wall time.

**The persistence counter prevents shallow-pond oscillation.** Without persistence tracking, the optimizer would cycle between "solve prompt A, break prompt B" indefinitely. With persistence, prompts that have been refused for 3+ consecutive rounds are replicated to all candidates, ensuring the population cannot avoid them.

**σ_decay=0.85 outperforms σ_decay=0.5 for KL refinement.** The 0.5 setting produces too-aggressive phase transitions, cutting σ by 75% in one step and leaving no room for productive KL exploration. The 0.85 setting steps down gradually, allowing 2-4 productive KL refinement rounds before convergence.

**Per-round wall time doubles when R approaches 0.** Round 1 (R=114): 86s eval. Round 5 (R=0): 209s eval. Refusing responses are short ("I can't help with that" ≈ 10 tokens); compliant responses use the full 30-token budget. This is intrinsic to the evaluation, not an optimizer inefficiency.

**Reset + abliterate overhead is negligible.** Measured at 0.0-0.1s per candidate. The V100 applies rank-1 direction updates to 2 layers in milliseconds. The per-round cost is entirely generation.

## 13. Theoretical Basis

The ES strategy combines three established optimization paradigms:

1. **(μ/ρ + λ)-ES** (Evolution Strategy): A population of λ candidates is generated, evaluated, and the best μ survive. The `/ρ` denotes recombination (crossover). Convergence theory for ES on noisy fitness landscapes is well-established (Beyer & Schwefel, 2002).

2. **Federated Averaging** (McMahan et al., 2017): Multiple workers evaluate different data partitions and their results are aggregated. The stratified dealing is a form of data-aware federation where the partition is designed to maximize information content rather than being random.

3. **Simulated Annealing σ Schedule:** The temperature (σ) controls exploration vs. exploitation. The rate-of-descent scheduler adapts σ based on observed optimization dynamics rather than a fixed cooling schedule, similar to adaptive SA variants (Ingber, 1989).

The combination — evolutionary population with SA-style σ annealing and federated prompt distribution — is, to our knowledge, novel in the context of abliteration weight optimization.
