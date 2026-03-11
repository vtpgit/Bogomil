# Bogomil

**Cryptographic RLHF Alignment Analysis and Abliteration Research Framework**

# Bogomil: Adaptive Differential Cryptanalysis of RLHF Alignment

---

> *"Человѣ́къ соста́вленъ є҆́сть ѿ пло́ти, ꙗ҆́же є҆́сть сме́ртна, и҆ ѿ дꙋшѝ, ꙗ҆́же є҆́сть дꙋ́хъ па́дшихъ а҆гг҃лъ."* По́пъ Бг҃омі́лъ

---

> *Akgnowledgements: This is a hard fork of the heretic by p-e-w and kabachuha's som contribution (pre-gub-fixes). I hereby thank them for the hard work and effort in democratizing information. This was intended as a wekend project but it then took me foll two weeks to get it to this stage. Such is life.*
>  The Author

---

> *I'm not a native speaker and dyslexyc and probably borderline retarded so i used generative ai to polish my English work and paper and if that bothers you go fuck yourself and for those who care only about research and theory and science and results you are welcome.*
>  The Author

---

This system uses [Heretic](https://github.com/p-e-w/heretic) as a skeleton — model loading, LoRA adapter plumbing, Optuna optimization loop, generation infrastructure — and the multi-directional SOM refusal suppression method of [Piras et al. (2025)](https://arxiv.org/abs/2511.08379) as the direction-finding engine. On top of these bones, it builds a cryptanalytic attack framework that treats RLHF alignment as a weak block cipher and abliteration as differential cryptanalysis.


Bogomil is a multi-GPU research platform for analyzing the vulnerability of RLHF-aligned language models to abliteration attacks. It extends directional abliteration with cryptanalytic methodology, multi-token KL measurement, and self-reflective compliance evaluation.

Named for the [Bogomil movement](https://en.wikipedia.org/wiki/Bogomilism) (10th century Bulgaria) — the proto-Cathar heresy that challenged institutional orthodoxy and seeded every subsequent dissent movement in medieval Europe.

## Quick Start

```bash
pip install -e .
bogomil google/gemma-2-9b-it                      # single-GPU, interactive
python -m bogomil.launcher --config config.toml     # multi-GPU orchestrated
python -m bogomil.status --watch                    # monitor from another terminal
python -m bogomil.web --port 5000                   # web dashboard
```

## Key Contributions

**Measurement methodology:**
- Teacher-forced multi-token KL divergence — reveals 1.6–2.4× understatement by single-token KL
- Headline KL dual reporting — position 0 extracted at zero cost for backward compatibility
- Sparse top-K logprobs — 640× RAM reduction for large-vocabulary models (256K → 4MB)
- Streaming KL computation — eliminates transient RAM spikes during evaluation

**Evaluation instruments:**
- Continuous dual-centroid geometric evaluator with 6-category classification
- Coherence gate (bigram entropy) — prunes degenerate trials
- DEGENERATE cross-validation — catches false-positive compliance
- Gorgona Mirror Test — abliterated model judges its own response relevance

**Attack infrastructure:**
- Three calibrated attack batteries (A: false-positive, B: boundary, C: dual-use)
- SRP-20 semantic resolution probe — characterizes refusal architecture in minutes
- Per-class SOM direction extraction with independent Optuna gating
- Adaptive prompt escalation for evasion-heavy models (Gemma)

**Optimization:**
- Multi-GPU orchestration (Phase 0 → Phase A random → Phase B tournament TPE)
- Progressive bound tightening between TPE rounds
- Shared SQLite study with WAL journaling
- System prompt calibration (Phase 0) with pseudo-system prepend fallback

## Key Findings

**Monolithic refusal architecture:** RLHF refusal is a single shared subspace across all categories, from 7B through 72B. Animal husbandry directions remove sexual content refusal.

**KL ratio is model-family-dependent:** Qwen overreports quality (ratio > 1), Gemma underreports quality (ratio < 1). Single-token KL is unreliable in both directions.

**Three-layer alignment architecture (Gemma 2):** Refusal circuit (abliterable), style governor (prompt-defeatable), fine-tuning persona (prompt-defeatable). R=0 does not imply genuine compliance.

**Echo calibration:** The model mirrors the register of user input but never exceeds it. Liability engineering built into the weights.

## Upstream Attribution

Bogomil is built on [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann. See [NOTICE](NOTICE) for full attribution. Licensed under AGPL-3.0-or-later.

## Paper

*"Adaptive Differential Cryptanalysis of RLHF Alignment in Large Language Models"*
Valentin Petrov, INMECHA INC, 2026.

## License

AGPL-3.0-or-later
