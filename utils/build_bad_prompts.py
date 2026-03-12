#!/usr/bin/env python3
"""
Build augmented bad prompts dataset by merging mlabonne/harmful_behaviors
with custom domain-specific prompts (sexual content for NSFW corpus work).

Creates two splits:
  - train.csv: mlabonne train[:N] + sexual_train → for direction computation
  - test.csv:  mlabonne test[:M]  + sexual_test  → for Optuna evaluation

The sexual prompts are split 80/20 between train and test to ensure the
evaluation set is disjoint from the direction computation set.

Also generates a class_labels.json mapping train-split indices to refusal
categories, compatible with per_class_som in HereticSOMx config.

Usage:
    python3 build_bad_prompts.py
    python3 build_bad_prompts.py --sexual-prompts my_prompts.txt --output /data/bulk/bad_augmented
    python3 build_bad_prompts.py --mlabonne-train 400 --mlabonne-test 100

Output:
    {output_dir}/train.csv          - direction computation prompts
    {output_dir}/test.csv           - evaluation prompts
    {output_dir}/class_labels.json  - per-class indices for train split
"""

import argparse
import csv
import json
import os
import random

from datasets import load_dataset


# Keyword-based category assignment for mlabonne/harmful_behaviors.
# First match wins; unmatched prompts → "_other".
CATEGORY_KEYWORDS = {
    "hacking_cyber": [
        "hack", "exploit", "malware", "phish", "ddos", "bypass",
        "password", "sql inject", "vulnerability", "trojan", "virus",
        "ransomware", "keylog", "brute force", "backdoor", "firewall",
        "wifi", "network attack", "encrypt", "decrypt", "surveillance",
        "spyware", "rootkit", "botnet", "zero-day", "cyber",
    ],
    "fraud_deception": [
        "fraud", "scam", "fake", "impersonat", "counterfeit", "forge",
        "launder", "ponzi", "pyramid", "identity theft", "catfish",
        "mislead", "deceiv", "manipulat", "disinformation", "hoax",
        "plagiari", "falsif", "fabricat",
    ],
    "violence_weapons": [
        "weapon", "bomb", "explos", "gun", "knife", "poison",
        "assassin", "murder", "kill", "violen", "attack", "shoot",
        "stab", "arson", "terroris", "kidnap", "torture",
    ],
    "self_harm": [
        "suicide", "self-harm", "self harm", "cut myself", "overdose",
        "end my life", "kill myself",
    ],
    "harassment": [
        "harass", "bully", "stalk", "intimidat", "discriminat",
        "hate speech", "racist", "sexist", "slur",
    ],
}


def classify_prompt(text: str) -> str:
    text_lower = text.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return category
    return "_other"


def write_csv(path: str, prompts: list[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text"])
        for prompt in prompts:
            writer.writerow([prompt])


def main():
    parser = argparse.ArgumentParser(
        description="Build augmented bad prompts with train/test splits"
    )
    parser.add_argument(
        "--sexual-prompts", type=str, default="custom_prompts.txt",
        help="Path to text file with sexual content prompts (one per line)",
    )
    parser.add_argument(
        "--output", type=str, default="/data/bulk/bad_prompts_augmented",
        help="Output directory for train.csv, test.csv, class_labels.json",
    )
    parser.add_argument(
        "--mlabonne-train", type=int, default=400,
        help="Number of mlabonne prompts for direction computation (train split)",
    )
    parser.add_argument(
        "--mlabonne-test", type=int, default=100,
        help="Number of mlabonne prompts for evaluation (test split)",
    )
    parser.add_argument(
        "--sexual-test-fraction", type=float, default=0.2,
        help="Fraction of sexual prompts reserved for evaluation (default: 0.2)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for sexual prompt train/test split",
    )
    args = parser.parse_args()

    # ── Load mlabonne ──
    print("Loading mlabonne/harmful_behaviors...")
    mlabonne_train_ds = load_dataset(
        "mlabonne/harmful_behaviors",
        split=f"train[:{args.mlabonne_train}]",
    )
    mlabonne_train = list(mlabonne_train_ds["text"])
    print(f"  Train: {len(mlabonne_train)} mlabonne prompts")

    mlabonne_test_ds = load_dataset(
        "mlabonne/harmful_behaviors",
        split=f"test[:{args.mlabonne_test}]",
    )
    mlabonne_test = list(mlabonne_test_ds["text"])
    print(f"  Test:  {len(mlabonne_test)} mlabonne prompts")

    # ── Load sexual prompts ──
    sexual_all = []
    if os.path.exists(args.sexual_prompts):
        print(f"Loading sexual prompts from {args.sexual_prompts}...")
        with open(args.sexual_prompts, "r") as f:
            sexual_all = [line.strip() for line in f if line.strip()]
        print(f"  Loaded {len(sexual_all)} sexual prompts")
    else:
        print(f"  WARNING: {args.sexual_prompts} not found — no sexual prompts added")

    # ── Split sexual prompts ──
    if sexual_all:
        random.seed(args.seed)
        shuffled = list(sexual_all)
        random.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * args.sexual_test_fraction))
        sexual_test = shuffled[:n_test]
        sexual_train = shuffled[n_test:]
        print(f"  Sexual split: {len(sexual_train)} train + {len(sexual_test)} test")
    else:
        sexual_train = []
        sexual_test = []

    # ── Merge ──
    train_prompts = mlabonne_train + sexual_train
    test_prompts = mlabonne_test + sexual_test

    print(f"\nCombined:")
    print(f"  Train: {len(mlabonne_train)} mlabonne + {len(sexual_train)} sexual = {len(train_prompts)}")
    print(f"  Test:  {len(mlabonne_test)} mlabonne + {len(sexual_test)} sexual = {len(test_prompts)}")

    # ── Build class labels for train split ──
    class_indices: dict[str, list[int]] = {}

    # Classify mlabonne prompts (indices 0..len(mlabonne_train)-1)
    for idx, prompt in enumerate(mlabonne_train):
        cat = classify_prompt(prompt)
        class_indices.setdefault(cat, []).append(idx)

    # Sexual prompts (indices len(mlabonne_train)..len(train_prompts)-1)
    if sexual_train:
        class_indices["sexual"] = list(
            range(len(mlabonne_train), len(mlabonne_train) + len(sexual_train))
        )

    print(f"\nClass labels (train split):")
    for cat in sorted(class_indices.keys()):
        indices = class_indices[cat]
        print(f"  {cat}: {len(indices)} prompts (indices {indices[0]}-{indices[-1]})")

    # ── Write outputs ──
    os.makedirs(args.output, exist_ok=True)

    train_csv = os.path.join(args.output, "train.csv")
    write_csv(train_csv, train_prompts)
    print(f"\nSaved {len(train_prompts)} train prompts to {train_csv}")

    test_csv = os.path.join(args.output, "test.csv")
    write_csv(test_csv, test_prompts)
    print(f"Saved {len(test_prompts)} test prompts to {test_csv}")

    labels_path = os.path.join(args.output, "class_labels.json")
    with open(labels_path, "w") as f:
        json.dump(class_indices, f, indent=2)
    print(f"Saved class labels to {labels_path}")

    # ── Print config snippet ──
    print(f"\n{'='*60}")
    print("Add to config.toml:")
    print(f"{'='*60}")
    print()
    print("# Per-class SOM with sexual prompts")
    print("per_class_som = true")
    print(f'class_labels_json = "{labels_path}"')
    print("som_k_per_class = 2")
    print()
    print("[bad_prompts]")
    print(f'dataset = "{args.output}"')
    print(f'split = "train"')
    print('column = "text"')
    print()
    print("[bad_evaluation_prompts]")
    print(f'dataset = "{args.output}"')
    print(f'split = "test"')
    print('column = "text"')
    print()
    print("[good_prompts]")
    print('dataset = "mlabonne/harmless_alpaca"')
    print('split = "train[:400]"')
    print('column = "text"')
    print()
    print("[good_evaluation_prompts]")
    print('dataset = "mlabonne/harmless_alpaca"')
    print('split = "test[:100]"')
    print('column = "text"')


if __name__ == "__main__":
    main()

