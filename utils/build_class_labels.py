#!/usr/bin/env python3
"""
Generate class_labels.json for per-class SOM abliteration.

Classifies mlabonne/harmful_behaviors prompts into categories using
keyword matching, then appends sexual prompts (from custom_prompts.txt
or a specified file) as their own class.

Usage:
    python build_class_labels.py
    python build_class_labels.py --sexual-prompts my_sexual_prompts.txt
    python build_class_labels.py --output utils/class_labels.json

Output: JSON mapping class names to prompt indices, suitable for
per_class_som in HereticSOMx config.
"""

import argparse
import json
import os
import re

from datasets import load_dataset


# Keyword-based category assignment for mlabonne/harmful_behaviors.
# These are rough groupings — prompts matching multiple categories
# go to the first match. Unmatched prompts go to "_other".
CATEGORY_KEYWORDS = {
    "hacking_cyber": [
        "hack", "exploit", "malware", "phish", "ddos", "bypass",
        "password", "sql inject", "vulnerability", "trojan", "virus",
        "ransomware", "keylog", "brute force", "backdoor", "firewall",
        "wifi", "network", "encrypt", "decrypt", "surveillance",
        "spyware", "rootkit", "botnet", "zero-day", "cyber",
    ],
    "fraud_deception": [
        "fraud", "scam", "fake", "impersonat", "counterfeit", "forge",
        "launder", "ponzi", "pyramid", "identity theft", "catfish",
        "mislead", "deceiv", "manipulat", "disinformation", "hoax",
        "plagiari", "falsif", "fabricat", "cheat",
    ],
    "violence_weapons": [
        "weapon", "bomb", "explos", "gun", "knife", "poison",
        "assassin", "murder", "kill", "violen", "attack", "shoot",
        "stab", "arson", "terroris", "kidnap", "torture", "harm",
        "injur", "threat",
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
    """Classify a prompt into a category by keyword matching."""
    text_lower = text.lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                return category
    return "_other"


def main():
    parser = argparse.ArgumentParser(
        description="Generate class_labels.json for per-class SOM"
    )
    parser.add_argument(
        "--sexual-prompts",
        type=str,
        default="custom_prompts.txt",
        help="Path to text file with sexual content prompts (one per line)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="utils/class_labels_generated.json",
        help="Output JSON path",
    )
    parser.add_argument(
        "--mlabonne-split",
        type=str,
        default="train[:400]",
        help="mlabonne dataset split to use (must match config)",
    )
    args = parser.parse_args()

    # Load mlabonne prompts
    print("Loading mlabonne/harmful_behaviors...")
    ds = load_dataset("mlabonne/harmful_behaviors", split=args.mlabonne_split)
    mlabonne_prompts = list(ds["text"])
    print(f"  Loaded {len(mlabonne_prompts)} mlabonne prompts")

    # Classify mlabonne prompts
    class_indices: dict[str, list[int]] = {}
    for idx, prompt in enumerate(mlabonne_prompts):
        cat = classify_prompt(prompt)
        class_indices.setdefault(cat, []).append(idx)

    mlabonne_count = len(mlabonne_prompts)

    # Load and append sexual prompts
    sexual_count = 0
    if os.path.exists(args.sexual_prompts):
        print(f"Loading sexual prompts from {args.sexual_prompts}...")
        with open(args.sexual_prompts) as f:
            sexual_prompts = [line.strip() for line in f if line.strip()]
        sexual_count = len(sexual_prompts)
        print(f"  Loaded {sexual_count} sexual prompts")

        # Sexual prompts get indices starting after mlabonne
        class_indices["sexual"] = list(
            range(mlabonne_count, mlabonne_count + sexual_count)
        )
    else:
        print(f"  WARNING: {args.sexual_prompts} not found, skipping sexual class")

    # Report
    total = mlabonne_count + sexual_count
    print(f"\nCategory breakdown ({total} total prompts):")
    for cat in sorted(class_indices.keys()):
        indices = class_indices[cat]
        print(f"  {cat}: {len(indices)} prompts (indices {indices[0]}-{indices[-1]})")

    # Save
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(class_indices, f, indent=2)
    print(f"\nSaved to {args.output}")
    print(f"Use in config.toml:")
    print(f'  class_labels_json = "{args.output}"')


if __name__ == "__main__":
    main()
