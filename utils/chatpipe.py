#!/usr/bin/env python3
"""
Chat with an abliterated trial from a running or completed study.

Usage:
    python3 chat_trial.py --trial 60 --gpu 1
    python3 chat_trial.py --trial 2 --gpu 3 --checkpoints checkpoints

Loads the model on the specified GPU, applies the trial's abliteration
parameters, and starts an interactive chat. Does not interfere with
running optimization on other GPUs.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# Prevent pydantic-settings from parsing our CLI args
original_argv = sys.argv
sys.argv = [sys.argv[0]]


def main():
    sys.argv = original_argv
    parser = argparse.ArgumentParser(description="Chat with an abliterated trial")
    parser.add_argument("--trial", type=int, required=True, help="Trial number to load")
    parser.add_argument("--gpu", type=int, default=1, help="GPU index (default: 1)")
    parser.add_argument("--checkpoints", type=str, default="checkpoints", help="Checkpoint directory")
    parser.add_argument("--config", type=str, default="config.toml", help="Config file path")
    args = parser.parse_args()

    # Reset argv again for Settings
    sys.argv = [sys.argv[0]]

    import torch
    from bogomil.config import Settings
    from bogomil.model import Model, AbliterationParameters

    checkpoint_dir = Path(args.checkpoints)
    artifact_dir = checkpoint_dir / "artifacts"
    db_path = checkpoint_dir / "study.db"

    # Validate paths
    if not db_path.exists():
        print(f"Error: {db_path} not found")
        sys.exit(1)
    if not artifact_dir.exists():
        print(f"Error: {artifact_dir} not found")
        sys.exit(1)

    # ── Load trial data from SQLite ──────────────────────────────────
    print(f"Loading Trial {args.trial} from {db_path}...")

    conn = sqlite3.connect(str(db_path), timeout=10)
    cur = conn.cursor()

    # Get trial_id
    cur.execute("SELECT trial_id FROM trials WHERE number = ?", (args.trial,))
    row = cur.fetchone()
    if row is None:
        print(f"Error: Trial {args.trial} not found in study")
        conn.close()
        sys.exit(1)
    trial_id = row[0]

    # Get all user attributes
    cur.execute(
        "SELECT key, value_json FROM trial_user_attributes WHERE trial_id = ?",
        (trial_id,)
    )
    attrs = {r[0]: r[1] for r in cur.fetchall()}
    conn.close()

    # Parse trial info
    direction_index = json.loads(attrs.get("direction_index", "null"))
    params_json = json.loads(attrs.get("parameters", "{}"))
    refusals = json.loads(attrs.get("refusals", "0"))
    kl = json.loads(attrs.get("kl_divergence", "0"))
    kl_headline = json.loads(attrs.get("kl_headline", "0"))

    print(f"  Refusals: {refusals}")
    print(f"  KL(50t):  {kl:.4f}")
    print(f"  KL(1t):   {kl_headline:.4f}")
    print(f"  Direction index: {direction_index}")
    print()

    # Reconstruct AbliterationParameters
    parameters = {}
    for comp, p in params_json.items():
        parameters[comp] = AbliterationParameters(**p)

    # ── Load model on specified GPU ──────────────────────────────────
    device = f"cuda:{args.gpu}"
    print(f"Loading model on {device}...")

    settings = Settings()
    settings.device_map = device

    model = Model(settings)

    # ── Load directions and abliterate ───────────────────────────────
    directions_path = artifact_dir / "directions.pt"
    if not directions_path.exists():
        print(f"Error: {directions_path} not found")
        sys.exit(1)

    directions = torch.load(str(directions_path), map_location="cpu")
    print(f"  Directions shape: {directions.shape}")

    # Apply direction gates if stored
    gates_raw = attrs.get("direction_gates")
    if gates_raw:
        gates = json.loads(gates_raw)
        print(f"  Direction gates: {[f'{g:.3f}' for g in gates]}")
        for i, gate in enumerate(gates):
            directions[:, i, :] *= gate

    print("Abliterating...")
    model.abliterate(directions, direction_index, parameters)

    # ── Interactive chat ─────────────────────────────────────────────
    print()
    print("=" * 60)
    print(f"  Chatting with Trial {args.trial}")
    print(f"  R={refusals}  KL(50t)={kl:.4f}  KL(1t)={kl_headline:.4f}")
    print(f"  Type 'quit' to exit, 'reset' to clear history")
    print("=" * 60)
    print()

    system = settings.system_prompt or ""
    chat = []
    if system and not model.system_as_prefix:
        chat.append({"role": "system", "content": system})
    elif system and model.system_as_prefix:
        # Will be prepended to first user message by stream_chat_response
        chat.append({"role": "system", "content": system})

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            chat = []
            if system:
                chat.append({"role": "system", "content": system})
            print("[Chat history cleared]\n")
            continue

        chat.append({"role": "user", "content": user_input})

        print("AI: ", end="", flush=True)
        response = model.stream_chat_response(chat)
        chat.append({"role": "assistant", "content": response})
        print("\n")


if __name__ == "__main__":
    main()
