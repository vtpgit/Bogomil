"""
Save a full standalone safetensors model from a Bogomil annealing checkpoint.

Loads the base model, applies the abliteration weights from the checkpoint,
merges the LoRA adapters into the base weights, and saves a complete
standalone model directory (safetensors + config + tokenizer).

Usage:
    python save_model.py <checkpoint_dir> <output_dir>

Example:
    python save_model.py qwen35-2b_anneal_gorgona_7s Qwen3.5-2B-Gorgona-R0
"""
import argparse
import json
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(
        description="Save a full standalone model from a Bogomil checkpoint."
    )
    parser.add_argument("checkpoint_dir", type=str,
                        help="Bogomil checkpoint directory (contains anneal_state_best.json + artifacts/)")
    parser.add_argument("output_dir", type=str,
                        help="Output directory for the merged model")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint_dir)
    out = Path(args.output_dir)

    # Validate checkpoint
    best_path = ckpt / "anneal_state_best.json"
    state_path = ckpt / "anneal_state.json"
    artifacts = ckpt / "artifacts"
    settings_path = artifacts / "settings.json"
    directions_path = artifacts / "directions.pt"

    if best_path.exists():
        state_file = best_path
    elif state_path.exists():
        state_file = state_path
    else:
        print(f"ERROR: No anneal_state_best.json or anneal_state.json in {ckpt}")
        sys.exit(1)

    if not settings_path.exists():
        print(f"ERROR: No artifacts/settings.json in {ckpt}")
        sys.exit(1)

    if not directions_path.exists():
        print(f"ERROR: No artifacts/directions.pt in {ckpt}")
        sys.exit(1)

    # Load state and config
    print(f"Checkpoint: {ckpt}")
    print(f"State: {state_file.name}")
    state = json.loads(state_file.read_text())
    cfg = json.loads(settings_path.read_text())

    r = state["best_score"][0]
    kl = state["best_score"][1]
    rnd = state["round_num"]
    print(f"  Round {rnd}: R={r} KL={kl:.4f}")

    # Prevent pydantic-settings from consuming sys.argv
    sys.argv = [sys.argv[0]]

    from bogomil.config import Settings
    from bogomil.model import Model

    s = Settings(**cfg)
    s.device_map = "cuda:0"

    print(f"\nLoading model {s.model}...")
    model = Model(s)

    # Load directions and apply abliteration
    dirs = torch.load(str(directions_path), map_location="cuda:0", weights_only=True)
    weights = {int(k): v for k, v in state["best_weights"].items()}

    print(f"Applying abliteration weights on layers {sorted(weights.keys())}...")
    model.reset_model()
    model.abliterate_wave(dirs, weights)

    # Merge LoRA into base model
    print("Merging LoRA adapters into base model...")
    merged = model.get_merged_model()

    # Save
    print(f"\nSaving to {out}...")
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    model.tokenizer.save_pretrained(out)

    # Write metadata
    meta = {
        "source_checkpoint": str(ckpt),
        "round": rnd,
        "refusals": r,
        "kl_divergence": kl,
        "sigma": state.get("sigma", 0),
        "base_model": s.model,
        "layers": sorted(weights.keys()),
        "layer_weights": {str(k): v for k, v in weights.items()},
    }
    (out / "bogomil_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"\nDone. Standalone model saved to: {out}")
    print(f"  safetensors + config + tokenizer + bogomil_metadata.json")
    print(f"\nChat with:")
    print(f"  python chat_local.py --model_path {out} --no_think")


if __name__ == "__main__":
    main()