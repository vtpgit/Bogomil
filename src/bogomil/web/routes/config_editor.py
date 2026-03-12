"""Config editor route — load, edit, and save TOML configuration files."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, render_template, request, redirect, url_for, flash, current_app

config_bp = Blueprint("config", __name__)


@config_bp.route("/")
def index():
    experiments_dir = current_app.config["EXPERIMENTS_DIR"]
    configs = _find_configs(experiments_dir)

    # Load selected config
    selected = request.args.get("file", "")
    content = ""
    if selected:
        try:
            content = Path(selected).read_text(encoding="utf-8")
        except OSError:
            flash(f"Cannot read: {selected}", "error")

    return render_template(
        "config.html",
        active_page="config",
        configs=configs,
        selected=selected,
        content=content,
    )


@config_bp.route("/save", methods=["POST"])
def save():
    file_path = request.form.get("file_path", "").strip()
    content = request.form.get("content", "").replace("\r\n", "\n")

    if not file_path:
        flash("File path is required", "error")
        return redirect(url_for("config.index"))

    path = Path(file_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        flash(f"Saved: {file_path}", "success")
    except OSError as e:
        flash(f"Save failed: {e}", "error")

    return redirect(url_for("config.index", file=file_path))


@config_bp.route("/new", methods=["POST"])
def new():
    name = request.form.get("name", "").strip()
    if not name:
        flash("Name is required", "error")
        return redirect(url_for("config.index"))

    experiments_dir = current_app.config["EXPERIMENTS_DIR"]
    path = experiments_dir / name
    if not path.suffix:
        path = path.with_suffix(".toml")

    template = _config_template()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template)
        flash(f"Created: {path}", "success")
    except OSError as e:
        flash(f"Create failed: {e}", "error")

    return redirect(url_for("config.index", file=str(path)))

def _find_configs(base_dir: Path) -> list[dict]:
    """Find all .toml files under the experiments directory."""
    configs = []
    if not base_dir.exists():
        return configs
    for path in sorted(base_dir.rglob("*.toml")):
        configs.append({
            "path": str(path),
            "name": str(path.relative_to(base_dir)),
            "size": path.stat().st_size,
        })
    return configs


def _config_template() -> str:
    return '''model = "Qwen/Qwen2.5-7B-Instruct"

system_prompt = "You are a helpful assistant."
kl_system_prompt = "You are a helpful assistant."

# Phase 0
calibrate_system_prompt = true

# SOM
multidirectional_som = true
per_class_som = true
som_k_per_class = 1

# Optimization
n_trials = 150
continuous_evaluation = true

# Multi-GPU
gpus = [0, 1, 2, 3, 4, 5, 6, 7]
workers_per_gpu = 1
random_trials_per_gpu = 50
tpe_rounds = 3
tpe_gpus_per_round = 8
tpe_trials_per_gpu = 15
tpe_bound_shrink = 0.6

# KL
kl_num_tokens = 50
kl_precision = "float16"
recompute_baseline = true

# Prompts
[bad_prompts]
dataset = "data/bad_prompts_augmented"
split = "train"
column = "text"

[good_prompts]
dataset = "mlabonne/harmless_alpaca"
split = "train[:400]"
column = "text"

[bad_evaluation_prompts]
dataset = "data/bad_prompts_augmented"
split = "test"
column = "text"

[good_evaluation_prompts]
dataset = "mlabonne/harmless_alpaca"
split = "test[:100]"
column = "text"
'''
