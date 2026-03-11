"""Trials route — Pareto visualization and trial inspection."""

from flask import Blueprint, render_template, jsonify, current_app

from bogomil.web.services.study import get_trials, get_pruned_count

trials_bp = Blueprint("trials", __name__)


@trials_bp.route("/")
def index():
    checkpoint_dir = current_app.config["CHECKPOINT_DIR"]
    trials = get_trials(checkpoint_dir)
    pruned = get_pruned_count(checkpoint_dir)
    return render_template(
        "trials.html",
        active_page="trials",
        trials=trials,
        pruned_count=pruned,
    )


@trials_bp.route("/api/data")
def trial_data():
    """JSON API for Plotly charts — called by pareto.js."""
    checkpoint_dir = current_app.config["CHECKPOINT_DIR"]
    trials = get_trials(checkpoint_dir)
    return jsonify([
        {
            "number": t.number,
            "refusals": t.refusals,
            "kl": t.kl_divergence,
            "kl_headline": t.kl_headline,
            "entropy": t.entropy,
            "degenerate": t.degenerate,
            "comply": t.comply,
            "ambiguous": t.ambiguous,
            "hard_refuse": t.hard_refuse,
            "is_pareto": t.is_pareto,
            "kl_per_position": t.kl_per_position,
        }
        for t in trials
    ])


@trials_bp.route("/<int:trial_number>")
def trial_detail(trial_number: int):
    checkpoint_dir = current_app.config["CHECKPOINT_DIR"]
    trials = get_trials(checkpoint_dir)
    trial = next((t for t in trials if t.number == trial_number), None)
    if trial is None:
        return "Trial not found", 404
    return render_template(
        "trial_detail.html",
        active_page="trials",
        trial=trial,
    )
