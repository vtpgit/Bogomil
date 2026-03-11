"""Runs route — start, stop, and browse run history."""

from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify, current_app

from bogomil.web.services.runner import run_manager
from bogomil.web.services.status import read_status
from bogomil.web.services.gpu import detect_gpus

runs_bp = Blueprint("runs", __name__)


@runs_bp.route("/")
def index():
    checkpoint_dir = current_app.config["CHECKPOINT_DIR"]
    status = read_status(checkpoint_dir)
    history = run_manager.list_runs(checkpoint_dir)
    gpus = detect_gpus()
    return render_template(
        "runs.html",
        active_page="runs",
        status=status,
        history=history,
        gpus=gpus,
        is_running=run_manager.is_running,
        current_run=run_manager.current_run,
    )


@runs_bp.route("/start", methods=["POST"])
def start():
    config_path = request.form.get("config_path", "").strip()
    clean = request.form.get("clean") == "on"
    checkpoint_dir = current_app.config["CHECKPOINT_DIR"]

    if not config_path:
        flash("Config path is required", "error")
        return redirect(url_for("runs.index"))

    success, message = run_manager.start_run(config_path, checkpoint_dir, clean=clean)
    flash(message, "success" if success else "error")
    return redirect(url_for("runs.index"))


@runs_bp.route("/stop", methods=["POST"])
def stop():
    success, message = run_manager.stop_run()
    flash(message, "success" if success else "error")
    return redirect(url_for("runs.index"))


@runs_bp.route("/api/status")
def api_status():
    return jsonify({
        "is_running": run_manager.is_running,
        "pid": run_manager.current_run.pid if run_manager.current_run else None,
        "elapsed": run_manager.current_run.elapsed if run_manager.current_run else 0,
    })
