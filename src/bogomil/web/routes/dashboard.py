"""Dashboard route — main monitoring page."""

from flask import Blueprint, render_template, current_app

from bogomil.web.services.status import read_status
from bogomil.web.services.gpu import detect_gpus

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def index():
    checkpoint_dir = current_app.config["CHECKPOINT_DIR"]
    status = read_status(checkpoint_dir)
    gpus = detect_gpus()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        status=status,
        gpus=gpus,
    )
