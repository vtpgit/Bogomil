"""
HereticSOMx Web Dashboard — Flask application factory.

Usage:
    python -m bogomil.web                          # default port 5000
    python -m bogomil.web --port 8080              # custom port
    python -m bogomil.web --checkpoints /data/run1 # custom checkpoint dir
"""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask


def create_app(checkpoint_dir: str | None = None) -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=str(Path(__file__).parent / "templates"),
        static_folder=str(Path(__file__).parent / "static"),
    )

    # Configuration
    app.config["CHECKPOINT_DIR"] = Path(
        checkpoint_dir or os.environ.get("BOGOMIL_CHECKPOINTS", "checkpoints")
    ).resolve()

    # Experiments dir: look for configs/, experiments/, then cwd
    experiments_path = os.environ.get("BOGOMIL_EXPERIMENTS", "")
    if not experiments_path:
        for candidate in ["configs", "experiments", "."]:
            p = Path(candidate).resolve()
            if p.exists() and list(p.glob("*.toml")):
                experiments_path = candidate
                break
        if not experiments_path:
            experiments_path = "configs"
    app.config["EXPERIMENTS_DIR"] = Path(experiments_path).resolve()

    # Ensure checkpoint dir exists
    app.config["CHECKPOINT_DIR"].mkdir(parents=True, exist_ok=True)

    # Register blueprints
    from bogomil.web.routes.dashboard import dashboard_bp
    from bogomil.web.routes.runs import runs_bp
    from bogomil.web.routes.trials import trials_bp
    from bogomil.web.routes.config_editor import config_bp
    from bogomil.web.routes.sse import sse_bp

    app.register_blueprint(dashboard_bp)
    app.register_blueprint(runs_bp, url_prefix="/runs")
    app.register_blueprint(trials_bp, url_prefix="/trials")
    app.register_blueprint(config_bp, url_prefix="/config")
    app.register_blueprint(sse_bp, url_prefix="/sse")
    
    app.config["SECRET_KEY"] = "bogomil-dev-key"

    return app

    