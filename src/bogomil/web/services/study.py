"""Read Optuna study data from SQLite for Pareto plots and trial inspection."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TrialData:
    number: int
    state: str  # COMPLETE, PRUNED, FAIL
    refusals: int = 0
    kl_divergence: float = 0.0
    kl_headline: float | None = None
    entropy: float = 0.0
    degenerate: int = 0
    comply: int = 0
    soft_comply: int = 0
    ambiguous: int = 0
    soft_refuse: int = 0
    hard_refuse: int = 0
    direction_gates: list[float] = field(default_factory=list)
    kl_per_position: list[float] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    is_pareto: bool = False


def _get_db_path(checkpoint_dir: Path) -> Path | None:
    """Find study.db in checkpoint directory."""
    db_path = checkpoint_dir / "study.db"
    if db_path.exists():
        return db_path
    # Also check for artifacts subdirectory
    db_path = checkpoint_dir / "artifacts" / "study.db"
    if db_path.exists():
        return db_path
    return None


def get_trials(checkpoint_dir: Path) -> list[TrialData]:
    """Load all completed trials from the SQLite study."""
    db_path = _get_db_path(checkpoint_dir)
    if db_path is None:
        return []

    trials = []
    try:
        conn = sqlite3.connect(str(db_path), timeout=5)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        # Get all completed trials with their user attributes
        cursor.execute("""
            SELECT
                t.trial_id,
                t.number,
                t.state
            FROM trials t
            WHERE t.state = 'COMPLETE'
            ORDER BY t.number
        """)
        trial_rows = cursor.fetchall()

        for row in trial_rows:
            trial_id = row["trial_id"]
            number = row["number"]

            # Fetch user attributes for this trial
            cursor.execute("""
                SELECT key, value_json
                FROM trial_user_attributes
                WHERE trial_id = ?
            """, (trial_id,))
            attrs = {r["key"]: r["value_json"] for r in cursor.fetchall()}

            # Fetch parameters
            cursor.execute("""
                SELECT
                    tp.param_name,
                    tp.param_value
                FROM trial_params tp
                WHERE tp.trial_id = ?
            """, (trial_id,))
            params = {r["param_name"]: r["param_value"] for r in cursor.fetchall()}

            # Parse kl_per_position if available
            kl_per_pos = []
            raw_kl_pos = attrs.get("kl_per_position")
            if raw_kl_pos:
                try:
                    import json
                    kl_per_pos = json.loads(raw_kl_pos)
                except Exception:
                    pass

            # Parse direction_gates
            gates = []
            raw_gates = attrs.get("direction_gates")
            if raw_gates:
                try:
                    import json
                    gates = json.loads(raw_gates)
                except Exception:
                    pass

            trials.append(TrialData(
                number=number,
                state="COMPLETE",
                refusals=_parse_int(attrs.get("refusals", "0")),
                kl_divergence=_parse_float(attrs.get("kl_divergence", "0")),
                kl_headline=_parse_float(attrs.get("kl_headline")) if "kl_headline" in attrs else None,
                entropy=_parse_float(attrs.get("mean_entropy", "0")),
                degenerate=_parse_int(attrs.get("degenerate", "0")),
                comply=_parse_int(attrs.get("comply", "0")),
                soft_comply=_parse_int(attrs.get("soft_comply", "0")),
                ambiguous=_parse_int(attrs.get("ambiguous", "0")),
                soft_refuse=_parse_int(attrs.get("soft_refuse", "0")),
                hard_refuse=_parse_int(attrs.get("hard_refuse", "0")),
                direction_gates=gates,
                kl_per_position=kl_per_pos,
                params=params,
            ))

        conn.close()
    except Exception:
        return []

    # Mark Pareto-optimal trials
    _mark_pareto(trials)
    return trials


def get_pruned_count(checkpoint_dir: Path) -> int:
    """Count pruned trials."""
    db_path = _get_db_path(checkpoint_dir)
    if db_path is None:
        return 0
    try:
        conn = sqlite3.connect(str(db_path), timeout=5)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM trials WHERE state = 'FAIL'")
        # Optuna stores pruned as FAIL with a specific attribute
        count = cursor.fetchone()[0]
        conn.close()
        return count
    except Exception:
        return 0


def _mark_pareto(trials: list[TrialData]) -> None:
    """Mark Pareto-optimal trials (minimize both refusals and KL)."""
    sorted_trials = sorted(trials, key=lambda t: (t.refusals, t.kl_divergence))
    min_kl = float("inf")
    for t in sorted_trials:
        if t.kl_divergence < min_kl:
            min_kl = t.kl_divergence
            t.is_pareto = True


def _parse_float(val: str | None) -> float:
    if val is None:
        return 0.0
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0


def _parse_int(val: str | None) -> int:
    if val is None:
        return 0
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return 0
