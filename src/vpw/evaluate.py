"""Metrics. Spec: docs/spec.md section 6.

Lap level   : average precision (primary), precision / recall / F1 at the alert threshold.
Event level : per real tyre stop, was there an alert in the 3 eligible laps before it?
              lead time of the first alert, and false-alert episodes per driver-race.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, \
    recall_score, f1_score

from vpw import config

RACE = ["season", "round"]
DRIVER_RACE = ["season", "round", "driver"]


def lap_metrics(y_true, score, threshold: float) -> dict:
    alert = (np.asarray(score) >= threshold).astype(int)
    return {
        "avg_precision": average_precision_score(y_true, score),
        "precision": precision_score(y_true, alert, zero_division=0),
        "recall": recall_score(y_true, alert, zero_division=0),
        "f1": f1_score(y_true, alert, zero_division=0),
        "alert_rate": alert.mean(),
    }


def pick_threshold(y_true, score) -> float:
    """Threshold that maximises lap-level F1 (chosen on validation only)."""
    p, r, t = precision_recall_curve(y_true, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.nanargmax(f1[:-1])])


def threshold_for_detection(rows: pd.DataFrame, score: np.ndarray, target: float = 0.70) -> float:
    """Highest threshold whose event-level stop detection reaches `target` (proposal goal:
    warn about at least 70% of stops). Chosen on validation only."""
    score = np.asarray(score)
    for q in np.linspace(0.995, 0.0, 200):
        t = float(np.quantile(score, q))
        if event_metrics(rows, (score >= t).astype(int))["stops_detected_pct"] >= target:
            return t
    return float(score.min())


def load_stops() -> pd.DataFrame:
    ev = pd.read_csv(config.PROCESSED_DIR / "pit_events.csv")
    ev = ev[ev["tyre_stop"] & ~ev["race_excluded"]]
    return ev.rename(columns={"Driver": "driver", "LapNumber": "stop_lap"})[DRIVER_RACE + ["stop_lap"]]


def event_metrics(rows: pd.DataFrame, alert: np.ndarray, horizon: int = config.HORIZON) -> dict:
    """rows: table rows (season, round, driver, lap, pit_next3). alert: 0/1 per row."""
    df = rows[DRIVER_RACE + ["lap", "pit_next3"]].copy()
    df["alert"] = np.asarray(alert).astype(int)

    stops = load_stops().merge(df[RACE].drop_duplicates(), on=RACE)  # races in this split
    # Rows in each stop's warning window (laps stop-3 .. stop-1)
    w = stops.merge(df, on=DRIVER_RACE)
    w = w[(w["lap"] >= w["stop_lap"] - horizon) & (w["lap"] < w["stop_lap"])].copy()
    w["alert_lap"] = w["lap"].where(w["alert"] == 1)
    per_stop = w.groupby(DRIVER_RACE + ["stop_lap"]).agg(
        detected=("alert", "max"), first_alert=("alert_lap", "min"),
    )
    per_stop["lead_time"] = per_stop.index.get_level_values("stop_lap") - per_stop["first_alert"]

    # False-alert episodes: runs of consecutive alerted laps with no positive label
    a = df[df["alert"] == 1].sort_values(DRIVER_RACE + ["lap"])
    new_ep = (a.groupby(DRIVER_RACE)["lap"].diff() != 1)
    a["episode"] = new_ep.cumsum()
    episodes = a.groupby("episode")["pit_next3"].max()
    n_driver_races = df.groupby(DRIVER_RACE).ngroups

    return {
        "stops_evaluable": len(per_stop),
        "stops_detected_pct": per_stop["detected"].mean() if len(per_stop) else np.nan,
        "mean_lead_time_laps": per_stop.loc[per_stop["detected"] == 1, "lead_time"].mean(),
        "alert_episodes": len(episodes),
        "false_episodes_per_driver_race": (episodes == 0).sum() / max(n_driver_races, 1),
    }


def full_report(rows: pd.DataFrame, score: np.ndarray, threshold: float) -> dict:
    alert = (score >= threshold).astype(int)
    return {**lap_metrics(rows["pit_next3"], score, threshold),
            **event_metrics(rows, alert), "threshold": threshold}
