"""Event-level metric tests on a tiny hand-made case."""
import numpy as np
import pandas as pd

from vpw import evaluate


def test_event_metrics(monkeypatch):
    # One driver, stops at end of laps 10 and 20; eligible rows are laps 2..8, 12..18
    laps = list(range(2, 10)) + list(range(12, 20))
    rows = pd.DataFrame({"season": 2024, "round": 1, "driver": "AAA", "lap": laps})
    rows["pit_next3"] = rows["lap"].isin([7, 8, 9, 17, 18, 19]).astype(int)
    stops = pd.DataFrame({"season": [2024, 2024], "round": [1, 1], "driver": ["AAA", "AAA"],
                          "stop_lap": [10, 20]})
    monkeypatch.setattr(evaluate, "load_stops", lambda: stops)
    # Alerts: laps 8-9 (before stop 1, lead time 2), laps 13-14 (false episode), none before stop 2
    alert = rows["lap"].isin([8, 9, 13, 14]).astype(int).values
    m = evaluate.event_metrics(rows, alert)
    assert m["stops_evaluable"] == 2
    assert m["stops_detected_pct"] == 0.5
    assert m["mean_lead_time_laps"] == 2
    assert m["alert_episodes"] == 2
    assert m["false_episodes_per_driver_race"] == 1.0


def test_pick_threshold_separates_perfect_scores():
    y = np.array([0, 0, 1, 1])
    assert evaluate.pick_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) == 0.8
