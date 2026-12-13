"""Feature tests. The key one: no feature at lap t may change if laps after t change."""
import numpy as np
import pandas as pd

from vpw import features, labels
from tests.test_labels import make_race

FEATURES = [
    "tyre_age", "last_lap_time", "recent_pace_mean", "pace_trend", "stint_pace_delta",
    "laps_remaining", "race_progress", "position", "pit_count", "track_temp",
    "gap_ahead", "gap_behind", "ahead_pitted_recently", "behind_pitted_recently",
    "field_stops_last2",
]


def make_field(seed=0, n_laps=20):
    rng = np.random.default_rng(seed)
    parts = []
    for i, (drv, stop) in enumerate([("AAA", 8), ("BBB", 10), ("CCC", 12)]):
        r = make_race(driver=drv, n_laps=n_laps, stop_laps=(stop,))
        r["LapTime"] = pd.to_timedelta(90 + i + rng.normal(0, 0.3, n_laps), unit="s")
        r["Time"] = pd.to_timedelta(r["LapNumber"] * 90 + i * 1.5, unit="s")
        r["Position"] = float(i + 1)
        r["Team"] = "T"
        parts.append(r)
    laps = pd.concat(parts, ignore_index=True)
    laps["total_laps"] = n_laps
    laps["event_name"] = "Test GP"
    weather = pd.DataFrame({
        "Time": pd.to_timedelta(np.arange(0, n_laps * 95, 60), unit="s"),
        "TrackTemp": np.linspace(30, 40, len(np.arange(0, n_laps * 95, 60))),
        "season": 2024, "round": 1,
    })
    return laps, weather


def compute(laps, weather):
    df = labels.add_label(labels.add_pit_events(laps))
    df = features.add_base_features(df, weather)
    return features.add_competitor_features(df)


def test_no_feature_uses_future_laps():
    laps, weather = make_field()
    base = compute(laps, weather)
    t = 9
    # Scramble everything after lap t: lap times, positions, a new stop, weather
    future = laps["LapNumber"] > t
    changed = laps.copy()
    changed.loc[future, "LapTime"] = pd.to_timedelta(120, unit="s")
    changed.loc[future, "Position"] = changed.loc[future, "Position"].map({1.0: 3.0, 2.0: 1.0, 3.0: 2.0})
    changed.loc[changed["LapNumber"] == t + 1, "PitInTime"] = pd.Timedelta(seconds=999)
    w2 = weather.copy()
    w2.loc[w2["Time"] > pd.Timedelta(seconds=t * 90 + 10), "TrackTemp"] = 99.0
    after = compute(changed, w2)

    key = ["Driver", "LapNumber"]
    a = base[base["LapNumber"] <= t].set_index(key)[FEATURES].sort_index()
    b = after[after["LapNumber"] <= t].set_index(key)[FEATURES].sort_index()
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9)


def test_track_status_mapping():
    s = pd.Series(["1", "2", "4", "6", "7", "41", "12"])
    assert features.track_status_category(s).tolist() == [
        "green", "yellow", "sc", "vsc", "vsc", "sc", "yellow"
    ]


def test_gaps_and_pit_count():
    laps, weather = make_field()
    df = compute(laps, weather)
    b = df[(df["Driver"] == "BBB") & (df["LapNumber"] == 5)].iloc[0]
    assert abs(b["gap_ahead"] - 1.5) < 1e-6 and abs(b["gap_behind"] - 1.5) < 1e-6
    a = df[(df["Driver"] == "AAA") & (df["LapNumber"] == 9)].iloc[0]
    assert a["pit_count"] == 1


def test_neighbour_pitted_recently():
    laps, weather = make_field()
    df = compute(laps, weather)
    # AAA (P1) stops at end of lap 8 -> BBB (P2) sees "car ahead pitted" on laps 9..11
    b = df[df["Driver"] == "BBB"].set_index("LapNumber")["ahead_pitted_recently"]
    assert b.loc[8] == 0 and b.loc[9] == 1 and b.loc[11] == 1 and b.loc[12] == 0
