"""Feature engineering. Spec: docs/spec.md section 4.

Every feature uses only information available at the END of lap t (the prediction point).
Rolling windows end at lap t; nothing uses shift(-k). See docs/spec.md section 4 and tests/test_features.py.

Input: laps after labels.add_pit_events (needs tyre_stop, pit_in, pit_out columns).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["season", "round", "Driver"]


def _seconds(td: pd.Series) -> pd.Series:
    return td.dt.total_seconds()


def track_status_category(code: pd.Series) -> pd.Series:
    """Map FastF1 TrackStatus codes seen during lap t to one category.

    Codes: 1 green, 2 yellow, 4 safety car, 5 red, 6/7 virtual safety car (deploying/ending).
    A lap can carry several codes (e.g. "41"); the most severe wins.
    Known at end of lap t: it is the status during lap t.
    """
    s = code.astype(str)
    out = pd.Series("green", index=code.index)
    out[s.str.contains("2")] = "yellow"
    out[s.str.contains("6") | s.str.contains("7")] = "vsc"
    out[s.str.contains("4")] = "sc"
    return out


def add_base_features(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Proposal feature set. Adds:

    tyre_age, compound, last_lap_time, recent_pace_mean, pace_trend, stint_pace_delta,
    lap, laps_remaining, race_progress, position, pit_count, track_temp, track_status,
    circuit.
    """
    df = laps.sort_values(KEYS + ["LapNumber"]).reset_index(drop=True).copy()
    g = df.groupby(KEYS, sort=False)

    df["tyre_age"] = df["TyreLife"]
    df["compound"] = df["Compound"]
    df["lap"] = df["LapNumber"]
    df["laps_remaining"] = df["total_laps"] - df["LapNumber"]
    df["race_progress"] = df["LapNumber"] / df["total_laps"]
    df["position"] = df["Position"]
    df["circuit"] = df["event_name"]
    df["team"] = df["Team"]
    df["track_status"] = track_status_category(df["TrackStatus"])

    # Stops completed up to and including lap t
    df["pit_count"] = g["tyre_stop"].cumsum().astype(float)

    # Lap times: ignore in/out laps and non-green laps for pace features
    lt = _seconds(df["LapTime"])
    df["last_lap_time"] = lt
    clean = lt.where(~df["pit_in"] & ~df["pit_out"] & (df["track_status"] == "green"))
    stint_id = df["pit_count"]  # changes right after each stop
    gs = clean.groupby([df[k] for k in KEYS] + [stint_id], sort=False)

    df["recent_pace_mean"] = gs.transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["pace_trend"] = gs.transform(_rolling_slope)
    # Degradation signal: how much slower than the best clean lap of this stint so far
    stint_best = gs.transform(lambda s: s.expanding(min_periods=1).min())
    df["stint_pace_delta"] = df["recent_pace_mean"] - stint_best

    # Most recent track temperature at or before the end of lap t
    df = _merge_track_temp(df, weather)
    return df


def _rolling_slope(s: pd.Series, window: int = 5) -> pd.Series:
    """Least-squares slope (seconds per lap) of the last `window` clean laps, ending at t."""
    def slope(y: np.ndarray) -> float:
        mask = ~np.isnan(y)
        if mask.sum() < 3:
            return np.nan
        x = np.arange(len(y))[mask]
        return float(np.polyfit(x, y[mask], 1)[0])
    return s.rolling(window, min_periods=1).apply(slope, raw=True)


def _merge_track_temp(df: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    out = []
    w = weather.dropna(subset=["Time"]).sort_values("Time").copy()
    w["Time"] = w["Time"].astype("timedelta64[ns]")
    for (season, rnd), part in df.groupby(["season", "round"], sort=False):
        part = part.copy()
        part["_t"] = part["Time"].astype("timedelta64[ns]")
        wr = w[(w["season"] == season) & (w["round"] == rnd)][["Time", "TrackTemp"]]
        has_t = part["_t"].notna()
        merged = pd.merge_asof(
            part.loc[has_t].sort_values("_t"), wr.rename(columns={"Time": "_t"}),
            on="_t", direction="backward",
        )
        part = pd.concat([merged, part.loc[~has_t]], ignore_index=True)
        out.append(part.drop(columns="_t"))
    df = pd.concat(out, ignore_index=True).rename(columns={"TrackTemp": "track_temp"})
    return df.sort_values(KEYS + ["LapNumber"]).reset_index(drop=True)


def add_competitor_features(df: pd.DataFrame, recent: int = 3) -> pd.DataFrame:
    """TA suggestion: react to nearby cars. Adds:

    gap_ahead, gap_behind   seconds to the car one position ahead/behind at the end of lap t
                            (difference in lap-end session time on the same lap)
    ahead_pitted_recently   the car that was directly ahead at lap t-recent made a tyre stop
                            at the end of one of laps t-recent .. t-1 (undercut threat / cover)
    behind_pitted_recently  same for the car directly behind
    field_stops_last2       tyre stops by the whole field at the end of laps t-2 and t-1
                            (pit "waves", e.g. under a safety car)
    Stops at the end of lap t itself are NOT used: a car behind enters the pits after we
    cross the line, so that information is not yet available at our prediction point.
    """
    df = df.copy()
    end_s = _seconds(df["Time"])
    race = ["season", "round"]

    # Gaps: same race, same lap, neighbouring positions
    pos = df[race + ["LapNumber", "Position", "Driver"]].assign(end_s=end_s)
    k = race + ["LapNumber", "Position"]
    ahead = pos.assign(Position=pos["Position"] + 1)[k + ["end_s"]].drop_duplicates(subset=k)
    behind = pos.assign(Position=pos["Position"] - 1)[k + ["end_s"]].drop_duplicates(subset=k)
    df["_end_s"] = end_s
    df = df.merge(ahead.rename(columns={"end_s": "_ahead_s"}), on=k, how="left")
    df = df.merge(behind.rename(columns={"end_s": "_behind_s"}), on=k, how="left")
    df["gap_ahead"] = df["_end_s"] - df["_ahead_s"]
    df["gap_behind"] = df["_behind_s"] - df["_end_s"]

    # Who was directly ahead/behind `recent` laps ago, and did they stop since then?
    stops = df[race + ["Driver", "LapNumber", "tyre_stop"]]
    stop_laps = stops[stops["tyre_stop"]][race + ["Driver", "LapNumber"]]

    def neighbour_pitted(offset: int) -> pd.Series:
        past = df[race + ["Driver", "LapNumber", "Position"]].copy()
        past["LapNumber"] = past["LapNumber"] + recent
        nb = df[race + ["LapNumber", "Position", "Driver"]].rename(columns={"Driver": "_nb"})
        nb["LapNumber"] = nb["LapNumber"] + recent
        nb["Position"] = nb["Position"] + offset
        m = past.merge(nb, on=race + ["LapNumber", "Position"], how="left")
        m = m[race + ["Driver", "LapNumber", "_nb"]].dropna(subset=["_nb"])
        cand = m.merge(stop_laps.rename(columns={"Driver": "_nb", "LapNumber": "_stop_lap"}),
                       on=race + ["_nb"], how="inner")
        hit = cand[(cand["_stop_lap"] >= cand["LapNumber"] - recent) & (cand["_stop_lap"] < cand["LapNumber"])]
        hit = hit[race + ["Driver", "LapNumber"]].drop_duplicates().assign(_hit=1)
        res = df[race + ["Driver", "LapNumber"]].merge(hit, on=race + ["Driver", "LapNumber"], how="left")
        return res["_hit"].fillna(0).astype(int).values

    df["ahead_pitted_recently"] = neighbour_pitted(1)
    df["behind_pitted_recently"] = neighbour_pitted(-1)

    per_lap = df.groupby(race + ["LapNumber"])["tyre_stop"].sum().rename("_stops").reset_index()
    prev1 = per_lap.assign(LapNumber=per_lap["LapNumber"] + 1)
    prev2 = per_lap.assign(LapNumber=per_lap["LapNumber"] + 2).rename(columns={"_stops": "_stops_prev"})
    df = df.merge(prev1, on=race + ["LapNumber"], how="left").merge(prev2, on=race + ["LapNumber"], how="left")
    df["field_stops_last2"] = df["_stops"].fillna(0) + df["_stops_prev"].fillna(0)

    return df.drop(columns=["_end_s", "_ahead_s", "_behind_s", "_stops", "_stops_prev"])
