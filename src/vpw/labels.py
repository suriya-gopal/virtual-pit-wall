"""Pit labels and eligibility filtering. Spec: docs/spec.md sections 2 and 3.

FastF1 conventions:
- `PitInTime` on lap t  -> the driver entered the pit lane at the END of lap t.
- `PitOutTime` on lap t -> the driver left the pits during lap t (an out-lap).

What we found in the raw data (2022 to 2025, 92 races) and how we handle it:
1. Tyre stops with NO `PitInTime` (18 cases): the stint number goes up but no pit entry
   was recorded. We infer the stop at the last lap of the old stint.
2. Pit entries WITHOUT a tyre change (drive-through / stop-go penalties, retirements, and
   pit-lane passes under the safety car or red flag): `TyreLife` keeps counting. FastF1
   often increments the stint number on these anyway (272 cases), so a stop counts only
   with evidence of a different set: tyre age breaks its +1-per-lap count, the compound
   changes (or the new/used flag changes when tyre age is missing), or the stint goes up
   under green-flag running
   (pit-lane passes only happen under safety car / red flag). This keeps real stops onto
   a used set of the same compound (e.g. Sainz, Mexico 2025: used softs aged 14). These are not tyre stops,
   so they are not positive labels, but their in/out laps are still not eligible.
4. A pit entry on a driver's final recorded lap before the race ended (e.g. Leclerc,
   Dutch GP 2025, lap 52: new tyres, then a crash right after the pit exit). With no
   later laps we cannot confirm the tyre change, so windows ending in such a stop are
   marked `stop_unverified` and excluded rather than labeled 0. (Found by the Jolpica
   cross-check: 307/308 stops agreed, this was the one difference.)
3. Stint/tyre data that updates several laps late after a recorded stop (e.g. Miami 2025,
   where the field pitted under the VSC on lap 28 but stint/compound/TyreLife only change
   on lap 33). We look up to 5 laps ahead for the stint change, and mark the laps in
   between as `stale_tyre_data` (their tyre age/compound are wrong), which are excluded.

Output columns added by `add_pit_events`:
    pit_in           any pit-lane entry at the end of this lap (recorded)
    tyre_stop        a tyre-changing stop at the end of this lap (recorded or inferred)
    stop_inferred    tyre_stop that had no PitInTime record (data-quality flag)
    non_tyre_pit     pit entry without a tyre change (penalty, retirement, ...)
    pit_out          this lap is an out-lap
    stale_tyre_data  tyre columns not yet updated after a recorded stop (excluded)
`add_label` adds `pit_next3`. `eligibility_mask` returns which rows are prediction points.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vpw import config

KEYS = ["season", "round", "Driver"]
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}


def _sorted(laps: pd.DataFrame) -> pd.DataFrame:
    return laps.sort_values(KEYS + ["LapNumber"]).reset_index(drop=True)


def _tyre_evidence(tl, comp, fresh, stint, pit_in, green, lookahead):
    """Per driver-race arrays -> (tyre_change_k, green_stint_up) for each lap t.

    tyre_change_k[t] = first k in 1..lookahead where the tyre columns show a different set
    than lap t (age breaks its +1 count, compound changes, or new/used flag changes),
    only looking at laps before the next pit entry; 0 if none.
    green_stint_up[t] = the stint number goes up on the next lap and laps t, t+1 are
    green-flag (pit-lane passes only happen under safety car / red flag).
    """
    n = len(tl)
    change_k = np.zeros(n, dtype=int)
    green_up = np.zeros(n, dtype=bool)
    for t in range(n):
        for k in range(1, lookahead + 1):
            j = t + k
            if j >= n:
                break
            if k > 1 and pit_in[j - 1]:
                break  # another pit entry in between: that one owns later changes
            age_break = (not np.isnan(tl[t]) and not np.isnan(tl[j]) and tl[j] != tl[t] + k)
            comp_change = comp[t] is not None and comp[j] is not None and comp[j] != comp[t]
            # The new/used flag is glitchy (e.g. a 52-lap-old set marked "new"), so it only
            # counts when tyre age is missing and cannot be compared
            ages_missing = np.isnan(tl[t]) or np.isnan(tl[j])
            fresh_change = (ages_missing and fresh[t] is not None and fresh[j] is not None
                            and fresh[j] != fresh[t])
            if age_break or comp_change or fresh_change:
                change_k[t] = k
                break
        if t + 1 < n and not np.isnan(stint[t]) and not np.isnan(stint[t + 1]):
            green_up[t] = stint[t + 1] > stint[t] and green[t] and green[t + 1]
    return change_k, green_up


def add_pit_events(laps: pd.DataFrame, lookahead: int = 5) -> pd.DataFrame:
    """Add pit_in, tyre_stop, stop_inferred, non_tyre_pit, stop_unverified, pit_out and
    stale_tyre_data columns."""
    df = _sorted(laps)
    df["pit_in"] = df["PitInTime"].notna()
    df["pit_out"] = df["PitOutTime"].notna() & (df["LapNumber"] > 1)
    status = df["TrackStatus"].astype(str)
    green = ~(status.str.contains("4") | status.str.contains("5") |
              status.str.contains("6") | status.str.contains("7"))
    fresh_col = df["FreshTyre"] if "FreshTyre" in df else pd.Series(None, index=df.index)

    change_k = np.zeros(len(df), dtype=int)
    green_up = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby(KEYS, sort=False).indices.items():
        ck, gu = _tyre_evidence(
            df["TyreLife"].values[idx].astype(float),
            [c if isinstance(c, str) else None for c in df["Compound"].values[idx]],
            [None if pd.isna(f) else bool(f) for f in fresh_col.values[idx]],
            df["Stint"].values[idx].astype(float),
            df["pit_in"].values[idx],
            green.values[idx],
            lookahead,
        )
        change_k[idx], green_up[idx] = ck, gu
    df["_change_k"] = change_k

    g = df.groupby(KEYS, sort=False)
    is_last_lap = g["LapNumber"].shift(-1).isna()

    # Case A: recorded pit entry followed by a different set of tyres, or a stint change
    # under green-flag running
    recorded_stop = df["pit_in"] & ((change_k > 0) | green_up)

    # Case B: tyres change on the next lap with no pit entry recorded nearby
    pit_near = df["pit_in"] | g["pit_in"].shift(-1, fill_value=False)
    for k in range(1, lookahead + 1):
        pit_near = pit_near | g["pit_in"].shift(k, fill_value=False)
    next_stint = g["Stint"].shift(-1)
    stint_up_next = next_stint.notna() & (next_stint > df["Stint"])
    inferred_stop = stint_up_next & (change_k == 1) & ~pit_near

    df["tyre_stop"] = recorded_stop | inferred_stop
    df["stop_inferred"] = inferred_stop
    df["non_tyre_pit"] = df["pit_in"] & ~recorded_stop & ~is_last_lap
    # Pit entry on the final recorded lap, race not over: tyre change cannot be verified
    race_not_over = df["LapNumber"] < df["total_laps"] if "total_laps" in df else True
    df["stop_unverified"] = df["pit_in"] & ~recorded_stop & is_last_lap & race_not_over
    # An inferred stop's next lap is effectively an out-lap
    df["pit_out"] = df["pit_out"] | g["stop_inferred"].shift(1, fill_value=False)

    # Stale tyre data: a recorded stop whose tyre columns only change k > 1 laps later
    # (e.g. Miami 2025): laps t+1 .. t+k-1 still show the old set
    lag = pd.Series(np.where(recorded_stop, change_k, 0), index=df.index)
    stop_lap = df["LapNumber"].where(recorded_stop & (lag > 1))
    by = [df[k] for k in KEYS]
    last_lag_stop = stop_lap.groupby(by, sort=False).ffill()
    last_lag = lag.where(recorded_stop & (lag > 1)).groupby(by, sort=False).ffill()
    since = df["LapNumber"] - last_lag_stop
    df["stale_tyre_data"] = (since >= 1) & (since < last_lag)
    return df.drop(columns="_change_k")


def add_label(laps: pd.DataFrame, horizon: int = config.HORIZON) -> pd.DataFrame:
    """Add `pit_next3`: 1 if a tyre stop happens at the end of lap t+1 .. t+horizon.

    This is the ONLY place in the project allowed to look at future laps.
    Also adds `window_complete`: the driver completed laps up to t+horizon, or made the
    stop inside the window (so the label is known even if they retire afterwards).
    """
    df = laps.copy()
    g = df.groupby(KEYS, sort=False)
    future_stop = pd.concat(
        [g["tyre_stop"].shift(-k, fill_value=False) for k in range(1, horizon + 1)], axis=1
    )
    df["pit_next3"] = future_stop.any(axis=1).astype(int)

    last_lap = g["LapNumber"].transform("max")
    df["window_complete"] = (df["LapNumber"] + horizon <= last_lap) | (df["pit_next3"] == 1)
    if "stop_unverified" in df:
        unverified_ahead = pd.concat(
            [g["stop_unverified"].shift(-k, fill_value=False) for k in range(1, horizon + 1)], axis=1
        ).any(axis=1)
        df["window_complete"] = df["window_complete"] & ~unverified_ahead
    return df


def red_flag_in_window(laps: pd.DataFrame, horizon: int = config.HORIZON) -> pd.Series:
    """True if lap t or any lap t+1..t+horizon has a red flag (TrackStatus code 5)."""
    red = laps["TrackStatus"].astype(str).str.contains("5")
    g = red.groupby([laps[k] for k in KEYS], sort=False)
    window = pd.concat([red] + [g.shift(-k, fill_value=False) for k in range(1, horizon + 1)], axis=1)
    return window.any(axis=1)


def wet_races(laps: pd.DataFrame) -> set[tuple[int, int]]:
    """(season, round) of races where anyone used intermediate or wet tyres."""
    used = laps.groupby(["season", "round"])["Compound"].apply(lambda c: c.isin(WET_COMPOUNDS).any())
    return set(used[used].index)


def excluded_race(laps: pd.DataFrame) -> pd.Series:
    """True for rows in a wet race or a race with known-bad tyre data."""
    bad = wet_races(laps) | set(config.DATA_QUALITY_EXCLUDED)
    return pd.Series([(s, r) in bad for s, r in zip(laps["season"], laps["round"])], index=laps.index)


def eligibility_mask(laps: pd.DataFrame) -> pd.Series:
    """Rows that are valid prediction points (spec section 3)."""
    wet = wet_races(laps) | set(config.DATA_QUALITY_EXCLUDED)
    race_is_wet = pd.Series(
        [(s, r) in wet for s, r in zip(laps["season"], laps["round"])], index=laps.index
    )
    return (
        ~race_is_wet
        & (laps["LapNumber"] >= 2)
        & ~laps["pit_in"]
        & ~laps["tyre_stop"]
        & ~laps["pit_out"]
        & ~laps["stale_tyre_data"]
        & laps["window_complete"]
        & ~red_flag_in_window(laps)
        & laps["Compound"].isin(config.DRY_COMPOUNDS)
        & laps["TyreLife"].notna()
    )


def exclusion_report(laps: pd.DataFrame) -> pd.Series:
    """How many rows each rule removes (on its own), for the report's data section."""
    wet = wet_races(laps)
    race_is_wet = pd.Series(
        [(s, r) in wet for s, r in zip(laps["season"], laps["round"])], index=laps.index
    )
    return pd.Series({
        "all driver-laps": len(laps),
        "wet race": int(race_is_wet.sum()),
        "race with bad tyre data (Miami 2025)": int(
            pd.Series([(s, r) in config.DATA_QUALITY_EXCLUDED for s, r in zip(laps["season"], laps["round"])]).sum()
        ),
        "lap 1": int((laps["LapNumber"] < 2).sum()),
        "pit-in or stop lap": int((laps["pit_in"] | laps["tyre_stop"]).sum()),
        "out-lap": int(laps["pit_out"].sum()),
        "stale tyre data after a stop": int(laps["stale_tyre_data"].sum()),
        "3-lap window not observable": int((~laps["window_complete"]).sum()),
        "red flag in window": int(red_flag_in_window(laps).sum()),
        "missing / non-dry compound or tyre age": int(
            (~laps["Compound"].isin(config.DRY_COMPOUNDS) | laps["TyreLife"].isna()).sum()
        ),
    })
