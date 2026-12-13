"""Build the modeling table: raw laps -> pit events -> labels -> features -> eligible rows -> split.

Output: data/processed/table.parquet, one row per eligible driver-lap, with columns
    season, round, event_name, driver, team, lap, <features>, pit_next3, split
plus data/processed/data_summary.csv (row counts per split, positives, stops, exclusions).
"""
from __future__ import annotations

import pandas as pd

from vpw import config, data, features, labels

ID_COLS = ["season", "round", "event_name", "driver", "lap"]


def assign_split(df: pd.DataFrame) -> pd.Series:
    split = pd.Series(pd.NA, index=df.index, dtype="object")
    split[df["season"].isin(config.TRAIN_SEASONS)] = "train"
    is_eval = df["season"] == config.EVAL_SEASON
    split[is_eval & df["round"].isin(config.VAL_ROUNDS_2025)] = "val"
    split[is_eval & df["round"].isin(config.TEST_ROUNDS_2025)] = "test"
    return split


def load_split(name: str, allow_test: bool = False) -> pd.DataFrame:
    if name == "test" and not allow_test:
        raise PermissionError(
            "Test set is locked. Pass allow_test=True only for the final test run."
        )
    df = pd.read_parquet(config.PROCESSED_DIR / "table.parquet")
    return df[df["split"] == name].reset_index(drop=True)


def build_all_laps() -> pd.DataFrame:
    """Every driver-lap with pit events, labels, eligibility and all features (no filtering)."""
    laps = data.load_raw_laps()
    weather = data.load_raw_weather()
    laps = labels.add_pit_events(laps)
    laps = labels.add_label(laps)
    laps = features.add_base_features(laps, weather)
    laps = features.add_competitor_features(laps)
    laps["eligible"] = labels.eligibility_mask(laps)
    laps["split"] = assign_split(laps)
    return laps


def build_table() -> pd.DataFrame:
    all_laps = build_all_laps()
    feature_cols = sorted(set(sum(config.FEATURE_SETS.values(), [])))
    table = all_laps[all_laps["eligible"]].rename(columns={"Driver": "driver"})
    cols = ID_COLS + ["team"] + [c for c in feature_cols if c not in ID_COLS + ["team"]]
    table = table[cols + ["pit_next3", "split"]]
    table = table.reset_index(drop=True)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.PROCESSED_DIR / "table.parquet", index=False)
    summary(all_laps, table).to_csv(config.PROCESSED_DIR / "data_summary.csv")
    labels.exclusion_report(all_laps).to_csv(config.PROCESSED_DIR / "exclusions.csv", header=["rows"])
    all_laps["race_excluded"] = labels.excluded_race(all_laps)
    stops = all_laps[all_laps["tyre_stop"] | all_laps["non_tyre_pit"]]
    stops[["race_excluded", "season", "round", "event_name", "Driver", "LapNumber", "tyre_stop", "stop_inferred",
           "non_tyre_pit", "Stint", "Compound", "TyreLife", "split"]].to_csv(
        config.PROCESSED_DIR / "pit_events.csv", index=False)
    return table


def summary(all_laps: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Counts per split: races, rows, positive rows, positive rate, tyre stops."""
    dry = all_laps[~labels.excluded_race(all_laps)]
    rows = []
    for name in ["train", "val", "test"]:
        t = table[table["split"] == name]
        d = dry[dry["split"] == name]
        rows.append({
            "split": name,
            "races used": t.groupby(["season", "round"]).ngroups,
            "eligible rows": len(t),
            "positive rows": int(t["pit_next3"].sum()),
            "positive rate": round(t["pit_next3"].mean(), 4) if len(t) else None,
            "tyre stops": int(d["tyre_stop"].sum()),
            "of which inferred (no PitInTime)": int(d["stop_inferred"].sum()),
            "non-tyre pit entries": int(d["non_tyre_pit"].sum()),
            "laps with stale tyre data": int(d["stale_tyre_data"].sum()),
        })
    return pd.DataFrame(rows).set_index("split")
