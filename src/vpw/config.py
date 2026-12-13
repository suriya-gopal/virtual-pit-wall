"""Project-wide constants: paths, seasons, splits, feature sets."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"        # FastF1 HTTP cache
RAW_DIR = DATA_DIR / "raw"            # one parquet per race (laps, weather)
PROCESSED_DIR = DATA_DIR / "processed"  # modeling table

SEED = 441

TRAIN_SEASONS = [2022, 2023, 2024]
EVAL_SEASON = 2025
# Proposal: first half of 2025 = validation, second half = test.
# Confirm the round count after downloading the 2025 schedule.
VAL_ROUNDS_2025 = list(range(1, 13))
TEST_ROUNDS_2025 = list(range(13, 25))

ALL_SEASONS = TRAIN_SEASONS + [EVAL_SEASON]

HORIZON = 3  # predict a pit entry within laps t+1 .. t+HORIZON

DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}

# Races dropped because FastF1's tyre data is unreliable (found during the label audit).
# (season, round): reason
DATA_QUALITY_EXCLUDED = {
    (2025, 6): "Miami 2025: stint/compound/TyreLife update on lap 33 for drivers who pitted "
               "on laps 25 to 28, so tyre age and stop laps are wrong for several laps",
}

_FULL = [
    "tyre_age", "compound", "last_lap_time", "recent_pace_mean", "pace_trend",
    "stint_pace_delta", "lap", "laps_remaining", "race_progress", "position",
    "pit_count", "track_temp", "track_status", "circuit",
]
_COMPETITOR = [
    "team", "gap_ahead", "gap_behind", "ahead_pitted_recently",
    "behind_pitted_recently", "field_stops_last2",
]
FEATURE_SETS = {
    "tyre_only": ["tyre_age", "compound"],
    "full": _FULL,
    # Nearby-car features: reacting to rivals (undercut/overcut) and team strategy habits
    "full_competitor": _FULL + _COMPETITOR,
}

CATEGORICAL = ["compound", "track_status", "circuit", "team"]
