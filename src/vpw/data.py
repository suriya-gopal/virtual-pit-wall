"""Download race sessions from FastF1 and save one parquet file per race.

Output per race in data/raw/:
    {season}_{round:02d}_laps.parquet     FastF1 session.laps plus season/round/event_name/total_laps
    {season}_{round:02d}_weather.parquet  FastF1 session.weather_data plus season/round

Only race sessions are loaded, without car telemetry (we do not need it), which keeps
downloads small.
"""
from __future__ import annotations

import logging
import multiprocessing
import time

import fastf1
import pandas as pd

from vpw import config

log = logging.getLogger(__name__)


def enable_cache() -> None:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(config.CACHE_DIR))


def race_rounds(season: int) -> pd.DataFrame:
    """Return the season's race schedule (no testing events)."""
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    return schedule[["RoundNumber", "EventName", "EventDate"]]


def _paths(season: int, rnd: int):
    stem = f"{season}_{rnd:02d}"
    return config.RAW_DIR / f"{stem}_laps.parquet", config.RAW_DIR / f"{stem}_weather.parquet"


def download_race(season: int, rnd: int, overwrite: bool = False) -> bool:
    """Download one race and save laps + weather. Returns True if saved or already present."""
    laps_path, weather_path = _paths(season, rnd)
    if laps_path.exists() and weather_path.exists() and not overwrite:
        return True

    session = fastf1.get_session(season, rnd, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=False)

    laps = pd.DataFrame(session.laps).copy()
    if laps.empty:
        log.warning("No laps for %s round %s", season, rnd)
        return False
    laps["season"] = season
    laps["round"] = rnd
    laps["event_name"] = session.event["EventName"]
    laps["total_laps"] = getattr(session, "total_laps", None)

    weather = pd.DataFrame(session.weather_data).copy()
    weather["season"] = season
    weather["round"] = rnd

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    laps.to_parquet(laps_path, index=False)
    weather.to_parquet(weather_path, index=False)
    return True


def _download_race_child(season: int, rnd: int, overwrite: bool) -> None:
    """Entry point for the child process: one race, then exit (0 = ok, 2 = empty)."""
    enable_cache()
    ok = download_race(season, rnd, overwrite=overwrite)
    raise SystemExit(0 if ok else 2)


def download_race_with_timeout(
    season: int,
    rnd: int,
    overwrite: bool = False,
    timeout_s: int = 240,
    retries: int = 4,
    retry_wait_s: int = 30,
) -> str:
    """Download one race in a separate process, killing and retrying it if it hangs.

    F1's servers sometimes leave a request hanging forever, and FastF1 waits on it.
    Running each race in its own process lets us enforce a time limit. Parts already
    fetched stay in the FastF1 cache, so a retry resumes instead of starting over.
    Returns "ok", "empty" or "failed".
    """
    laps_path, weather_path = _paths(season, rnd)
    if laps_path.exists() and weather_path.exists() and not overwrite:
        return "ok"

    ctx = multiprocessing.get_context("spawn")
    for attempt in range(1, retries + 1):
        proc = ctx.Process(target=_download_race_child, args=(season, rnd, overwrite))
        proc.start()
        proc.join(timeout_s)
        if proc.is_alive():
            proc.terminate()
            proc.join()
            print(f"{season} round {rnd}: hung for {timeout_s}s, retry {attempt}/{retries} "
                  f"after {retry_wait_s}s")
            time.sleep(retry_wait_s)
            continue
        if proc.exitcode == 0:
            return "ok"
        if proc.exitcode == 2:
            return "empty"
        print(f"{season} round {rnd}: error (exit code {proc.exitcode}), "
              f"retry {attempt}/{retries} after {retry_wait_s}s")
        time.sleep(retry_wait_s)
    return "failed"


def download_season(
    season: int, overwrite: bool = False, pause_s: int = 5, timeout_s: int = 240
) -> list[int]:
    """Download every race of a season. Returns the rounds that failed."""
    failed = []
    for rnd in race_rounds(season)["RoundNumber"].tolist():
        rnd = int(rnd)
        already = all(p.exists() for p in _paths(season, rnd)) and not overwrite
        status = download_race_with_timeout(season, rnd, overwrite, timeout_s=timeout_s)
        print(f"{season} round {rnd}: {status}{' (already saved)' if already else ''}")
        if status != "ok":
            failed.append(rnd)
        if not already:
            time.sleep(pause_s)  # be gentle with F1's servers to avoid throttling
    return failed


def load_raw_laps(seasons: list[int] | None = None) -> pd.DataFrame:
    """Concatenate saved lap files for the given seasons."""
    seasons = seasons or config.ALL_SEASONS
    files = sorted(
        p for p in config.RAW_DIR.glob("*_laps.parquet") if int(p.name[:4]) in seasons
    )
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def load_raw_weather(seasons: list[int] | None = None) -> pd.DataFrame:
    seasons = seasons or config.ALL_SEASONS
    files = sorted(
        p for p in config.RAW_DIR.glob("*_weather.parquet") if int(p.name[:4]) in seasons
    )
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
