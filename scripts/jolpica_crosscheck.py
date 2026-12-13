"""Cross-check our FastF1-derived tyre stops against Jolpica (Ergast successor) pit-stop records.

Jolpica keeps its own pit-stop table (driver, stop number, lap). We compare stop laps
per driver for the chosen races and report how many agree exactly, within one lap, or
are missing on either side. Free API, no login. Run on a machine with internet access.

Usage:
    python scripts/build_dataset.py              # first
    python scripts/jolpica_crosscheck.py         # test races (2025 rounds 13 to 24)
    python scripts/jolpica_crosscheck.py --split val

Writes data/processed/jolpica_crosscheck.csv (one row per stop) and prints a summary.
"""
import argparse
import json
import time

import pandas as pd
import requests

from vpw import config

API = "https://api.jolpi.ca/ergast/f1"


CACHE = config.DATA_DIR / "jolpica_cache"


def get_json(url: str, retries: int = 8) -> dict:
    """GET with a disk cache and patient retries (Jolpica rate-limits bursts with HTTP 429)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE / (url.split("/f1/")[1].replace("/", "_").replace("?", "_") + ".json")
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    for attempt in range(retries):
        r = requests.get(url, timeout=30)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 0)) or min(15 * 2 ** attempt, 300)
            print(f"  rate limited by Jolpica, waiting {wait}s (attempt {attempt + 1}/{retries})")
            time.sleep(wait)
            continue
        r.raise_for_status()
        cache_file.write_text(r.text)
        time.sleep(1.5)  # stay well under Jolpica's burst limit
        return r.json()
    raise SystemExit("Jolpica kept rate-limiting. Wait a few minutes and re-run; finished races are cached.")


def jolpica_stops(season: int, rnd: int) -> pd.DataFrame:
    drivers = get_json(f"{API}/{season}/{rnd}/drivers.json?limit=100")
    code = {d["driverId"]: d.get("code") for d in drivers["MRData"]["DriverTable"]["Drivers"]}
    data = get_json(f"{API}/{season}/{rnd}/pitstops.json?limit=200")
    races = data["MRData"]["RaceTable"]["Races"]
    stops = races[0]["PitStops"] if races else []
    return pd.DataFrame([
        {"Driver": code.get(s["driverId"], s["driverId"]), "lap": int(s["lap"])} for s in stops
    ])


def match(ours: pd.Series, theirs: pd.Series) -> list[dict]:
    """Greedy one-to-one matching of stop laps for one driver: exact first, then +/-1."""
    ours, theirs = sorted(ours), sorted(theirs)
    rows, left = [], list(theirs)
    for lap in ours:
        if lap in left:
            left.remove(lap)
            rows.append({"our_lap": lap, "jolpica_lap": lap, "result": "exact"})
        elif lap - 1 in left or lap + 1 in left:
            j = lap - 1 if lap - 1 in left else lap + 1
            left.remove(j)
            rows.append({"our_lap": lap, "jolpica_lap": j, "result": "within 1 lap"})
        else:
            rows.append({"our_lap": lap, "jolpica_lap": None, "result": "only in FastF1"})
    rows += [{"our_lap": None, "jolpica_lap": j, "result": "only in Jolpica"} for j in left]
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = p.parse_args()

    events = pd.read_csv(config.PROCESSED_DIR / "pit_events.csv")
    events = events[(events["split"] == args.split) & ~events["race_excluded"]]
    ours_all = events[events["tyre_stop"]]

    out = []
    for (season, rnd), ours in ours_all.groupby(["season", "round"]):
        theirs = jolpica_stops(int(season), int(rnd))
        print(f"{season} round {rnd}: FastF1 {len(ours)} stops, Jolpica {len(theirs)} stops")
        drivers = set(ours["Driver"]) | set(theirs["Driver"] if len(theirs) else [])
        for d in sorted(drivers):
            o = ours.loc[ours["Driver"] == d, "LapNumber"].astype(int)
            t = theirs.loc[theirs["Driver"] == d, "lap"] if len(theirs) else pd.Series(dtype=int)
            for r in match(o, t):
                out.append({"season": season, "round": rnd, "Driver": d, **r})

    df = pd.DataFrame(out)
    df.to_csv(config.PROCESSED_DIR / "jolpica_crosscheck.csv", index=False)
    counts = df["result"].value_counts()
    matched = counts.get("exact", 0) + counts.get("within 1 lap", 0)
    print("\n" + counts.to_string())
    print(f"\nAgreement: {matched}/{len(df)} = {matched / len(df):.1%} of all stops in either source")
    print("Note: Jolpica may list drive-through/stop-go penalties as stops; check 'only in Jolpica' rows.")


if __name__ == "__main__":
    main()
