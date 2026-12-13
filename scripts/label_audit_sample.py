"""Make a manual label-audit sheet: a random sample of pit events with the raw lap rows
around each one, so a person can confirm the stop lap and the 3 labeled laps by eye.

Usage:
    python scripts/build_dataset.py          # first
    python scripts/label_audit_sample.py --n 30

Writes data/processed/label_audit.csv. Fill in the `correct` (Y/N) and `notes` columns,
then report the agreement rate in the report's Data section.
"""
import argparse

import pandas as pd

from vpw import config, data, labels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    args = p.parse_args()

    events = pd.read_csv(config.PROCESSED_DIR / "pit_events.csv")
    used = events[~events["race_excluded"]]
    # Include every unusual event, then fill up with random normal tyre stops
    # A few unusual events (pit entries without a tyre change, inferred stops), the rest
    # random normal tyre stops
    unusual_all = used[used["stop_inferred"] | used["non_tyre_pit"]]
    unusual = unusual_all.sample(min(len(unusual_all), max(args.n // 4, 1)), random_state=config.SEED)
    normal = used[used["tyre_stop"] & ~used["stop_inferred"]]
    sample = pd.concat([
        unusual,
        normal.sample(max(args.n - len(unusual), 0), random_state=config.SEED),
    ]).sort_values(["season", "round", "Driver", "LapNumber"])

    raw = labels.add_label(labels.add_pit_events(data.load_raw_laps()))
    cols = ["season", "round", "event_name", "Driver", "LapNumber", "Stint", "Compound",
            "TyreLife", "FreshTyre", "PitInTime", "PitOutTime", "TrackStatus", "tyre_stop",
            "non_tyre_pit", "pit_next3"]
    blocks = []
    for i, ev in enumerate(sample.itertuples(index=False), start=1):
        r = raw[(raw["season"] == ev.season) & (raw["round"] == ev.round) & (raw["Driver"] == ev.Driver)
                & raw["LapNumber"].between(ev.LapNumber - 4, ev.LapNumber + 2)][cols].copy()
        r.insert(0, "audit_id", i)
        r["event_lap"] = ev.LapNumber
        r["correct"] = ""
        r["notes"] = ""
        blocks.append(r)
    out = pd.concat(blocks, ignore_index=True)
    out.to_csv(config.PROCESSED_DIR / "label_audit.csv", index=False)
    print(f"Wrote {len(sample)} events ({len(unusual)} unusual) to "
          f"{config.PROCESSED_DIR / 'label_audit.csv'}")
    print("For each audit_id check: tyres really changed after event_lap (tyre age restarts or "
          "jumps, compound or FreshTyre changes) for a tyre stop, or did NOT change for a "
          "non-tyre pit; and the 3 laps before a tyre stop have pit_next3 = 1.")


if __name__ == "__main__":
    main()
