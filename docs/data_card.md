# Data card: Virtual Pit Wall

## What the data is
One row per driver per completed lap in Formula 1 races, with features known at the end of
that lap and a label `pit_next3` (1 if the driver makes a tyre-changing pit stop at the end of
one of the next three laps). Built by us from raw race timing records; not an existing ML dataset.

## Source
- **FastF1** Python library (https://github.com/theOehrly/Fast-F1), which reads Formula 1's official
  live-timing feed. Race sessions only: lap timing, tyre compound and age, pit entry/exit times,
  track status, positions, weather. Since October 2026 this feed requires an F1 account sign-in.
- **Jolpica F1 API** (https://api.jolpi.ca, successor to Ergast), used only to cross-check pit stops.

## Coverage
92 races, 2022 to 2025 (2022 onward because of the 2022 car and tyre regulation change).

| Split | Races | Rows | Positive rate | Tyre stops |
|---|---|---|---|---|
| Train (2022 to 2024) | 59 | 55,479 | 10.0% | 2,020 |
| Validation (2025 rounds 1 to 12) | 9 | 9,157 | 9.4% | 302 |
| Test (2025 rounds 13 to 24) | 11 | 11,123 | 7.8% | 307 |

Splits are by whole race and by time. The test races were fixed before modeling and used once.

## How labels are built (`src/vpw/labels.py`)
- A tyre stop is a recorded pit entry followed by evidence of a different tyre set: tyre age
  breaks its +1-per-lap count, the compound changes (new/used flag only if age is missing), or the
  stint number goes up under green-flag running. Pit-lane passes under safety car/red flag that only
  bump the stint number are not stops.
- Tyre changes with no recorded pit entry are inferred from the tyre data.
- Pit entries without a tyre change (drive-throughs, retirements) are not stops.

## Rows excluded
Wet races (12), Miami 2025 (broken tyre data), lap 1, pit-in and out-laps, laps whose tyre data had
not updated yet after a stop, windows not fully observable (race end, retirement), red flag in the
window, windows ending in a pit entry whose tyre change cannot be verified. 101,290 driver-laps ->
75,759 rows.

## Quality checks
- Jolpica cross-check on test races: 307 of 308 stops match on the exact lap (99.7%).
- Audit of 30 sampled pit events against raw timing rows: 30/30 correct.
- Unit tests for labels and a leakage test for features (`tests/`).

## How to regenerate
```bash
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py      # needs an F1 account sign-in
python scripts/build_dataset.py      # writes data/processed/table.parquet
```
Raw data is not redistributed because it comes from F1's account-gated timing feed.
