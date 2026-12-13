# Design notes

The main choices behind the data, labels, features, models and evaluation, and the reasons
for each.

## Data

- **Seasons 2022 to 2025, race sessions only.** 2022 introduced new car and tyre regulations
  (ground-effect cars, 18-inch tyres), so these four seasons form one consistent era.
- **Splits by whole race and by time.** Train on 2022 to 2024, validate on 2025 rounds 1 to 12,
  test on 2025 rounds 13 to 24. A race never appears in two splits, and the model is always
  tested on later races than it learned from.
- **Dry races only.** The 12 races where anyone used intermediate or wet tyres are dropped.
- **Miami 2025 is dropped.** Drivers who pitted on laps 25 to 28 all show their tyre change on
  lap 33, so tyre ages and stop laps in that race are unreliable.
- **Downloading.** FastF1 (3.10) needs an F1 account sign-in for timing data, and F1's servers
  occasionally leave a request hanging. The downloader runs each race in its own process with a
  time limit and automatic retries.

## Labels

- **Positive label:** a tyre-changing stop at the end of lap t+1, t+2 or t+3. The application is
  about tyre strategy, so penalties and retirements are not counted.
- **What counts as a tyre stop.** A recorded pit entry followed by evidence of a different set:
  tyre age breaks its +1-per-lap count, the compound changes (the new/used flag is used only when
  tyre age is missing), or the stint number goes up under green-flag running. FastF1 also bumps
  the stint number when cars only drive through the pit lane under a safety car or red flag
  (for example Canada 2025 laps 67 to 69, Qatar 2024 laps 36 to 37, Brazil 2023 lap 1); those
  are not stops.
- **Missing pit records.** A tyre change with no recorded pit entry nearby is inferred from the
  tyre data.
- **Pit entries without a tyre change** (drive-throughs, retirements) are not positives, but their
  in- and out-laps are not prediction points. Examples: Russell's drive-through, Monaco 2025
  lap 62; Leclerc retiring after pitting, Baku 2022.
- **Late tyre data.** When the tyre columns update a few laps after a recorded stop, the laps in
  between are excluded so tyre age is never wrong.
- **Unverifiable stops.** A pit entry on a driver's final recorded lap before the race ends
  (Leclerc, Dutch GP 2025, lap 52: new tyres, then a crash at pit exit) cannot be confirmed, so
  windows ending in it are excluded rather than labeled 0.
- **Prediction points.** Lap 1, pit-in laps, out-laps, windows that are not fully observable
  and windows with a red flag are excluded.

## Features

- **Clean-lap pace.** Pace features use only clean laps (no in/out laps, green flag only) and
  reset after every stop, so the pace drop within a stint works as a tyre-wear signal.
- **No future information.** Every feature uses laps up to t only. Nearby-car features use stops
  up to lap t-1, because a car behind enters the pits after we cross the line. A unit test
  checks that changing anything after lap t never changes a feature at lap t.
- **Additions beyond tyre and pace:** `stint_pace_delta` (slowdown versus the best lap of the
  stint) and `race_progress` (lap / total laps, comparable across races of different lengths).

## Models and evaluation

- **Models:** compound-specific tyre-age rule (baseline), logistic regression and gradient-boosted
  trees (scikit-learn `HistGradientBoostingClassifier`, no extra installs needed).
- **Model selection:** average precision on validation, because the task is imbalanced (about 10%
  positive) and AP does not depend on a threshold. Each model is tried with three feature sets,
  class weighting on and off, and a small hyperparameter grid.
- **Alert threshold:** maximum F1 on validation. We also report the threshold that reaches 70%
  stop detection on validation.
- **Final models** are trained on the training split only, so the thresholds chosen on
  validation match the models that are tested.
- **Significance:** paired bootstrap over races (1,000 resamples on validation, 2,000 on test),
  with 95% intervals for each model's AP and for every pairwise difference.

## Label quality checks

- **Independent cross-check:** on the 11 test races, 307 of 308 stops match the Jolpica (Ergast)
  pit-stop records on the exact lap (99.7%). The one difference is the unverifiable Leclerc stop
  above.
- **Audit:** 30 randomly sampled pit events (23 normal stops, 7 pit entries without a tyre change)
  were checked against the raw timing rows; all 30 are correct. The first audit pass is what
  revealed the pit-lane-pass issue described under Labels.
