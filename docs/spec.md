# Spec: Virtual Pit Wall

Based on our CS 441 project proposal and the feedback we received on it.

## 1. Application

Predict whether an F1 driver will make a pit stop within the next three laps, using only
information available at the end of the current lap. Users: F1 fans and race-content
creators, during race weekends or while reviewing replays. Value: highlights drivers likely
to pit soon and shows how tyre age, recent pace and track conditions relate to pit decisions.

## 2. Prediction task

- Binary classification.
- Unit: one row per active driver per eligible completed lap `t`.
- Label `pit_next3` = 1 if the driver enters the pits during laps `t+1`, `t+2` or `t+3`, else 0.
- Output: probability in [0, 1]; a threshold chosen on validation turns it into an alert (0/1).

## 3. Data

- Source: FastF1 (race sessions only). Ergast-style data in FastF1 is served by Jolpica.
- Train: 2022, 2023, 2024 seasons.
- Validation: first half of 2025 (`VAL_ROUNDS_2025` in config).
- Test: second half of 2025 (`TEST_ROUNDS_2025` in config). Fixed before any model comparison.
- Labels come from recorded pit-entry events (`PitInTime` not null on a lap means the
  driver entered the pit lane at the end of that lap).

### Eligibility rules (a lap `t` is a prediction point only if all hold)

1. Driver is still classified as running at the end of lap `t`.
2. Lap `t` is not a pit-entry lap and not a pit-exit lap.
3. Laps `t+1` to `t+3` are fully observable (race does not end and driver does not retire
   before `t+3`). Exception to consider: if the driver pits within the window and then
   retires, the label is still known (1). Document the choice in `decisions.md`.
4. No red flag during laps `t+1` to `t+3`.
5. Race is dry (no intermediate or wet tyres used by anyone in the race). Wet races dropped.
6. Lap 1 is excluded (no recent-pace history).

## 4. Features (all known at end of lap `t`)

Base set (proposal):

| Feature | Type | Notes |
|---|---|---|
| `tyre_age` | numeric | FastF1 `TyreLife` |
| `compound` | categorical | SOFT / MEDIUM / HARD |
| `last_lap_time` | numeric | seconds |
| `recent_pace_mean` | numeric | mean of last 3 valid laps |
| `pace_trend` | numeric | slope of last 3 to 5 lap times |
| `lap` | numeric | current lap number |
| `laps_remaining` | numeric | scheduled total laps minus `lap` |
| `position` | numeric | position at end of lap |
| `pit_count` | numeric | stops made so far |
| `track_temp` | numeric | most recent track temperature at or before end of lap |
| `track_status` | categorical | normal / safety car / VSC / yellow during lap `t` |
| `circuit` | categorical | event name or circuit key |

Feature sets for comparison:
- **Tyre-only:** `tyre_age`, `compound`
- **Full:** base set above
- **Full + competitor:** adds `team`, `ahead_pitted_recently`,
  `behind_pitted_recently`, `gap_ahead`, `gap_behind`

## 5. Models

1. Tyre-age rule: alert when `tyre_age` exceeds a compound-specific threshold picked on
   train + validation.
2. Logistic regression (L2, class weighting tried on/off, one-hot categoricals, scaled numerics).
3. Gradient-boosted trees (`HistGradientBoostingClassifier`, class weighting tried on/off).

Design decisions to vary and report: feature set, class weighting, alert threshold.

## 6. Evaluation

Lap level:
- Primary: average precision (PR-AUC), because the classes are imbalanced.
- At the chosen threshold: precision, recall, F1.

Event level (per actual pit stop):
- % of eligible pit stops with at least one alert in the 3 laps before them (target >= 70%)
- Alert precision at lap level (target >= 50%)
- Warning lead time (laps before the stop of the first alert)
- False-alert episodes per driver per race (consecutive alerts grouped into one episode)

Statistical significance (course requirement):
- Paired bootstrap over **test races**: resample races with replacement (e.g. 2,000 times),
  recompute AP for each model on the same resample, report 95% CI of the difference.
  A model is significantly better if the CI excludes 0.

## 7. Label quality checks

- Manually audit a sample of labels against FastF1 timing records.
- Cross-check test-race pit stops against the Jolpica pit-stop endpoint
  (independent record of lap of each stop). Report the agreement rate.
