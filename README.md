# Virtual Pit Wall

Predicting Formula 1 pit stops three laps ahead from lap-by-lap timing data.

At the end of each lap, the model estimates the probability that a driver will make a
tyre-changing pit stop in the next three laps, using only information available at that
moment. CS 441 (Applied Machine Learning), UIUC, Fall 2026. Suriya Gopal and Parul Mudaliar.

## Results

Test set: 11 races (2025 rounds 13 to 24), evaluated once after all choices were made on
validation. Average precision (AP) is the main metric; about 8% of laps are positive.

| Model | Features | Test AP |
|---|---|---|
| Tyre-age rule (baseline) | compound, tyre age | 0.186 |
| Logistic regression | tyre and pace | 0.279 |
| Logistic regression | tyre, pace and nearby cars | 0.291 |
| Gradient-boosted trees | tyre only | 0.175 |
| Gradient-boosted trees | tyre and pace | 0.284 |
| **Gradient-boosted trees (selected on validation)** | tyre, pace and nearby cars | **0.285** |

- With pace features added, both learned models beat the rule (paired bootstrap over
  races, p ≤ 0.005). On tyre data alone, neither does.
- Adding pace and race-context features to tyre data is the biggest gain (about +0.11 AP).
- Logistic regression and gradient-boosted trees are statistically tied on test.
- Tuned to catch about 70% of stops, the selected model flags 80% of test stops with
  22.5% precision, versus 13.5% for the rule.
- Weak spots: early stops on young tyres, and stops triggered by a safety car.

Full numbers are in `results/`, and the figures are in `results/figures/`.

## Setup

Python 3.11.

```bash
conda create -n vpw python=3.11 -y
conda activate vpw
pip install -r requirements.txt
pip install -e .
```

Or with venv: `python3 -m venv .venv`, `source .venv/bin/activate`, then the two `pip`
lines above.

## Data

Race data comes from [FastF1](https://docs.fastf1.dev/) (seasons 2022 to 2025). FastF1
asks you to sign in with a free F1 account the first time it downloads timing data. Raw
data is not included in this repository; download it with:

```bash
python scripts/download_data.py                  # all seasons (slow the first time)
python scripts/download_data.py --season 2024    # or one season at a time
```

Races are cached in `data/cache/` and saved as one parquet file per race in `data/raw/`.
Rerunning skips races that are already saved. See `docs/data_card.md` for details and
exclusions.

## Running the pipeline

```bash
python scripts/build_dataset.py                  # labels, features and splits
python scripts/train_validate.py                 # all models, compared on validation
python scripts/final_test.py --i-am-sure         # the single test-set run
python scripts/make_figures.py --split val
python scripts/make_figures.py --split test
```

The test split is locked in code: only `final_test.py` can load it, and it needs the
`--i-am-sure` flag.

Label checks:

```bash
python scripts/label_audit_sample.py --n 30      # random pit events for a manual check
python scripts/jolpica_crosscheck.py             # compare stop laps with Jolpica records
```

## Tests

```bash
pytest
```

23 tests cover the labeling rules, feature leakage (nothing after lap t can change a
feature at lap t), the race-level splits and the metrics.

## Repository layout

```
src/vpw/
  config.py         paths, seasons, splits, feature sets
  data.py           FastF1 download with timeouts and retries
  labels.py         pit stop detection and the 3-lap label
  features.py       tyre, pace, weather and nearby-car features
  dataset.py        modeling table and train / validation / test splits
  models.py         tyre-age rule, logistic regression, gradient-boosted trees
  evaluate.py       lap-level and stop-level metrics, thresholds
  significance.py   paired bootstrap over races
scripts/            command-line entry points (see above)
tests/              unit tests
results/            metrics, predictions and figures
docs/
  spec.md           task, labels, features and metrics
  data_card.md      data sources, size and exclusions
  decisions.md      design notes
```
