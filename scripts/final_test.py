"""The single final run on the test set (2025 rounds 13 to 24).

Run this only after every model, feature and threshold decision is frozen on validation.
It retrains each chosen configuration on the training split exactly as in validation,
applies the thresholds chosen on validation, and evaluates once on the test races.

Usage (the flag is deliberate):
    python scripts/train_validate.py                # must be run first
    python scripts/final_test.py --i-am-sure

Writes to results/:
  test_summary.csv             all metrics at the validation-chosen (max-F1) threshold
  test_operating_point_70.csv  metrics at the validation threshold for >= 70% stop detection
  test_ap_ci.csv               bootstrap 95% CI of AP per model over test races
  test_significance.csv        paired bootstrap differences between models over test races
  test_predictions.parquet     per-lap scores (for figures)
"""
import argparse
import json
from datetime import datetime

import pandas as pd

from vpw import config, dataset, evaluate, models, significance

RESULTS = config.ROOT / "results"


def build(cfg: dict):
    if cfg["kind"] == "tyre_age_rule":
        return models.TyreAgeRule()
    return models.SklearnModel(cfg["kind"], cfg["features"], cfg["class_weight"], **cfg["params"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--i-am-sure", action="store_true", help="confirm this is the single final test run")
    args = p.parse_args()
    if not args.i_am_sure:
        raise SystemExit("Refusing to touch the test set. Re-run with --i-am-sure once decisions are frozen.")

    best = json.loads((RESULTS / "best_configs.json").read_text())
    train = dataset.load_split("train")
    test = dataset.load_split("test", allow_test=True)
    print(f"train {len(train):,} rows | TEST {len(test):,} rows, "
          f"{test.groupby(['season', 'round']).ngroups} races, {test['pit_next3'].mean():.1%} positive")

    scores = pd.DataFrame(index=test.index)
    summary, op70 = [], []
    for key, cfg in best.items():
        model = build(cfg).fit(train, train["pit_next3"])
        s = model.predict_score(test)
        scores[key] = s
        summary.append({"model": key, **evaluate.full_report(test, s, cfg["threshold"])})
        op70.append({"model": key, **evaluate.full_report(test, s, cfg["threshold_70"])})

    summary = pd.DataFrame(summary).set_index("model")
    op70 = pd.DataFrame(op70).set_index("model")
    summary.to_csv(RESULTS / "test_summary.csv")
    op70.to_csv(RESULTS / "test_operating_point_70.csv")

    boot_df = pd.concat([test[["season", "round", "pit_next3"]], scores], axis=1)
    per_model, pairs = significance.summarize(boot_df, list(scores.columns), n_boot=2000)
    per_model.to_csv(RESULTS / "test_ap_ci.csv")
    pairs.to_csv(RESULTS / "test_significance.csv", index=False)
    pd.concat([test[["season", "round", "event_name", "driver", "lap", "compound", "tyre_age", "pit_next3"]],
               scores], axis=1).to_parquet(RESULTS / "test_predictions.parquet", index=False)
    (RESULTS / "TEST_RUN_LOG.txt").write_text(f"Final test run at {datetime.now().isoformat()}\n")

    pd.set_option("display.width", 220)
    cols = ["avg_precision", "precision", "recall", "f1", "stops_detected_pct",
            "mean_lead_time_laps", "false_episodes_per_driver_race"]
    print("\nTEST (thresholds chosen on validation)")
    print(summary[cols].round(3).to_string())
    print("\nTEST at the >= 70% stop-detection operating point (threshold from validation)")
    print(op70[["precision", "recall", "stops_detected_pct", "false_episodes_per_driver_race"]].round(3).to_string())
    print("\nAP with 95% bootstrap CI over test races")
    print(per_model.round(3).to_string())
    print("\nKey comparisons")
    key_pairs = pairs[pairs["model_a"].isin(["tyre_age_rule", "logreg__full_competitor", "gbdt__full", "gbdt__tyre_only"])
                      & pairs["model_b"].str.startswith("gbdt")]
    print(key_pairs.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
