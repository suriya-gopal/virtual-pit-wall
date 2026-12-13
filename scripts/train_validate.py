"""Train every model on the training split and compare on VALIDATION only.

Varies the key design decisions (course requirement):
  - model: tyre-age rule (baseline), logistic regression, gradient-boosted trees
  - feature set: tyre_only, full, full_competitor
  - class weighting: none vs balanced
  - hyperparameters (small grid per model)
  - alert threshold (chosen to maximise validation F1)

Writes to results/:
  val_grid.csv             every configuration's validation average precision
  val_summary.csv          best configuration per (model, feature set) with all metrics
  val_operating_point_70.csv  same models at the threshold that detects >= 70% of stops
  val_ap_ci.csv            bootstrap 95% CI of AP per model (validation races)
  val_significance.csv     paired bootstrap differences between models (validation races)
  val_feature_importance.csv  permutation importance of the best GBDT (validation)
  best_configs.json        chosen configs + thresholds, used by scripts/final_test.py

Usage:
    python scripts/train_validate.py
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from vpw import config, dataset, evaluate, models, significance

RESULTS = config.ROOT / "results"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    train, val = dataset.load_split("train"), dataset.load_split("val")
    ytr, yva = train["pit_next3"], val["pit_next3"]
    print(f"train {len(train):,} rows ({ytr.mean():.1%} positive) | val {len(val):,} rows ({yva.mean():.1%})")

    grid_rows, best, val_scores = [], {}, pd.DataFrame(index=val.index)

    # Baseline
    rule = models.TyreAgeRule().fit(train, ytr)
    s = rule.predict_score(val)
    val_scores["tyre_age_rule"] = s
    best["tyre_age_rule"] = {"kind": "tyre_age_rule", "features": ["tyre_age", "compound"],
                             "class_weight": None, "params": {}, "threshold": 0.0,
                             "rule_thresholds": rule.thresholds_}
    grid_rows.append({"model": "tyre_age_rule", "feature_set": "tyre_only", "class_weight": None,
                      "params": json.dumps(rule.thresholds_), "val_avg_precision": average_precision_score(yva, s)})
    print(f"tyre_age_rule thresholds {rule.thresholds_} -> val AP {grid_rows[-1]['val_avg_precision']:.3f}")

    # ML models: every feature set x class weight x hyperparameters
    for kind in ("logreg", "gbdt"):
        for fs_name, feats in config.FEATURE_SETS.items():
            t0, best_ap, best_cfg = time.time(), -1, None
            for cw in models.CLASS_WEIGHTS:
                for params in models.GRIDS[kind]:
                    m = models.SklearnModel(kind, feats, cw, **params).fit(train, ytr)
                    ap = average_precision_score(yva, m.predict_score(val))
                    grid_rows.append({"model": kind, "feature_set": fs_name, "class_weight": cw,
                                      "params": json.dumps(params), "val_avg_precision": ap})
                    if ap > best_ap:
                        best_ap, best_cfg, best_model = ap, (cw, params), m
            key = f"{kind}__{fs_name}"
            s = best_model.predict_score(val)
            val_scores[key] = s
            best[key] = {"kind": kind, "feature_set": fs_name, "features": feats,
                         "class_weight": best_cfg[0], "params": best_cfg[1],
                         "threshold": evaluate.pick_threshold(yva, s),
                         "threshold_70": evaluate.threshold_for_detection(val, s)}
            print(f"{key:28s} best val AP {best_ap:.3f}  cw={best_cfg[0]} {best_cfg[1]}  ({time.time()-t0:.0f}s)")
            if key == "gbdt__full_competitor":
                imp_model = best_model

    pd.DataFrame(grid_rows).to_csv(RESULTS / "val_grid.csv", index=False)
    pd.concat([val[["season", "round", "event_name", "driver", "lap", "compound", "tyre_age", "pit_next3"]],
               val_scores], axis=1).to_parquet(RESULTS / "val_predictions.parquet", index=False)

    # Full metrics for each best configuration at its validation-chosen threshold
    best["tyre_age_rule"]["threshold_70"] = evaluate.threshold_for_detection(val, val_scores["tyre_age_rule"].values)
    summary, op70 = [], []
    for key, cfg in best.items():
        rep = evaluate.full_report(val, val_scores[key].values, cfg["threshold"])
        summary.append({"model": key, "class_weight": cfg["class_weight"],
                        "params": json.dumps(cfg["params"]), **rep})
        op70.append({"model": key, **evaluate.full_report(val, val_scores[key].values, cfg["threshold_70"])})
    summary = pd.DataFrame(summary).set_index("model")
    summary.to_csv(RESULTS / "val_summary.csv")
    op70 = pd.DataFrame(op70).set_index("model")
    op70.to_csv(RESULTS / "val_operating_point_70.csv")

    # Bootstrap over validation races
    boot_df = pd.concat([val[["season", "round", "pit_next3"]], val_scores], axis=1)
    per_model, pairs = significance.summarize(boot_df, list(val_scores.columns), n_boot=1000)
    per_model.to_csv(RESULTS / "val_ap_ci.csv")
    pairs.to_csv(RESULTS / "val_significance.csv", index=False)

    # What drives the best GBDT? (permutation importance on validation, AP drop)
    feats = best["gbdt__full_competitor"]["features"]
    pi = permutation_importance(imp_model.pipe, val[feats], yva, scoring="average_precision",
                                n_repeats=5, random_state=config.SEED)
    pd.DataFrame({"feature": feats, "ap_drop_mean": pi.importances_mean, "ap_drop_std": pi.importances_std}) \
        .sort_values("ap_drop_mean", ascending=False).to_csv(RESULTS / "val_feature_importance.csv", index=False)

    with open(RESULTS / "best_configs.json", "w") as f:
        json.dump(best, f, indent=2, default=str)

    pd.set_option("display.width", 220)
    cols = ["avg_precision", "precision", "recall", "f1", "stops_detected_pct",
            "mean_lead_time_laps", "false_episodes_per_driver_race", "threshold"]
    print("\nVALIDATION (best config per model, threshold chosen on validation)")
    print(summary[cols].round(3).to_string())
    print("\nVALIDATION at the proposal's operating point (threshold set to detect >= 70% of stops)")
    print(op70[["precision", "recall", "stops_detected_pct", "false_episodes_per_driver_race", "threshold"]].round(3).to_string())
    print("\nAP with 95% bootstrap CI over validation races")
    print(per_model.round(3).to_string())
    print("\nResults saved in", RESULTS)


if __name__ == "__main__":
    main()
