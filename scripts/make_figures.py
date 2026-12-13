"""Figures for the report and video.

Usage:
    python scripts/make_figures.py --split val     # after train_validate.py
    python scripts/make_figures.py --split test    # after final_test.py

Writes PNGs to results/figures/:
  {split}_ap_by_model.png        average precision per model with 95% bootstrap CI
  {split}_pr_curves.png          precision-recall curves: baseline vs best LR vs best GBDT
  {split}_race_timeline.png      one driver's race: predicted pit probability vs real stops
  val_feature_importance.png     what the best GBDT relies on (validation)
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from vpw import config, evaluate

RESULTS = config.ROOT / "results"
FIG = RESULTS / "figures"

# Validated categorical palette (fixed order) + text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FAMILY_COLOR = {"tyre_age_rule": AQUA, "logreg": ORANGE, "gbdt": BLUE}
NICE = {
    "tyre_age_rule": "Tyre-age rule (baseline)",
    "logreg__tyre_only": "Logistic reg. · tyre only",
    "logreg__full": "Logistic reg. · full",
    "logreg__full_competitor": "Logistic reg. · full + competitor",
    "gbdt__tyre_only": "Gradient boosting · tyre only",
    "gbdt__full": "Gradient boosting · full",
    "gbdt__full_competitor": "Gradient boosting · full + competitor",
}
FEATURE_NICE = {
    "tyre_age": "Tyre age", "circuit": "Circuit", "race_progress": "Race progress",
    "compound": "Compound", "pit_count": "Stops made so far", "stint_pace_delta": "Pace drop vs stint best",
    "pace_trend": "Lap-time trend", "laps_remaining": "Laps remaining", "gap_behind": "Gap to car behind",
    "field_stops_last2": "Field stops, last 2 laps", "gap_ahead": "Gap to car ahead",
    "track_temp": "Track temperature", "track_status": "Track status", "team": "Team",
    "last_lap_time": "Last lap time", "position": "Position", "recent_pace_mean": "Recent pace",
    "ahead_pitted_recently": "Car ahead pitted", "behind_pitted_recently": "Car behind pitted", "lap": "Lap",
}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def family(key):
    return key.split("__")[0]


def ap_by_model(split, base_rate):
    ci = pd.read_csv(RESULTS / f"{split}_ap_ci.csv", index_col=0).loc[list(NICE)]
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=200)
    y = np.arange(len(ci))[::-1]
    for yi, (key, r) in zip(y, ci.iterrows()):
        c = FAMILY_COLOR[family(key)]
        ax.plot([r.ci_low, r.ci_high], [yi, yi], color=c, linewidth=2, solid_capstyle="round")
        ax.scatter(r.avg_precision, yi, s=60, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.text(r.ci_high + 0.01, yi, f"{r.avg_precision:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(base_rate, color=INK2, linestyle=(0, (3, 3)), linewidth=1)
    ax.set_ylim(-0.9, len(ci) - 0.5)
    ax.text(base_rate, -0.75, f" random guess = {base_rate:.2f}", fontsize=8, color=INK2)
    ax.set_yticks(y, [NICE[k] for k in ci.index], fontsize=9, color=INK)
    ax.set_xlabel("Average precision (95% CI, bootstrap over races)", color=INK2, fontsize=9)
    ax.set_xlim(0, max(ci.ci_high) + 0.1)
    ax.set_title(f"Average precision by model and feature set ({split} races)",
                 loc="left", fontsize=11, color=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / f"{split}_ap_by_model.png")
    plt.close(fig)


def pr_curves(split, pred, base_rate):
    fig, ax = plt.subplots(figsize=(5.5, 4.2), dpi=200)
    for key in ["tyre_age_rule", "logreg__full_competitor", "gbdt__full_competitor"]:
        p, r, _ = precision_recall_curve(pred["pit_next3"], pred[key])
        ax.plot(r, p, color=FAMILY_COLOR[family(key)], linewidth=2, label=NICE[key])
    ax.axhline(base_rate, color=INK2, linestyle=(0, (3, 3)), linewidth=1)
    ax.text(0.99, base_rate + 0.01, "random guess", ha="right", fontsize=8, color=INK2)
    ax.set_xlabel("Recall (share of pre-stop laps flagged)", color=INK2, fontsize=9)
    ax.set_ylabel("Precision (share of alerts that are right)", color=INK2, fontsize=9)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_title(f"Precision-recall curves ({split} races)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG / f"{split}_pr_curves.png")
    plt.close(fig)


def race_timeline(split, pred, threshold):
    """Pick a driver-race with 2+ stops where the model warned before every stop."""
    stops = evaluate.load_stops()
    key = "gbdt__full_competitor"
    best_case = None
    for (s, r, d), g in pred.groupby(["season", "round", "driver"]):
        st = stops[(stops.season == s) & (stops["round"] == r) & (stops.driver == d)]["stop_lap"].values
        if len(st) < 2 or len(g) < 35:
            continue
        hits = [((g.lap >= x - 3) & (g.lap < x) & (g[key] >= threshold)).any() for x in st]
        false = ((g[key] >= threshold) & (g.pit_next3 == 0)).sum()
        if all(hits) and (best_case is None or false < best_case[0]):
            best_case = (false, s, r, d, st)
    if best_case is None:
        return
    _, s, r, d, st = best_case
    g = pred[(pred.season == s) & (pred["round"] == r) & (pred.driver == d)].sort_values("lap")
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=200)
    for x in st:
        ax.axvspan(x - 3.5, x - 0.5, color=BLUE, alpha=0.08, linewidth=0)
        ax.axvline(x + 0.5, color=INK, linewidth=1.2)
        ax.text(x + 0.7, 0.97, f"pit stop (lap {int(x)})", fontsize=8, color=INK, va="top")
    # Break the line where laps are missing (pit in/out laps are not prediction points)
    full = g.set_index("lap")[key].reindex(np.arange(g.lap.min(), g.lap.max() + 1))
    ax.plot(full.index, full.values, color=BLUE, linewidth=2, marker="o", markersize=3)
    ax.axhline(threshold, color=INK2, linestyle=(0, (3, 3)), linewidth=1)
    ax.text(g.lap.min(), threshold + 0.02, "alert threshold", fontsize=8, color=INK2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Lap (gaps = laps not eligible: pit in/out laps)", color=INK2, fontsize=9)
    ax.set_ylabel("P(pit in next 3 laps)", color=INK2, fontsize=9)
    ax.set_title(f"{d}, {g.event_name.iloc[0]} {s}: predicted pit probability per lap",
                 loc="left", fontsize=11, color=INK)
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG / f"{split}_race_timeline.png")
    plt.close(fig)


def feature_importance():
    fi = pd.read_csv(RESULTS / "val_feature_importance.csv").head(12)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    ax.barh([FEATURE_NICE.get(f, f) for f in fi.feature], fi.ap_drop_mean, color=BLUE, height=0.6)
    for yi, v in enumerate(fi.ap_drop_mean):
        ax.text(v + 0.003, yi, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Drop in average precision when the feature is shuffled", color=INK2, fontsize=9)
    ax.set_title("What the gradient boosting model relies on (validation)", loc="left", fontsize=11, color=INK)
    style(ax)
    ax.tick_params(axis="y", colors=INK)
    fig.tight_layout()
    fig.savefig(FIG / "val_feature_importance.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="val", choices=["val", "test"])
    args = p.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    pred = pd.read_parquet(RESULTS / f"{args.split}_predictions.parquet")
    best = json.loads((RESULTS / "best_configs.json").read_text())
    base = pred["pit_next3"].mean()
    ap_by_model(args.split, base)
    pr_curves(args.split, pred, base)
    race_timeline(args.split, pred, best["gbdt__full_competitor"]["threshold"])
    if args.split == "val":
        feature_importance()
    print("Figures saved in", FIG)


if __name__ == "__main__":
    main()
