"""Paired bootstrap over races (course requires statistical significance).

Races are the independent units; laps within a race are correlated. We resample whole
races with replacement, recompute each model's average precision on the SAME resample,
and look at the distribution of the difference. "Significantly better" = the 95% CI of
the difference excludes 0.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from vpw import config


def _race_groups(df: pd.DataFrame) -> list[np.ndarray]:
    return [idx.values for _, idx in df.groupby(["season", "round"]).groups.items()]


def bootstrap_ap(df: pd.DataFrame, score_cols: list[str], n_boot: int = 2000,
                 seed: int = config.SEED) -> pd.DataFrame:
    """Returns one row per bootstrap sample with each model's AP."""
    df = df.reset_index(drop=True)
    groups = _race_groups(df)
    rng = np.random.default_rng(seed)
    y = df["pit_next3"].values
    scores = {c: df[c].values for c in score_cols}
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if y[idx].sum() == 0:
            continue
        out.append({c: average_precision_score(y[idx], scores[c][idx]) for c in score_cols})
    return pd.DataFrame(out)


def summarize(df: pd.DataFrame, score_cols: list[str], n_boot: int = 2000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-model AP with 95% CI, pairwise differences with 95% CI and p-value)."""
    boots = bootstrap_ap(df, score_cols, n_boot)
    per_model = pd.DataFrame({
        "avg_precision": [average_precision_score(df["pit_next3"], df[c]) for c in score_cols],
        "ci_low": [boots[c].quantile(0.025) for c in score_cols],
        "ci_high": [boots[c].quantile(0.975) for c in score_cols],
    }, index=score_cols)
    pairs = []
    for a, b in itertools.combinations(score_cols, 2):
        d = boots[a] - boots[b]
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        pairs.append({
            "model_a": a, "model_b": b,
            "ap_diff (a - b)": per_model.loc[a, "avg_precision"] - per_model.loc[b, "avg_precision"],
            "ci_low": d.quantile(0.025), "ci_high": d.quantile(0.975),
            "p_value": min(p, 1.0),
            "significant": bool(d.quantile(0.025) > 0 or d.quantile(0.975) < 0),
        })
    return per_model, pd.DataFrame(pairs)
