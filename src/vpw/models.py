"""Models. Spec: docs/spec.md section 5.

All models expose fit(X, y) and predict_score(X) -> higher means "more likely to pit in the
next 3 laps". Every pipeline is fit on the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from vpw import config


def split_columns(features: list[str]) -> tuple[list[str], list[str]]:
    cat = [f for f in features if f in config.CATEGORICAL]
    num = [f for f in features if f not in config.CATEGORICAL]
    return num, cat


class TyreAgeRule:
    """Baseline: alert when tyre age passes a compound-specific threshold.

    Thresholds are chosen on the training data to maximise F1 for each compound.
    The score is tyre_age minus the compound's threshold, so it ranks laps for average
    precision and an alert threshold of 0 reproduces the rule itself.
    """

    name = "tyre_age_rule"

    def __init__(self, max_age: int = 60):
        self.max_age = max_age
        self.thresholds_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "TyreAgeRule":
        for comp, idx in X.groupby("compound").groups.items():
            age, yy = X.loc[idx, "tyre_age"].values, y.loc[idx].values
            best, best_f1 = None, -1.0
            for t in range(1, self.max_age):
                f1 = f1_score(yy, (age >= t).astype(int), zero_division=0)
                if f1 > best_f1:
                    best, best_f1 = t, f1
            self.thresholds_[comp] = float(best)
        self.default_ = float(np.median(list(self.thresholds_.values())))
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        thr = X["compound"].map(self.thresholds_).fillna(self.default_)
        return (X["tyre_age"] - thr + 0.5).values  # +0.5: age >= threshold -> score > 0


class SklearnModel:
    """Wraps a scikit-learn pipeline built for a given feature list."""

    def __init__(self, kind: str, features: list[str], class_weight=None, **params):
        self.kind, self.features, self.class_weight, self.params = kind, features, class_weight, params
        self.name = kind
        self.pipe = make_pipeline(kind, features, class_weight, **params)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SklearnModel":
        self.pipe.fit(X[self.features], y)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(X[self.features])[:, 1]


def make_pipeline(kind: str, features: list[str], class_weight=None, **params) -> Pipeline:
    num, cat = split_columns(features)
    if kind == "logreg":
        pre = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
        ])
        clf = LogisticRegression(max_iter=3000, class_weight=class_weight,
                                 C=params.get("C", 1.0))
        return Pipeline([("pre", pre), ("clf", clf)])
    if kind == "gbdt":
        pre = ColumnTransformer([
            ("num", "passthrough", num),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                   encoded_missing_value=-1), cat),
        ])
        clf = HistGradientBoostingClassifier(
            learning_rate=params.get("learning_rate", 0.05),
            max_leaf_nodes=params.get("max_leaf_nodes", 31),
            min_samples_leaf=params.get("min_samples_leaf", 100),
            max_iter=params.get("max_iter", 300),
            l2_regularization=params.get("l2_regularization", 1.0),
            categorical_features=list(range(len(num), len(num) + len(cat))),
            class_weight=class_weight,
            random_state=config.SEED,
        )
        return Pipeline([("pre", pre), ("clf", clf)])
    raise ValueError(f"unknown model kind {kind}")


# Hyperparameter grids searched on validation (kept small on purpose)
GRIDS = {
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "gbdt": [
        {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": msl}
        for lr in (0.05, 0.1) for leaves in (15, 31) for msl in (50, 200)
    ],
}
CLASS_WEIGHTS = [None, "balanced"]
