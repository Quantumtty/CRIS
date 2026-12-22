"""Model pipeline factories for CRIS."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from cris.features import build_preprocessor


def build_baseline_pipelines(
    scale_pos_weight: float,
    seed: int = 42,
    include_time: bool = True,
) -> dict[str, Pipeline]:
    """Build baseline scikit-learn Pipelines (preprocessing fit on train only)."""
    return {
        "dummy_most_frequent": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=include_time)),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "logreg_balanced": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=True, include_time=include_time)),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed)),
        ]),
        "decision_tree_balanced": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=include_time)),
            ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=seed)),
        ]),
        "random_forest_balanced": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=include_time)),
            ("clf", RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                n_jobs=-1,
                random_state=seed,
            )),
        ]),
        "xgboost_weighted": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=include_time)),
            ("clf", XGBClassifier(
                n_estimators=100,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
    }
