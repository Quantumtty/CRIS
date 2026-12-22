"""Inference helper for the frozen CRIS final model bundle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from cris.calibrate import apply_platt_calibrator
from cris.features import NO_TIME_FEATURES
from cris.score import compute_risk_score

DEFAULT_BUNDLE_PATH = Path("models/final/cris_bundle.joblib")


def load_bundle(bundle_path: str | Path = DEFAULT_BUNDLE_PATH) -> dict[str, Any]:
    path = Path(bundle_path)
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found: {path}. Run scripts/08_explain.py first.")
    return joblib.load(path)


def validate_features(df: pd.DataFrame, required_cols: list[str] | None = None) -> pd.DataFrame:
    cols = required_cols or NO_TIME_FEATURES
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    out = df[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(out[c]):
            raise ValueError(f"Feature column '{c}' must be numeric.")
    if out.isna().any().any():
        bad = out.columns[out.isna().any()].tolist()
        raise ValueError(f"Missing (NaN) values found in columns: {bad}")
    return out


def predict_transactions(
    df: pd.DataFrame,
    bundle: dict[str, Any] | None = None,
    threshold: float | None = None,
) -> pd.DataFrame:
    """Validate and score transactions using the frozen CRIS bundle.

    Returns a DataFrame with:
    - fraud_probability (calibrated 0-1)
    - risk_score (0-100)
    - risk_tier (Low / Medium / High)
    - flagged (bool)
    - recommendation (human-in-the-loop review wording)
    """
    if bundle is None:
        bundle = load_bundle()

    required_cols = bundle.get("feature_columns", NO_TIME_FEATURES)
    X = validate_features(df, required_cols)

    active_thr = float(bundle["threshold_max_f1"] if threshold is None else threshold)
    low_thr = float(bundle["threshold_low_burden"])
    high_thr = float(bundle["threshold_max_f1"])

    base_models = bundle["base_models"]
    base_names = bundle["base_names"]
    meta_model = bundle["meta_model"]
    calibrator = bundle["calibrator"]

    X_meta = np.column_stack([base_models[name].predict_proba(X)[:, 1] for name in base_names])
    raw_prob = meta_model.predict_proba(X_meta)[:, 1]
    cal_prob = apply_platt_calibrator(calibrator, raw_prob)
    cal_prob = np.clip(cal_prob, 0.0, 1.0)
    risk_scores = np.asarray(compute_risk_score(cal_prob), dtype=float)

    tiers: list[str] = []
    recs: list[str] = []
    flagged = cal_prob >= active_thr
    for p, is_flag in zip(cal_prob, flagged):
        if p >= high_thr:
            tiers.append("High")
        elif p >= low_thr:
            tiers.append("Medium")
        else:
            tiers.append("Low")
        if is_flag:
            recs.append("Flag for manual analyst review")
        else:
            recs.append("No action required (routine monitoring)")

    return pd.DataFrame(
        {
            "fraud_probability": cal_prob,
            "risk_score": risk_scores,
            "risk_tier": tiers,
            "flagged": flagged,
            "recommendation": recs,
        },
        index=df.index,
    )
