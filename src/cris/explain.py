"""SHAP explainability utilities for the CRIS XGBoost base learner."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from cris.features import NO_TIME_FEATURES
from cris.predict import validate_features


def get_xgb_explainer(bundle: dict[str, Any]) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer for the XGBoost component of the bundle."""
    xgb_pipe = bundle["base_models"]["xgboost_tuned"]
    xgb_clf = xgb_pipe.named_steps["clf"]
    return shap.TreeExplainer(xgb_clf)


def explain_single_transaction(
    df_row: pd.DataFrame,
    bundle: dict[str, Any],
    top_k: int = 10,
) -> pd.DataFrame:
    """Return top_k contributing features (SHAP values) for a single transaction.

    Note: V1-V28 are anonymous PCA components and must not be assigned business meanings.
    """
    if len(df_row) != 1:
        raise ValueError("explain_single_transaction expects exactly 1 row.")
    feature_cols = bundle.get("feature_columns", NO_TIME_FEATURES)
    X = validate_features(df_row, feature_cols)
    xgb_pipe = bundle["base_models"]["xgboost_tuned"]
    X_tx = xgb_pipe.named_steps["pre"].transform(X)
    explainer = get_xgb_explainer(bundle)
    shap_vals = explainer.shap_values(X_tx)
    vals = np.asarray(shap_vals).reshape(-1)
    contrib = pd.DataFrame(
        {
            "feature": feature_cols,
            "value": X.iloc[0].to_numpy(dtype=float),
            "shap_value": vals,
            "abs_shap": np.abs(vals),
        }
    ).sort_values("abs_shap", ascending=False).head(top_k).reset_index(drop=True)
    return contrib
