"""End-to-end pytest verification suite for CRIS."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.data import chronological_split, deduplicate, load_config, load_raw_data  # noqa: E402
from cris.explain import explain_single_transaction  # noqa: E402
from cris.features import ALL_FEATURES, NO_TIME_FEATURES  # noqa: E402
from cris.predict import load_bundle, predict_transactions  # noqa: E402


def test_data_dedup_and_chronological_splits() -> None:
    cfg = load_config(ROOT / "config.yaml")
    df = deduplicate(load_raw_data(ROOT / cfg["data"]["raw_path"]))
    assert len(df) == 283726
    assert int((df["Class"] == 1).sum()) == 473

    tr, va, te = chronological_split(df, 0.70, 0.15, time_col="Time")
    assert tr["Time"].max() <= va["Time"].min()
    assert va["Time"].max() <= te["Time"].min()

    tr_keys = set(map(tuple, tr[ALL_FEATURES].to_numpy()))
    va_keys = set(map(tuple, va[ALL_FEATURES].to_numpy()))
    te_keys = set(map(tuple, te[ALL_FEATURES].to_numpy()))
    assert len(tr_keys & va_keys) == 0
    assert len(va_keys & te_keys) == 0


def test_predict_validation_bounds_and_determinism() -> None:
    bundle = load_bundle(ROOT / "models/final/cris_bundle.joblib")
    sample = pd.DataFrame([bundle["sample_legit"], bundle["sample_fraud"]])

    out1 = predict_transactions(sample, bundle=bundle)
    out2 = predict_transactions(sample, bundle=bundle)

    assert len(out1) == 2
    assert set(out1.columns) == {
        "fraud_probability",
        "risk_score",
        "risk_tier",
        "flagged",
        "recommendation",
    }
    assert ((out1["fraud_probability"] >= 0.0) & (out1["fraud_probability"] <= 1.0)).all()
    assert ((out1["risk_score"] >= 0.0) & (out1["risk_score"] <= 100.0)).all()
    assert out1["risk_tier"].isin(["Low", "Medium", "High"]).all()
    assert out1.equals(out2)

    # Reject missing column
    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_transactions(sample.drop(columns=["Amount"]), bundle=bundle)

    # Reject NaN
    bad = sample.copy()
    bad.loc[0, "V1"] = float("nan")
    with pytest.raises(ValueError, match="Missing \\(NaN\\) values"):
        predict_transactions(bad, bundle=bundle)


def test_local_shap_explanation() -> None:
    bundle = load_bundle(ROOT / "models/final/cris_bundle.joblib")
    row = pd.DataFrame([bundle["sample_fraud"]])[NO_TIME_FEATURES]
    contrib = explain_single_transaction(row, bundle=bundle, top_k=5)
    assert len(contrib) == 5
    assert list(contrib.columns) == ["feature", "value", "shap_value", "abs_shap"]
    assert contrib["feature"].isin(NO_TIME_FEATURES).all()
