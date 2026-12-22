"""Package final deployable bundle (models/final/) and generate global SHAP summary."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.data import chronological_split, deduplicate, load_config, load_raw_data  # noqa: E402
from cris.features import NO_TIME_FEATURES  # noqa: E402


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    seed = int(cfg["seed"])
    raw_path = ROOT / cfg["data"]["raw_path"]
    m4_dir = ROOT / cfg["paths"]["models_dir"] / "phase4"
    m5_dir = ROOT / cfg["paths"]["models_dir"] / "phase5"
    final_dir = ROOT / cfg["paths"]["models_dir"] / "final"
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    final_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(logs_dir / "phase5_selected_config.json", "r", encoding="utf-8") as f:
        sel = json.load(f)["candidates"]["stack_rf_xgb_svm_to_lr"]

    stack_bundle = joblib.load(m4_dir / "stack_rf_xgb_svm_to_lr.joblib")
    base_names = stack_bundle["base_names"]
    base_models = {name: joblib.load(m4_dir / f"base_{name}.joblib") for name in base_names}
    cal_bundle = joblib.load(m5_dir / "stack_rf_xgb_svm_to_lr_calibrator.joblib")

    # Save small sample rows from validation split (for Streamlit demo buttons)
    df = deduplicate(load_raw_data(raw_path))
    _, val_df, _ = chronological_split(
        df,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        time_col=cfg["data"]["time_col"],
    )
    sample_legit = val_df.loc[val_df["Class"] == 0, NO_TIME_FEATURES].iloc[0].to_dict()
    sample_fraud = val_df.loc[val_df["Class"] == 1, NO_TIME_FEATURES].iloc[0].to_dict()

    final_bundle = {
        "version": "1.0.0",
        "model_name": "stack_rf_xgb_svm_to_lr",
        "calibration_method": cal_bundle["method"],
        "base_names": base_names,
        "base_models": base_models,
        "meta_model": stack_bundle["meta"],
        "calibrator": cal_bundle["calibrator"],
        "feature_columns": list(NO_TIME_FEATURES),
        "threshold_max_f1": float(sel["max_f1_threshold"]),
        "threshold_low_burden": float(sel["low_burden_fp_le_10_threshold"]),
        "sample_legit": sample_legit,
        "sample_fraud": sample_fraud,
    }
    bundle_path = final_dir / "cris_bundle.joblib"
    joblib.dump(final_bundle, bundle_path)
    print(f"Saved final deployable bundle: {bundle_path}")

    # Global SHAP summary on XGBoost base learner using a 2,000-row sample of val
    rng = np.random.default_rng(seed)
    n_sample = min(2000, len(val_df))
    sample_idx = rng.choice(len(val_df), size=n_sample, replace=False)
    X_sample = val_df[NO_TIME_FEATURES].iloc[sample_idx]
    xgb_pipe = base_models["xgboost_tuned"]
    X_tx = xgb_pipe.named_steps["pre"].transform(X_sample)
    explainer = shap.TreeExplainer(xgb_pipe.named_steps["clf"])
    shap_vals = explainer.shap_values(X_tx)

    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp_df = pd.DataFrame({"feature": NO_TIME_FEATURES, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    )
    imp_df.to_csv(ROOT / cfg["paths"]["tables_dir"] / "shap_global_importance.csv", index=False)

    top_imp = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_imp["feature"], top_imp["mean_abs_shap"], color="#1f77b4")
    ax.set_title("Global Feature Importance (SHAP |value|, XGBoost Base Learner, Val Sample n=2,000)")
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out_fig = figures_dir / "shap_global_summary.png"
    fig.savefig(out_fig, dpi=300)
    plt.close(fig)
    print(f"Saved global SHAP chart: {out_fig}")
    print("Top 5 features:")
    print(imp_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
