"""Phase 5: Probability calibration & alert-threshold selection (test sealed).

- Reuses results/predictions/phase4_oof_train.csv and phase4_val_probs.csv.
- Computes quick 5-fold OOF for random_forest_balanced (not stored in phase4_oof_train.csv).
- Fits Platt (sigmoid) and Isotonic calibrators strictly on train OOF predictions.
- Evaluates calibration & alert thresholds strictly on val.
- Test split is NEVER loaded or touched in this script.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.calibrate import (  # noqa: E402
    apply_isotonic_calibrator,
    apply_platt_calibrator,
    compute_ece,
    fit_isotonic_calibrator,
    fit_platt_calibrator,
)
from cris.data import (  # noqa: E402
    chronological_split,
    deduplicate,
    load_config,
    load_raw_data,
)
from cris.evaluate import compute_metrics  # noqa: E402
from cris.features import NO_TIME_FEATURES, build_preprocessor  # noqa: E402


CANDIDATES = [
    "random_forest_balanced",
    "rf_smote_0.1",
    "stack_rf_xgb_svm_to_lr",
    "xgboost_tuned",
]


def get_missing_oof_train(cfg: dict[str, Any], oof_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute leak-free 5-fold OOF train probs for random_forest_balanced and stack_rf_xgb_svm_to_lr."""
    seed = int(cfg["seed"])
    y_train = oof_df["y_true"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    extra: dict[str, np.ndarray] = {}

    # 1. OOF for stack_rf_xgb_svm_to_lr using its 3 base OOF columns
    base_cols = ["xgboost_tuned", "rf_smote_0.1", "svm_rbf_rus_calibrated"]
    X_meta = oof_df[base_cols].to_numpy()
    oof_stack = np.zeros(len(y_train), dtype=float)
    for tr_idx, va_idx in skf.split(X_meta, y_train):
        meta = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
        meta.fit(X_meta[tr_idx], y_train[tr_idx])
        oof_stack[va_idx] = meta.predict_proba(X_meta[va_idx])[:, 1]
    extra["stack_rf_xgb_svm_to_lr"] = oof_stack

    # 2. OOF for random_forest_balanced (train split only; test split immediately discarded)
    raw_path = ROOT / cfg["data"]["raw_path"]
    df = deduplicate(load_raw_data(raw_path))
    train_df, _, _ = chronological_split(
        df,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        time_col=cfg["data"]["time_col"],
    )
    X_train = train_df[NO_TIME_FEATURES]
    y_tr = train_df[cfg["data"]["target_col"]].to_numpy()
    pipe = Pipeline([
        ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
        ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=seed)),
    ])
    oof_rf = np.zeros(len(y_tr), dtype=float)
    for tr_idx, va_idx in skf.split(X_train, y_tr):
        pipe.fit(X_train.iloc[tr_idx], y_tr[tr_idx])
        oof_rf[va_idx] = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
    extra["random_forest_balanced"] = oof_rf
    return extra


def evaluate_calibration(y_true: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "brier_score": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p_clip)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "ece_10bin": compute_ece(y_true, p, n_bins=10),
    }


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    cost_fn = float(cfg["threshold"]["cost_fn"])
    cost_fp = float(cfg["threshold"]["cost_fp"])
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    preds_dir = ROOT / cfg["paths"]["predictions_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    models_dir = ROOT / cfg["paths"]["models_dir"] / "phase5"
    for d in (tables_dir, figures_dir, logs_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    oof_df = pd.read_csv(preds_dir / "phase4_oof_train.csv")
    val_df = pd.read_csv(preds_dir / "phase4_val_probs.csv")
    y_train = oof_df["y_true"].to_numpy()
    y_val = val_df["y_true"].to_numpy()

    extra_oof = get_missing_oof_train(cfg, oof_df)
    oof_map: dict[str, np.ndarray] = {
        "xgboost_tuned": oof_df["xgboost_tuned"].to_numpy(),
        "rf_smote_0.1": oof_df["rf_smote_0.1"].to_numpy(),
        "random_forest_balanced": extra_oof["random_forest_balanced"],
        "stack_rf_xgb_svm_to_lr": extra_oof["stack_rf_xgb_svm_to_lr"],
    }

    cal_rows: list[dict[str, Any]] = []
    best_cal_val: dict[str, np.ndarray] = {}
    best_cal_name: dict[str, str] = {}
    selected_calibrators: dict[str, Any] = {}

    fig_cal, axes_cal = plt.subplots(2, 2, figsize=(11, 9))
    axes_cal = axes_cal.ravel()

    for idx, name in enumerate(CANDIDATES):
        p_tr = oof_map[name]
        p_va_raw = val_df[name].to_numpy()

        platt = fit_platt_calibrator(p_tr, y_train)
        p_va_platt = apply_platt_calibrator(platt, p_va_raw)

        iso = fit_isotonic_calibrator(p_tr, y_train)
        p_va_iso = apply_isotonic_calibrator(iso, p_va_raw)

        variants = [
            ("uncalibrated", p_va_raw, None),
            ("platt_sigmoid", p_va_platt, platt),
            ("isotonic", p_va_iso, iso),
        ]

        best_brier = float("inf")
        best_v = None
        for v_name, p_v, cal_obj in variants:
            m = evaluate_calibration(y_val, p_v)
            cal_rows.append({"model": name, "calibration": v_name, **m})
            if m["brier_score"] < best_brier:
                best_brier = m["brier_score"]
                best_v = (v_name, p_v, cal_obj)

        assert best_v is not None
        best_cal_name[name], best_cal_val[name], selected_calibrators[name] = best_v
        if best_v[2] is not None:
            joblib.dump({"method": best_v[0], "calibrator": best_v[2]}, models_dir / f"{name}_calibrator.joblib")

        # Reliability diagram
        ax = axes_cal[idx]
        for label, probs, style in [
            ("Uncalibrated", p_va_raw, "--"),
            ("Platt (sigmoid)", p_va_platt, "-"),
            ("Isotonic", p_va_iso, ":"),
        ]:
            frac_pos, mean_pred = calibration_curve(y_val, probs, n_bins=10, strategy="quantile")
            ax.plot(mean_pred, frac_pos, style, marker="o", markersize=4, label=label)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfect")
        ax.set_title(f"{name}\n(best Brier: {best_cal_name[name]})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Fraud Rate")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig_cal.tight_layout()
    cal_fig_path = figures_dir / "phase5_calibration_curves.png"
    fig_cal.savefig(cal_fig_path, dpi=300)
    plt.close(fig_cal)

    # Save calibration table
    cal_df = pd.DataFrame(cal_rows)
    cal_csv = tables_dir / "phase5_calibration.csv"
    cal_df.to_csv(cal_csv, index=False)

    cal_md_lines = [
        "# Phase 5: Probability Calibration (`train` OOF -> `val`, Test Sealed)",
        "",
        "| Model | Calibration | Brier Score | Log Loss | PR-AUC | ROC-AUC | ECE (10-bin) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in cal_df.iterrows():
        cal_md_lines.append(
            f"| {r['model']} | {r['calibration']} | {r['brier_score']:.6f} | "
            f"{r['log_loss']:.6f} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['ece_10bin']:.6f} |"
        )
    cal_md = tables_dir / "phase5_calibration.md"
    cal_md.write_text("\n".join(cal_md_lines) + "\n", encoding="utf-8")

    # Threshold sweep on val using best calibrated probabilities
    thresholds = np.linspace(0.01, 0.99, 99)
    thr_rows: list[dict[str, Any]] = []
    selected_config: dict[str, Any] = {
        "cost_fn": cost_fn,
        "cost_fp": cost_fp,
        "risk_score_formula": "100 * calibrated_P(fraud)",
        "candidates": {},
    }

    fig_pr, (ax_pr, ax_ab) = plt.subplots(1, 2, figsize=(12, 5))

    for name in CANDIDATES:
        p_va = best_cal_val[name]
        sweep = []
        for t in thresholds:
            m = compute_metrics(y_val, p_va, threshold=float(t))
            m["expected_cost"] = cost_fn * m["fn"] + cost_fp * m["fp"]
            sweep.append(m)
        sweep_df = pd.DataFrame(sweep)

        # Operating points
        op_default = compute_metrics(y_val, p_va, threshold=0.50)
        op_default["expected_cost"] = cost_fn * op_default["fn"] + cost_fp * op_default["fp"]

        op_f1 = sweep_df.loc[sweep_df["f1"].idxmax()].to_dict()
        op_cost = sweep_df.loc[sweep_df["expected_cost"].idxmin()].to_dict()

        low_burden = sweep_df[sweep_df["fp"] <= 10]
        if len(low_burden) > 0:
            op_low = low_burden.sort_values(["recall", "precision"], ascending=[False, False]).iloc[0].to_dict()
        else:
            op_low = op_default

        selected_config["candidates"][name] = {
            "best_calibration": best_cal_name[name],
            "default_0.50_threshold": 0.50,
            "max_f1_threshold": round(float(op_f1["threshold"]), 4),
            "cost_100to1_threshold": round(float(op_cost["threshold"]), 4),
            "low_burden_fp_le_10_threshold": round(float(op_low["threshold"]), 4),
        }

        for op_name, op in [
            ("default_0.50", op_default),
            ("max_f1", op_f1),
            ("cost_100to1", op_cost),
            ("low_burden_fp_le_10", op_low),
        ]:
            thr_rows.append({
                "model": name,
                "calibration": best_cal_name[name],
                "operating_point": op_name,
                "threshold": round(float(op["threshold"]), 4),
                "precision": round(float(op["precision"]), 4),
                "recall": round(float(op["recall"]), 4),
                "f1": round(float(op["f1"]), 4),
                "tp": int(op["tp"]),
                "fp": int(op["fp"]),
                "fn": int(op["fn"]),
                "tn": int(op["tn"]),
                "alert_rate_pct": round(float(op["alert_rate_pct"]), 4),
                "expected_cost": float(op["expected_cost"]),
            })

        # Plot PR curve & threshold vs alert burden
        prec_c, rec_c, _ = precision_recall_curve(y_val, p_va)
        ap = average_precision_score(y_val, p_va)
        ax_pr.plot(rec_c, prec_c, label=f"{name} (AP={ap:.3f})")
        ax_ab.plot(sweep_df["threshold"], sweep_df["alert_rate_pct"], label=name)

    ax_pr.set_title("Validation Precision-Recall Curves (Best Calibrated)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(fontsize=8)
    ax_pr.grid(alpha=0.3)

    ax_ab.set_title("Threshold vs. Alert Burden (%) on Validation")
    ax_ab.set_xlabel("Threshold")
    ax_ab.set_ylabel("Alert Rate (%)")
    ax_ab.set_yscale("log")
    ax_ab.legend(fontsize=8)
    ax_ab.grid(alpha=0.3)

    fig_pr.tight_layout()
    pr_fig_path = figures_dir / "phase5_pr_and_thresholds.png"
    fig_pr.savefig(pr_fig_path, dpi=300)
    plt.close(fig_pr)

    # Save threshold table
    thr_df = pd.DataFrame(thr_rows)
    thr_csv = tables_dir / "phase5_thresholds.csv"
    thr_df.to_csv(thr_csv, index=False)

    thr_md_lines = [
        "# Phase 5: Alert-Threshold Operating Points (`val`, Test Sealed)",
        "",
        f"- Cost assumption: `FN = {cost_fn:.0f}`, `FP = {cost_fp:.0f}` (100:1 ratio)",
        "- Risk score replacement: `risk_score = 100 * calibrated_P(fraud)` (0–100)",
        "",
        "| Model | Calibration | Operating Point | Thr | Prec | Rec | F1 | TP | FP | FN | TN | Alert % | Exp. Cost |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in thr_df.iterrows():
        thr_md_lines.append(
            f"| {r['model']} | {r['calibration']} | {r['operating_point']} | {r['threshold']:.2f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tn'])} | "
            f"{r['alert_rate_pct']:.3f}% | {r['expected_cost']:.0f} |"
        )
    thr_md = tables_dir / "phase5_thresholds.md"
    thr_md.write_text("\n".join(thr_md_lines) + "\n", encoding="utf-8")

    cfg_path = logs_dir / "phase5_selected_config.json"
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(selected_config, f, indent=2)

    print("\n".join(cal_md_lines))
    print("\n" + "\n".join(thr_md_lines))
    print(f"\nSaved {cal_csv}, {thr_csv}, {cfg_path}, {cal_fig_path}, {pr_fig_path}")


if __name__ == "__main__":
    main()
