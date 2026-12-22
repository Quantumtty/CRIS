"""Phase 6: ONE-SHOT final evaluation on the sealed chronological test split.

All models, calibrators, and thresholds are frozen from Phases 4-5.
No tuning, re-fitting, re-calibrating, or threshold selection happens here.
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
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.calibrate import (  # noqa: E402
    apply_isotonic_calibrator,
    apply_platt_calibrator,
    compute_ece,
)
from cris.data import (  # noqa: E402
    chronological_split,
    deduplicate,
    load_config,
    load_raw_data,
)
from cris.evaluate import compute_metrics  # noqa: E402
from cris.features import NO_TIME_FEATURES  # noqa: E402
from cris.score import compute_risk_score  # noqa: E402


def apply_saved_calibrator(cal_bundle: dict[str, Any] | None, p: np.ndarray) -> np.ndarray:
    if cal_bundle is None:
        return p
    method = cal_bundle["method"]
    cal = cal_bundle["calibrator"]
    if method == "platt_sigmoid":
        return apply_platt_calibrator(cal, p)
    if method == "isotonic":
        return apply_isotonic_calibrator(cal, p)
    return p


def stratified_bootstrap_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)

    pr_aucs = np.empty(n_boot)
    roc_aucs = np.empty(n_boot)
    precs = np.empty(n_boot)
    recs = np.empty(n_boot)
    f1s = np.empty(n_boot)

    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        s_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([s_pos, s_neg])
        yt = y_true[idx]
        yp = y_prob[idx]
        yd = (yp >= threshold).astype(int)

        pr_aucs[b] = average_precision_score(yt, yp)
        roc_aucs[b] = roc_auc_score(yt, yp)
        precs[b] = precision_score(yt, yd, zero_division=0)
        recs[b] = recall_score(yt, yd, zero_division=0)
        f1s[b] = f1_score(yt, yd, zero_division=0)

    def ci(arr: np.ndarray) -> tuple[float, float]:
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "pr_auc": ci(pr_aucs),
        "roc_auc": ci(roc_aucs),
        "precision": ci(precs),
        "recall": ci(recs),
        "f1": ci(f1s),
    }


def fmt_ci(val: float, ci: tuple[float, float]) -> str:
    return f"{val:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]"


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    seed = int(cfg["seed"])
    cost_fn = float(cfg["threshold"]["cost_fn"])
    cost_fp = float(cfg["threshold"]["cost_fp"])
    raw_path = ROOT / cfg["data"]["raw_path"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    preds_dir = ROOT / cfg["paths"]["predictions_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    m4_dir = ROOT / cfg["paths"]["models_dir"] / "phase4"
    m5_dir = ROOT / cfg["paths"]["models_dir"] / "phase5"
    for d in (tables_dir, figures_dir, preds_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Load frozen validation-chosen thresholds
    with open(logs_dir / "phase5_selected_config.json", "r", encoding="utf-8") as f:
        sel_cfg = json.load(f)["candidates"]

    df = deduplicate(load_raw_data(raw_path))
    train_df, _, test_df = chronological_split(
        df,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        time_col=cfg["data"]["time_col"],
    )
    target = cfg["data"]["target_col"]
    X_train = train_df[NO_TIME_FEATURES]
    y_train = train_df[target].to_numpy()
    X_test = test_df[NO_TIME_FEATURES]
    y_test = test_df[target].to_numpy()
    print(f"ONE-SHOT TEST EVALUATION: {len(y_test):,} rows, {int(y_test.sum())} fraud ({100.0 * y_test.mean():.4f}%)")

    # Predict base models once on test
    base_names = ["xgboost_tuned", "rf_smote_0.1", "svm_rbf_rus_calibrated", "random_forest_balanced"]
    test_raw: dict[str, np.ndarray] = {}
    for b in base_names:
        model = joblib.load(m4_dir / f"base_{b}.joblib")
        test_raw[b] = model.predict_proba(X_test)[:, 1]

    # Stack model raw test probs
    stack_bundle = joblib.load(m4_dir / "stack_rf_xgb_svm_to_lr.joblib")
    X_meta_test = np.column_stack([test_raw[b] for b in stack_bundle["base_names"]])
    test_raw["stack_rf_xgb_svm_to_lr"] = stack_bundle["meta"].predict_proba(X_meta_test)[:, 1]

    # Dummy baseline
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    test_raw["dummy_most_frequent"] = dummy.predict_proba(X_test)[:, 1]

    # Apply frozen calibrators
    def load_cal(name: str) -> dict[str, Any] | None:
        p = m5_dir / f"{name}_calibrator.joblib"
        return joblib.load(p) if p.exists() else None

    test_cal: dict[str, np.ndarray] = {
        "stack_rf_xgb_svm_to_lr": apply_saved_calibrator(load_cal("stack_rf_xgb_svm_to_lr"), test_raw["stack_rf_xgb_svm_to_lr"]),
        "random_forest_balanced": apply_saved_calibrator(load_cal("random_forest_balanced"), test_raw["random_forest_balanced"]),
        "xgboost_tuned": test_raw["xgboost_tuned"],  # uncalibrated won in Phase 5
        "rf_smote_0.1": apply_saved_calibrator(load_cal("rf_smote_0.1"), test_raw["rf_smote_0.1"]),
        "dummy_most_frequent": test_raw["dummy_most_frequent"],
    }

    # Save raw & calibrated test probabilities
    probs_out = pd.DataFrame({"y_true": y_test})
    for k, v in test_raw.items():
        probs_out[f"{k}_raw"] = v
    for k, v in test_cal.items():
        probs_out[f"{k}_cal"] = v
    probs_out.to_csv(preds_dir / "phase6_test_probs.csv", index=False)

    # Operating points to evaluate (frozen from Phase 5)
    eval_plan = [
        ("stack_rf_xgb_svm_to_lr", "platt_sigmoid", "default_0.50", sel_cfg["stack_rf_xgb_svm_to_lr"]["default_0.50_threshold"]),
        ("stack_rf_xgb_svm_to_lr", "platt_sigmoid", "max_f1", sel_cfg["stack_rf_xgb_svm_to_lr"]["max_f1_threshold"]),
        ("stack_rf_xgb_svm_to_lr", "platt_sigmoid", "cost_100to1", sel_cfg["stack_rf_xgb_svm_to_lr"]["cost_100to1_threshold"]),
        ("stack_rf_xgb_svm_to_lr", "platt_sigmoid", "low_burden_fp_le_10", sel_cfg["stack_rf_xgb_svm_to_lr"]["low_burden_fp_le_10_threshold"]),
        ("random_forest_balanced", "isotonic", "default_0.50", sel_cfg["random_forest_balanced"]["default_0.50_threshold"]),
        ("random_forest_balanced", "isotonic", "max_f1", sel_cfg["random_forest_balanced"]["max_f1_threshold"]),
        ("random_forest_balanced", "isotonic", "cost_100to1", sel_cfg["random_forest_balanced"]["cost_100to1_threshold"]),
        ("random_forest_balanced", "isotonic", "low_burden_fp_le_10", sel_cfg["random_forest_balanced"]["low_burden_fp_le_10_threshold"]),
        ("xgboost_tuned", "uncalibrated", "default_0.50", sel_cfg["xgboost_tuned"]["default_0.50_threshold"]),
        ("xgboost_tuned", "uncalibrated", "max_f1", sel_cfg["xgboost_tuned"]["max_f1_threshold"]),
        ("xgboost_tuned", "uncalibrated", "cost_100to1", sel_cfg["xgboost_tuned"]["cost_100to1_threshold"]),
        ("rf_smote_0.1", "isotonic", "default_0.50", sel_cfg["rf_smote_0.1"]["default_0.50_threshold"]),
        ("rf_smote_0.1", "isotonic", "max_f1", sel_cfg["rf_smote_0.1"]["max_f1_threshold"]),
        ("dummy_most_frequent", "none", "default_0.50", 0.50),
    ]

    rows: list[dict[str, Any]] = []
    for name, cal_label, op_name, thr in eval_plan:
        p = test_cal[name]
        m = compute_metrics(y_test, p, threshold=float(thr))
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        ll = float(log_loss(y_test, p_clip))
        ece = compute_ece(y_test, p, n_bins=10)
        exp_cost = cost_fn * m["fn"] + cost_fp * m["fp"]

        if name == "dummy_most_frequent":
            cis = {k: (m[k], m[k]) for k in ("pr_auc", "roc_auc", "precision", "recall", "f1")}
        else:
            cis = stratified_bootstrap_cis(y_test, p, threshold=float(thr), n_boot=2000, seed=seed)

        rows.append({
            "model": name,
            "calibration": cal_label,
            "operating_point": op_name,
            "threshold": float(thr),
            "pr_auc": m["pr_auc"],
            "pr_auc_lo": cis["pr_auc"][0],
            "pr_auc_hi": cis["pr_auc"][1],
            "roc_auc": m["roc_auc"],
            "roc_auc_lo": cis["roc_auc"][0],
            "roc_auc_hi": cis["roc_auc"][1],
            "brier_score": m["brier_score"],
            "log_loss": ll,
            "ece_10bin": ece,
            "balanced_accuracy": m["balanced_accuracy"],
            "accuracy_not_meaningful": m["accuracy_not_meaningful"],
            "precision": m["precision"],
            "precision_lo": cis["precision"][0],
            "precision_hi": cis["precision"][1],
            "recall": m["recall"],
            "recall_lo": cis["recall"][0],
            "recall_hi": cis["recall"][1],
            "f1": m["f1"],
            "f1_lo": cis["f1"][0],
            "f1_hi": cis["f1"][1],
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tn": m["tn"],
            "alert_rate_pct": m["alert_rate_pct"],
            "expected_cost": exp_cost,
        })

    res_df = pd.DataFrame(rows)
    csv_path = tables_dir / "phase6_final_test.csv"
    res_df.to_csv(csv_path, index=False)

    md_lines = [
        "# Phase 6: Final One-Shot Sealed Test Evaluation",
        "",
        f"- Test set: `{len(y_test):,}` rows, `{int(y_test.sum())}` fraud (`{100.0 * y_test.mean():.4f}%`), chronological last 15%",
        "- Bootstrap: 2,000 stratified resamples (`seed=42`) for 95% CIs",
        f"- Cost assumption: `FN = {cost_fn:.0f}`, `FP = {cost_fp:.0f}`",
        "",
        "| Model | Cal | Op Point | Thr | PR-AUC [95% CI] | ROC-AUC | Brier | ECE | Prec | Rec | F1 [95% CI] | TP | FP | FN | TN | Alert % | Cost |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        pr_str = fmt_ci(r["pr_auc"], (r["pr_auc_lo"], r["pr_auc_hi"]))
        f1_str = fmt_ci(r["f1"], (r["f1_lo"], r["f1_hi"]))
        md_lines.append(
            f"| {r['model']} | {r['calibration']} | {r['operating_point']} | {r['threshold']:.2f} | "
            f"{pr_str} | {r['roc_auc']:.4f} | {r['brier_score']:.6f} | {r['ece_10bin']:.6f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {f1_str} | "
            f"{int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tn'])} | "
            f"{r['alert_rate_pct']:.3f}% | {r['expected_cost']:.0f} |"
        )
    md_path = tables_dir / "phase6_final_test.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Figure 1: Side-by-side PR and ROC curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    plot_models = [
        ("stack_rf_xgb_svm_to_lr", "Stack (RF+XGB+SVM->LR, Platt)"),
        ("random_forest_balanced", "RF Balanced (Isotonic)"),
        ("xgboost_tuned", "XGBoost Tuned (Uncal)"),
        ("rf_smote_0.1", "RF SMOTE 0.1 (Isotonic)"),
    ]
    for key, label in plot_models:
        p = test_cal[key]
        prec_c, rec_c, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        ax1.plot(rec_c, prec_c, label=f"{label} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_test, p)
        auc = roc_auc_score(y_test, p)
        ax2.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")

    ax1.set_title("Test Precision-Recall Curves")
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax2.set_title("Test ROC Curves")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(figures_dir / "phase6_test_pr_roc_curves.png", dpi=300)
    plt.close(fig)

    # Figure 2: Confusion matrices
    cm_specs = [
        ("stack_rf_xgb_svm_to_lr", sel_cfg["stack_rf_xgb_svm_to_lr"]["max_f1_threshold"], "Stack (max_f1)"),
        ("stack_rf_xgb_svm_to_lr", sel_cfg["stack_rf_xgb_svm_to_lr"]["low_burden_fp_le_10_threshold"], "Stack (low_burden)"),
        ("random_forest_balanced", sel_cfg["random_forest_balanced"]["max_f1_threshold"], "RF Balanced (max_f1)"),
        ("xgboost_tuned", sel_cfg["xgboost_tuned"]["max_f1_threshold"], "XGBoost Tuned (max_f1)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, (key, thr, title) in zip(axes.ravel(), cm_specs):
        yd = (test_cal[key] >= float(thr)).astype(int)
        cm = confusion_matrix(y_test, yd, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="black", fontsize=12, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Legit", "Pred Fraud"])
        ax.set_yticklabels(["True Legit", "True Fraud"])
        ax.set_title(f"{title}\n(thr={thr:.2f})")
    fig.tight_layout()
    fig.savefig(figures_dir / "phase6_confusion_matrices.png", dpi=300)
    plt.close(fig)

    # Figure 3: Calibrated Risk Score distribution (0-100) for primary model
    rs = compute_risk_score(test_cal["stack_rf_xgb_svm_to_lr"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(rs[y_test == 0], bins=40, alpha=0.7, label="Legitimate", log=True)
    ax.hist(rs[y_test == 1], bins=40, alpha=0.7, label="Fraud", log=True)
    ax.axvline(sel_cfg["stack_rf_xgb_svm_to_lr"]["low_burden_fp_le_10_threshold"] * 100.0, color="orange", linestyle="--", label="Review threshold")
    ax.axvline(sel_cfg["stack_rf_xgb_svm_to_lr"]["max_f1_threshold"] * 100.0, color="red", linestyle="--", label="High threshold")
    ax.set_title("Test Calibrated Risk Score Distribution (Stack RF+XGB+SVM->LR, Platt)")
    ax.set_xlabel("Risk Score (0–100)")
    ax.set_ylabel("Count (log scale)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "phase6_risk_score_distribution.png", dpi=300)
    plt.close(fig)

    print("\n".join(md_lines))
    print(f"\nSaved {csv_path}, {md_path}, {preds_dir / 'phase6_test_probs.csv'}, and 3 figures.")


if __name__ == "__main__":
    main()
