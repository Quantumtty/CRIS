"""Phase 4: Stacking ensemble & architecture comparison (leak-free OOF).

- Feature set: drop_time (V1-V28 passthrough, Amount scaled with RobustScaler).
- Split: chronological 70/15/15 on deduplicated 283,726 rows. Test is SEALED.
- Base learners are evaluated with ONE shared StratifiedKFold(n_splits=5) OOF
  scheme on train, then refit on full train to produce val predictions.
- Meta-learners are trained strictly on OOF train probabilities and evaluated on val.
- Replaces SVC(probability=True) with CalibratedClassifierCV(SVC(...), ensemble=False).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.data import (  # noqa: E402
    chronological_split,
    deduplicate,
    load_config,
    load_raw_data,
)
from cris.evaluate import compute_metrics  # noqa: E402
from cris.features import NO_TIME_FEATURES, build_preprocessor  # noqa: E402


def build_base_learners(best_params: dict[str, Any], seed: int) -> dict[str, Pipeline | ImbPipeline]:
    xgb_p = {k.replace("clf__", ""): v for k, v in best_params["xgboost_tuned"]["best_params"].items()}
    dt_p = {k.replace("clf__", ""): v for k, v in best_params["decision_tree_tuned"]["best_params"].items()}
    rf_p = {
        k.replace("clf__", ""): v
        for k, v in best_params["random_forest_tuned"]["best_params"].items()
        if k != "clf__class_weight"
    }
    svm_p = {k.replace("clf__", ""): v for k, v in best_params["svm_rbf_rus_tuned"]["best_params"].items()}

    return {
        "xgboost_tuned": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("clf", XGBClassifier(**xgb_p, eval_metric="logloss", random_state=seed, n_jobs=-1)),
        ]),
        "rf_smote_0.1": ImbPipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("smote", SMOTE(sampling_strategy=0.1, random_state=seed)),
            ("clf", RandomForestClassifier(**rf_p, class_weight=None, random_state=seed, n_jobs=-1)),
        ]),
        "decision_tree_tuned": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("clf", DecisionTreeClassifier(**dt_p, random_state=seed)),
        ]),
        "svm_rbf_rus_calibrated": ImbPipeline([
            ("pre", build_preprocessor(scale_amount_time=True, include_time=False)),
            ("rus", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)),
            ("clf", CalibratedClassifierCV(SVC(kernel="rbf", **svm_p, random_state=seed), ensemble=False)),
        ]),
        "random_forest_balanced": Pipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("clf", RandomForestClassifier(
                n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=seed
            )),
        ]),
    }


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    seed = int(cfg["seed"])
    raw_path = ROOT / cfg["data"]["raw_path"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    preds_dir = ROOT / cfg["paths"]["predictions_dir"]
    models_dir = ROOT / cfg["paths"]["models_dir"] / "phase4"
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    for d in (tables_dir, preds_dir, models_dir):
        d.mkdir(parents=True, exist_ok=True)

    with open(logs_dir / "phase3_best_params.json", "r", encoding="utf-8") as f:
        best_params = json.load(f)["models"]

    df = deduplicate(load_raw_data(raw_path))
    train_df, val_df, test_df = chronological_split(
        df,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        time_col=cfg["data"]["time_col"],
    )
    del test_df  # Test split strictly sealed

    target = cfg["data"]["target_col"]
    X_train = train_df[NO_TIME_FEATURES]
    y_train = train_df[target].to_numpy()
    X_val = val_df[NO_TIME_FEATURES]
    y_val = val_df[target].to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    base_learners = build_base_learners(best_params, seed=seed)

    oof_train: dict[str, np.ndarray] = {}
    val_probs: dict[str, np.ndarray] = {}
    base_times: dict[str, float] = {}
    fitted_bases: dict[str, Any] = {}

    print("Generating shared 5-fold OOF predictions on train and fitting full-train base learners...")
    for name, pipe in base_learners.items():
        t0 = time.perf_counter()
        oof = np.zeros(len(y_train), dtype=float)
        if name != "random_forest_balanced":
            for tr_idx, va_idx in skf.split(X_train, y_train):
                est = clone(pipe)
                est.fit(X_train.iloc[tr_idx], y_train[tr_idx])
                oof[va_idx] = est.predict_proba(X_train.iloc[va_idx])[:, 1]
            oof_train[name] = oof

        full_est = clone(pipe)
        full_est.fit(X_train, y_train)
        val_probs[name] = full_est.predict_proba(X_val)[:, 1]
        fitted_bases[name] = full_est
        base_times[name] = time.perf_counter() - t0
        joblib.dump(full_est, models_dir / f"base_{name}.joblib")
        print(f"  base {name:24s} done in {base_times[name]:.1f}s")

    # Define stacking & soft-vote candidates
    candidates = [
        ("stack_paper_dt_xgb_svm_to_rf", ["xgboost_tuned", "svm_rbf_rus_calibrated", "decision_tree_tuned"], "rf"),
        ("stack_paper_dt_xgb_svm_to_lr", ["xgboost_tuned", "svm_rbf_rus_calibrated", "decision_tree_tuned"], "lr"),
        ("stack_rf_xgb_svm_to_lr", ["xgboost_tuned", "rf_smote_0.1", "svm_rbf_rus_calibrated"], "lr"),
        ("stack_rf_xgb_dt_svm_to_lr", ["xgboost_tuned", "rf_smote_0.1", "decision_tree_tuned", "svm_rbf_rus_calibrated"], "lr"),
        ("soft_vote_rf_xgb_svm", ["xgboost_tuned", "rf_smote_0.1", "svm_rbf_rus_calibrated"], "soft_vote"),
    ]

    rows: list[dict[str, Any]] = []
    meta_val_probs: dict[str, np.ndarray] = {}

    # Standalone reference rows
    for ref_name in ["xgboost_tuned", "rf_smote_0.1", "random_forest_balanced"]:
        m = compute_metrics(y_val, val_probs[ref_name], threshold=0.50)
        rows.append({
            "model": ref_name,
            "type": "standalone_ref",
            "train_sec": round(base_times[ref_name], 2),
            **m,
        })

    # Stacking & soft-vote rows
    for cand_name, base_list, meta_type in candidates:
        t0 = time.perf_counter()
        X_meta_tr = np.column_stack([oof_train[b] for b in base_list])
        X_meta_va = np.column_stack([val_probs[b] for b in base_list])
        total_time = sum(base_times[b] for b in base_list)

        if meta_type == "lr":
            meta = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
            meta.fit(X_meta_tr, y_train)
            p_val = meta.predict_proba(X_meta_va)[:, 1]
            joblib.dump({"base_names": base_list, "meta": meta, "type": "stack"}, models_dir / f"{cand_name}.joblib")
        elif meta_type == "rf":
            meta = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=-1)
            meta.fit(X_meta_tr, y_train)
            p_val = meta.predict_proba(X_meta_va)[:, 1]
            joblib.dump({"base_names": base_list, "meta": meta, "type": "stack"}, models_dir / f"{cand_name}.joblib")
        else:  # soft_vote
            p_val = X_meta_va.mean(axis=1)
            joblib.dump({"base_names": base_list, "meta": None, "type": "soft_vote"}, models_dir / f"{cand_name}.joblib")

        meta_val_probs[cand_name] = p_val
        total_time += time.perf_counter() - t0
        m = compute_metrics(y_val, p_val, threshold=0.50)
        rows.append({
            "model": cand_name,
            "type": "ensemble",
            "train_sec": round(total_time, 2),
            **m,
        })

    res_df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    csv_path = tables_dir / "phase4_stacking.csv"
    res_df.to_csv(csv_path, index=False)

    # Save OOF and val predictions for Phase 5
    oof_df = pd.DataFrame({"y_true": y_train, **oof_train})
    oof_df.to_csv(preds_dir / "phase4_oof_train.csv", index=False)

    val_pred_df = pd.DataFrame({"y_true": y_val, **val_probs, **meta_val_probs})
    val_pred_df.to_csv(preds_dir / "phase4_val_probs.csv", index=False)

    # Save markdown table
    md_lines = [
        "# Phase 4: Stacking & Ensemble Comparison (`train` 5-fold OOF -> `val`, Test Sealed)",
        "",
        "- Features: `drop_time` (`V1`–`V28` passthrough, `Amount` scaled with `RobustScaler`)",
        "- OOF scheme: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train` only",
        "- SVM calibration: `CalibratedClassifierCV(SVC(kernel='rbf', C=1.0, gamma=0.01), ensemble=False)` inside `RandomUnderSampler(0.1)` Pipeline",
        "- Threshold: `0.50` (default; calibrated and tuned in Phase 5)",
        "",
        "| Model | Type | PR-AUC | ROC-AUC | Bal. Acc | Acc (ref) | Prec | Rec | F1 | TP | FP | FN | TN | Alert % | Sec |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        md_lines.append(
            f"| {r['model']} | {r['type']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['accuracy_not_meaningful']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tn'])} | "
            f"{r['alert_rate_pct']:.3f}% | {r['train_sec']:.1f} |"
        )
    md_path = tables_dir / "phase4_stacking.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines))
    print(f"\nSaved {csv_path}")
    print(f"Saved {md_path}")
    print(f"Saved {preds_dir / 'phase4_oof_train.csv'}")
    print(f"Saved {preds_dir / 'phase4_val_probs.csv'}")


if __name__ == "__main__":
    main()
