"""Phase 3: Hyperparameter tuning, RBF SVM candidate, and imbalance handling.

- Feature set: drop_time (V1-V28 passthrough, Amount scaled with RobustScaler).
- CV: StratifiedKFold(n_splits=3, shuffle=True, random_state=seed) inside train ONLY.
- Metric optimized: average_precision (PR-AUC).
- Test split is completely sealed and NEVER touched in this script.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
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


def clean_params(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in params.items():
        if isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    seed = int(cfg["seed"])
    raw_path = ROOT / cfg["data"]["raw_path"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    models_dir = ROOT / cfg["paths"]["models_dir"] / "phase3"
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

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

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    spw = neg_count / pos_count
    print(f"Train: {len(y_train):,} rows ({pos_count} fraud, spw={spw:.2f}) | Val: {len(y_val):,} rows ({int(y_val.sum())} fraud)")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)

    searches: dict[str, tuple[Pipeline | ImbPipeline, dict[str, list[Any]], int]] = {
        "logreg_tuned": (
            Pipeline([
                ("pre", build_preprocessor(scale_amount_time=True, include_time=False)),
                ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
            ]),
            {
                "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                "clf__class_weight": [None, "balanced"],
            },
            12,
        ),
        "decision_tree_tuned": (
            Pipeline([
                ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
                ("clf", DecisionTreeClassifier(random_state=seed)),
            ]),
            {
                "clf__max_depth": [3, 5, 7, 10, 15, None],
                "clf__min_samples_leaf": [1, 2, 5, 10, 20],
                "clf__class_weight": [None, "balanced"],
            },
            15,
        ),
        "random_forest_tuned": (
            Pipeline([
                ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
                ("clf", RandomForestClassifier(random_state=seed, n_jobs=-1)),
            ]),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [8, 12, 20, None],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2"],
                "clf__class_weight": [None, "balanced", "balanced_subsample"],
            },
            10,
        ),
        "xgboost_tuned": (
            Pipeline([
                ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
                ("clf", XGBClassifier(
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                )),
            ]),
            {
                "clf__n_estimators": [100, 200, 300],
                "clf__max_depth": [3, 4, 6, 8],
                "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
                "clf__subsample": [0.7, 0.85, 1.0],
                "clf__colsample_bytree": [0.7, 0.85, 1.0],
                "clf__min_child_weight": [1, 3, 5],
                "clf__scale_pos_weight": [1.0, 10.0, 50.0, float(round(spw, 2))],
            },
            16,
        ),
        "svm_rbf_rus_tuned": (
            ImbPipeline([
                ("pre", build_preprocessor(scale_amount_time=True, include_time=False)),
                ("rus", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)),
                ("clf", SVC(kernel="rbf", probability=True, random_state=seed)),
            ]),
            {
                "clf__C": [0.1, 1.0, 5.0, 10.0],
                "clf__gamma": ["scale", 0.01, 0.05, 0.1],
            },
            8,
        ),
    }

    rows: list[dict[str, Any]] = []
    best_params_log: dict[str, Any] = {
        "cv": "StratifiedKFold(n_splits=3, shuffle=True, random_state=42)",
        "features": "drop_time",
        "svm_sampling": "RandomUnderSampler(sampling_strategy=0.1, random_state=42) -> 366 fraud + 3,660 legit (4,026 rows, 1:10 ratio)",
        "models": {},
    }
    best_estimators: dict[str, Any] = {}

    for name, (pipe, param_dist, n_iter) in searches.items():
        print(f"\n--- Tuning {name} (n_iter={n_iter}) ---")
        t0 = time.perf_counter()
        rs = RandomizedSearchCV(
            estimator=pipe,
            param_distributions=param_dist,
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            n_jobs=1,
            random_state=seed,
            refit=True,
        )
        rs.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        best_est = rs.best_estimator_
        best_estimators[name] = best_est
        y_prob = best_est.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, y_prob, threshold=0.50)

        joblib.dump(best_est, models_dir / f"{name}.joblib")
        best_params_log["models"][name] = {
            "cv_pr_auc_mean": round(float(rs.best_score_), 6),
            "best_params": clean_params(rs.best_params_),
            "fit_sec": round(fit_sec, 2),
        }

        row = {
            "model": name,
            "imbalance": "tuned",
            "cv_pr_auc": round(float(rs.best_score_), 4),
            "train_sec": round(fit_sec, 2),
            **metrics,
        }
        rows.append(row)
        print(
            f"{name:22s} | CV PR-AUC={rs.best_score_:.4f} | Val PR-AUC={metrics['pr_auc']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | FP={metrics['fp']} | {fit_sec:.1f}s"
        )

    # Imbalance comparison on val using best RF and best XGB params (without class_weight / spw)
    rf_base_params = {
        k.replace("clf__", ""): v
        for k, v in best_params_log["models"]["random_forest_tuned"]["best_params"].items()
        if k != "clf__class_weight"
    }
    xgb_base_params = {
        k.replace("clf__", ""): v
        for k, v in best_params_log["models"]["xgboost_tuned"]["best_params"].items()
        if k != "clf__scale_pos_weight"
    }

    imbalance_experiments = {
        "rf_smote_0.1": ImbPipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("smote", SMOTE(sampling_strategy=0.1, random_state=seed)),
            ("clf", RandomForestClassifier(**rf_base_params, class_weight=None, random_state=seed, n_jobs=-1)),
        ]),
        "rf_rus_0.1": ImbPipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("rus", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)),
            ("clf", RandomForestClassifier(**rf_base_params, class_weight=None, random_state=seed, n_jobs=-1)),
        ]),
        "xgb_smote_0.1": ImbPipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("smote", SMOTE(sampling_strategy=0.1, random_state=seed)),
            ("clf", XGBClassifier(**xgb_base_params, scale_pos_weight=1.0, eval_metric="logloss", random_state=seed, n_jobs=-1)),
        ]),
        "xgb_rus_0.1": ImbPipeline([
            ("pre", build_preprocessor(scale_amount_time=False, include_time=False)),
            ("rus", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)),
            ("clf", XGBClassifier(**xgb_base_params, scale_pos_weight=1.0, eval_metric="logloss", random_state=seed, n_jobs=-1)),
        ]),
    }

    for name, pipe in imbalance_experiments.items():
        print(f"\n--- Imbalance experiment: {name} ---")
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0
        y_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, y_prob, threshold=0.50)
        joblib.dump(pipe, models_dir / f"{name}.joblib")
        row = {
            "model": name,
            "imbalance": "SMOTE(0.1)" if "smote" in name else "RUS(0.1)",
            "cv_pr_auc": float("nan"),
            "train_sec": round(fit_sec, 2),
            **metrics,
        }
        rows.append(row)
        print(
            f"{name:22s} | Val PR-AUC={metrics['pr_auc']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | P={metrics['precision']:.4f} | "
            f"R={metrics['recall']:.4f} | FP={metrics['fp']} | {fit_sec:.1f}s"
        )

    # Save JSON params
    params_path = logs_dir / "phase3_best_params.json"
    with open(params_path, "w", encoding="utf-8") as f:
        json.dump(best_params_log, f, indent=2)

    # Save CSV and Markdown
    res_df = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    csv_path = tables_dir / "phase3_tuned_models.csv"
    res_df.to_csv(csv_path, index=False)

    md_lines = [
        "# Phase 3: Tuned Models & Imbalance Comparison (`train -> val`, Test Sealed)",
        "",
        "- Features: `drop_time` (`V1`–`V28` passthrough, `Amount` scaled with `RobustScaler` in Pipeline)",
        "- CV: `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` on `train` only, optimizing `average_precision` (PR-AUC)",
        "- SVM sampling: `RandomUnderSampler(sampling_strategy=0.1, random_state=42)` inside Pipeline (366 fraud + 3,660 legit = 4,026 rows)",
        "- Threshold: `0.50` (default; tuned in Phase 5)",
        "",
        "| Model | CV PR-AUC | Val PR-AUC | ROC-AUC | Bal. Acc | Acc (ref) | Prec | Rec | F1 | TP | FP | FN | TN | Alert % | Sec |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        cv_str = f"{r['cv_pr_auc']:.4f}" if pd.notna(r["cv_pr_auc"]) else "—"
        md_lines.append(
            f"| {r['model']} | {cv_str} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['accuracy_not_meaningful']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tn'])} | "
            f"{r['alert_rate_pct']:.3f}% | {r['train_sec']:.1f} |"
        )
    md_path = tables_dir / "phase3_tuned_models.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved {params_path}")
    print(f"Saved {csv_path}")
    print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
