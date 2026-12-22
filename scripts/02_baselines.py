"""Phase 2: Leak-free baseline models on chronological train -> val split.

NOTE: The test split is sealed and NOT evaluated in this script. It is only
checked for zero duplicate feature rows crossing the val/test boundary.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.data import (  # noqa: E402
    chronological_split,
    deduplicate,
    load_config,
    load_raw_data,
)
from cris.evaluate import compute_metrics  # noqa: E402
from cris.features import ALL_FEATURES  # noqa: E402
from cris.models import build_baseline_pipelines  # noqa: E402


def count_boundary_overlaps(df_a: pd.DataFrame, df_b: pd.DataFrame, cols: list[str]) -> int:
    """Count exact duplicate feature rows present in both df_a and df_b."""
    a_keys = set(map(tuple, df_a[cols].to_numpy()))
    b_keys = set(map(tuple, df_b[cols].to_numpy()))
    return len(a_keys & b_keys)


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    seed = int(cfg["seed"])
    raw_path = ROOT / cfg["data"]["raw_path"]
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_data(raw_path)
    df = deduplicate(df)
    train_df, val_df, test_df = chronological_split(
        df,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        time_col=cfg["data"]["time_col"],
    )

    # Confirm zero duplicate feature rows cross split boundaries
    tv_overlap = count_boundary_overlaps(train_df, val_df, ALL_FEATURES)
    vt_overlap = count_boundary_overlaps(val_df, test_df, ALL_FEATURES)
    print(f"Boundary duplicate feature rows: train/val={tv_overlap}, val/test={vt_overlap}")
    assert tv_overlap == 0, f"Found {tv_overlap} duplicate feature rows across train/val!"
    assert vt_overlap == 0, f"Found {vt_overlap} duplicate feature rows across val/test!"

    # Seal test split immediately — do NOT touch test labels or features beyond overlap check
    del test_df

    target = cfg["data"]["target_col"]
    X_train = train_df[ALL_FEATURES]
    y_train = train_df[target].to_numpy()
    X_val = val_df[ALL_FEATURES]
    y_val = val_df[target].to_numpy()

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count
    print(f"Train class balance: neg={neg_count}, pos={pos_count}, scale_pos_weight={scale_pos_weight:.2f}")

    rows = []
    for include_time in [True, False]:
        pipelines = build_baseline_pipelines(
            scale_pos_weight=scale_pos_weight,
            seed=seed,
            include_time=include_time,
        )
        time_label = "with_time" if include_time else "drop_time"
        for name, pipe in pipelines.items():
            if name == "dummy_most_frequent" and not include_time:
                continue  # Dummy ignores features; run once
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            y_prob = pipe.predict_proba(X_val)[:, 1]
            elapsed = time.perf_counter() - t0
            metrics = compute_metrics(y_val, y_prob, threshold=0.50)
            row = {
                "model": name,
                "features": time_label,
                "fit_eval_sec": round(elapsed, 2),
                **metrics,
            }
            rows.append(row)
            print(
                f"[{time_label}] {name:24s} | PR-AUC={metrics['pr_auc']:.4f} | "
                f"ROC-AUC={metrics['roc_auc']:.4f} | P={metrics['precision']:.4f} | "
                f"R={metrics['recall']:.4f} | F1={metrics['f1']:.4f} | "
                f"FP={metrics['fp']} | Alert%={metrics['alert_rate_pct']:.3f}%"
            )

    res_df = pd.DataFrame(rows)
    csv_path = tables_dir / "phase2_baselines.csv"
    res_df.to_csv(csv_path, index=False)

    # Save concise markdown summary
    md_lines = [
        "# Phase 2: Validation Baselines (Chronological `train -> val`, Test Sealed)",
        "",
        f"- Boundary duplicate feature rows: `train/val={tv_overlap}`, `val/test={vt_overlap}`",
        f"- Train: {len(y_train):,} rows ({pos_count} fraud); `scale_pos_weight={scale_pos_weight:.2f}`",
        f"- Validation: {len(y_val):,} rows ({int(y_val.sum())} fraud, {100.0 * y_val.mean():.4f}%)",
        "- Threshold: `0.50` (default, untuned)",
        "",
        "| Model | Features | PR-AUC | ROC-AUC | Bal. Acc | Acc (ref only) | Prec | Rec | F1 | TP | FP | FN | TN | Alert % |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in res_df.iterrows():
        md_lines.append(
            f"| {r['model']} | {r['features']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['accuracy_not_meaningful']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{int(r['tp'])} | {int(r['fp'])} | {int(r['fn'])} | {int(r['tn'])} | "
            f"{r['alert_rate_pct']:.3f}% |"
        )
    md_path = tables_dir / "phase2_baselines.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved {csv_path}")
    print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
