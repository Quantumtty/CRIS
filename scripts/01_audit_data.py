"""Phase 0 verification + Phase 1 data audit script."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.data import (  # noqa: E402
    chronological_split,
    deduplicate,
    load_config,
    load_raw_data,
    verify_and_write_manifest,
)


def main() -> None:
    cfg = load_config(ROOT / "config.yaml")
    raw_path = ROOT / cfg["data"]["raw_path"]
    manifest_path = ROOT / cfg["paths"]["logs_dir"] / "data_manifest.json"
    tables_dir = ROOT / cfg["paths"]["tables_dir"]
    logs_dir = ROOT / cfg["paths"]["logs_dir"]
    tables_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0: verify and write manifest
    manifest = verify_and_write_manifest(raw_path, manifest_path)
    print(f"Manifest written to {manifest_path}")
    print(f"SHA-256: {manifest['sha256']}")

    # Phase 1: audit
    df = load_raw_data(raw_path)
    raw_rows = len(df)
    raw_fraud = int((df["Class"] == 1).sum())
    raw_legit = int((df["Class"] == 0).sum())
    raw_fraud_rate = raw_fraud / raw_rows

    dup_mask = df.duplicated(keep="first")
    dup_total = int(dup_mask.sum())
    dup_fraud = int(df.loc[dup_mask, "Class"].sum())
    dup_legit = dup_total - dup_fraud

    df_dedup = deduplicate(df)
    dedup_rows = len(df_dedup)
    dedup_fraud = int((df_dedup["Class"] == 1).sum())
    dedup_legit = int((df_dedup["Class"] == 0).sum())
    dedup_fraud_rate = dedup_fraud / dedup_rows

    # Chronological split summary (on deduplicated data)
    train_df, val_df, test_df = chronological_split(
        df_dedup,
        train_frac=cfg["split"]["train_frac"],
        val_frac=cfg["split"]["val_frac"],
        time_col=cfg["data"]["time_col"],
    )

    splits_summary = []
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        n = len(part)
        f_cnt = int((part["Class"] == 1).sum())
        splits_summary.append(
            {
                "split": name,
                "rows": n,
                "legitimate": n - f_cnt,
                "fraud": f_cnt,
                "fraud_rate": round(f_cnt / n, 6),
                "fraud_rate_pct": round(100.0 * f_cnt / n, 4),
                "time_min": float(part["Time"].min()),
                "time_max": float(part["Time"].max()),
            }
        )

    # Time-binned fraud rate (4 equal time bins over deduplicated data)
    df_dedup_time = df_dedup.copy()
    df_dedup_time["time_bin"] = pd.cut(df_dedup_time["Time"], bins=4)
    time_bins = (
        df_dedup_time.groupby("time_bin", observed=False)["Class"]
        .agg(rows="count", fraud="sum")
        .reset_index()
    )
    time_bins["fraud_rate_pct"] = (100.0 * time_bins["fraud"] / time_bins["rows"]).round(4)

    # Summary stats for Time and Amount
    time_stats = df_dedup["Time"].describe().to_dict()
    amount_stats = df_dedup["Amount"].describe().to_dict()
    amount_fraud_stats = df_dedup.loc[df_dedup["Class"] == 1, "Amount"].describe().to_dict()
    amount_legit_stats = df_dedup.loc[df_dedup["Class"] == 0, "Amount"].describe().to_dict()

    # Build data_audit.csv
    audit_rows = [
        {"metric": "raw_rows", "value": raw_rows},
        {"metric": "raw_columns", "value": int(df.shape[1])},
        {"metric": "raw_legitimate", "value": raw_legit},
        {"metric": "raw_fraud", "value": raw_fraud},
        {"metric": "raw_fraud_rate_pct", "value": round(100.0 * raw_fraud_rate, 4)},
        {"metric": "missing_values_total", "value": int(df.isna().sum().sum())},
        {"metric": "exact_duplicate_rows_total", "value": dup_total},
        {"metric": "exact_duplicate_rows_fraud", "value": dup_fraud},
        {"metric": "exact_duplicate_rows_legit", "value": dup_legit},
        {"metric": "dedup_rows", "value": dedup_rows},
        {"metric": "dedup_legitimate", "value": dedup_legit},
        {"metric": "dedup_fraud", "value": dedup_fraud},
        {"metric": "dedup_fraud_rate_pct", "value": round(100.0 * dedup_fraud_rate, 4)},
        {"metric": "dtypes_summary", "value": "; ".join(f"{k}:{v}" for k, v in df.dtypes.value_counts().items())},
        {"metric": "time_min", "value": round(time_stats["min"], 2)},
        {"metric": "time_max", "value": round(time_stats["max"], 2)},
        {"metric": "time_mean", "value": round(time_stats["mean"], 2)},
        {"metric": "time_std", "value": round(time_stats["std"], 2)},
        {"metric": "amount_min", "value": round(amount_stats["min"], 2)},
        {"metric": "amount_median", "value": round(amount_stats["50%"], 2)},
        {"metric": "amount_mean", "value": round(amount_stats["mean"], 2)},
        {"metric": "amount_max", "value": round(amount_stats["max"], 2)},
        {"metric": "amount_fraud_median", "value": round(amount_fraud_stats["50%"], 2)},
        {"metric": "amount_fraud_mean", "value": round(amount_fraud_stats["mean"], 2)},
        {"metric": "amount_legit_median", "value": round(amount_legit_stats["50%"], 2)},
        {"metric": "amount_legit_mean", "value": round(amount_legit_stats["mean"], 2)},
    ]
    for s in splits_summary:
        prefix = f"split_{s['split']}"
        audit_rows.append({"metric": f"{prefix}_rows", "value": s["rows"]})
        audit_rows.append({"metric": f"{prefix}_fraud", "value": s["fraud"]})
        audit_rows.append({"metric": f"{prefix}_fraud_rate_pct", "value": s["fraud_rate_pct"]})

    audit_df = pd.DataFrame(audit_rows)
    audit_csv_path = tables_dir / "data_audit.csv"
    audit_df.to_csv(audit_csv_path, index=False)

    # Also save markdown report
    audit_md_lines = [
        "# Data Audit Report",
        "",
        f"- **Raw file:** `{manifest['file_path']}`",
        f"- **SHA-256:** `{manifest['sha256']}`",
        f"- **Raw rows / cols:** {raw_rows:,} rows, {df.shape[1]} columns",
        f"- **Missing values:** {int(df.isna().sum().sum())}",
        f"- **Raw class counts:** legitimate={raw_legit:,}, fraud={raw_fraud:,} ({100.0 * raw_fraud_rate:.4f}%)",
        f"- **Exact duplicate rows:** {dup_total:,} total ({dup_fraud} fraud, {dup_legit:,} legitimate)",
        f"- **Deduplicated rows:** {dedup_rows:,} (legitimate={dedup_legit:,}, fraud={dedup_fraud:,}, {100.0 * dedup_fraud_rate:.4f}%)",
        "",
        "## Decision on Deduplication",
        "",
        "Exact duplicates are removed **before splitting** so that identical transactions cannot appear across train, validation, and test sets. Note that 20% of 283,726 (deduplicated) is 56,745.2 (~56,746), which matches the old paper's test set size of 56,746 (TN+FP+FN+TP = 55132+1519+12+83 = 56,746).",
        "",
        "## Chronological Split (70 / 15 / 15 by Time, deduplicated)",
        "",
        "| Split | Rows | Fraud | Fraud Rate (%) | Time Min | Time Max |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in splits_summary:
        audit_md_lines.append(
            f"| {s['split']} | {s['rows']:,} | {s['fraud']} | {s['fraud_rate_pct']:.4f} | {s['time_min']:.0f} | {s['time_max']:.0f} |"
        )

    audit_md_lines += [
        "",
        "## Fraud Rate Over Time (4 equal Time bins, deduplicated)",
        "",
        "| Time Bin | Rows | Fraud | Fraud Rate (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for _, row in time_bins.iterrows():
        audit_md_lines.append(
            f"| {row['time_bin']} | {int(row['rows']):,} | {int(row['fraud'])} | {row['fraud_rate_pct']:.4f} |"
        )

    audit_md_lines += [
        "",
        "## Summary Statistics (deduplicated)",
        "",
        f"- `Time`: min={time_stats['min']:.2f}, max={time_stats['max']:.2f}, mean={time_stats['mean']:.2f}, std={time_stats['std']:.2f}",
        f"- `Amount` (all): min={amount_stats['min']:.2f}, median={amount_stats['50%']:.2f}, mean={amount_stats['mean']:.2f}, max={amount_stats['max']:.2f}",
        f"- `Amount` (fraud): median={amount_fraud_stats['50%']:.2f}, mean={amount_fraud_stats['mean']:.2f}",
        f"- `Amount` (legitimate): median={amount_legit_stats['50%']:.2f}, mean={amount_legit_stats['mean']:.2f}",
        "",
        "## Important Feature Note",
        "",
        "`V1`–`V28` are anonymous PCA components produced by the dataset providers for confidentiality. They **must not** be given domain or business meanings.",
    ]

    audit_md_path = logs_dir / "data_audit.md"
    audit_md_path.write_text("\n".join(audit_md_lines) + "\n", encoding="utf-8")

    print(f"Audit CSV written to {audit_csv_path}")
    print(f"Audit MD written to {audit_md_path}")
    print(json.dumps({
        "raw_rows": raw_rows,
        "raw_fraud": raw_fraud,
        "dup_total": dup_total,
        "dup_fraud": dup_fraud,
        "dedup_rows": dedup_rows,
        "dedup_fraud": dedup_fraud,
        "splits": splits_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
