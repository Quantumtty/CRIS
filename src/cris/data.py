"""Data loading, verification, deduplication, and splitting utilities for CRIS."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
EXPECTED_ROWS = 284807
EXPECTED_FRAUDS = 492


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_raw_data(raw_path: str | Path = "data/raw/creditcard.csv") -> pd.DataFrame:
    with open(raw_path, "rb") as f:
        return pd.read_csv(f)


def verify_and_write_manifest(
    raw_path: str | Path = "data/raw/creditcard.csv",
    manifest_path: str | Path = "results/logs/data_manifest.json",
) -> dict[str, Any]:
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {raw_path}")

    df = load_raw_data(raw_path)
    errors: list[str] = []

    if len(df) != EXPECTED_ROWS:
        errors.append(f"Expected {EXPECTED_ROWS} rows, found {len(df)}.")
    if list(df.columns) != EXPECTED_COLUMNS:
        errors.append(f"Column mismatch. Expected {EXPECTED_COLUMNS}, found {list(df.columns)}.")
    if "Class" in df.columns:
        fraud_count = int((df["Class"] == 1).sum())
        if fraud_count != EXPECTED_FRAUDS:
            errors.append(f"Expected {EXPECTED_FRAUDS} fraud rows (Class=1), found {fraud_count}.")
    else:
        fraud_count = -1
    missing_total = int(df.isna().sum().sum())
    if missing_total != 0:
        errors.append(f"Expected 0 missing values, found {missing_total}.")

    if errors:
        raise ValueError("Dataset verification failed:\n- " + "\n- ".join(errors))

    manifest = {
        "file_path": str(raw_path).replace("\\", "/"),
        "file_size_bytes": raw_path.stat().st_size,
        "sha256": sha256_file(raw_path),
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "columns": list(df.columns),
        "fraud_count": fraud_count,
        "missing_values_total": missing_total,
        "note": "source: Kaggle MLG-ULB creditcardfraud, downloaded manually by the user",
    }

    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows, keeping the first occurrence."""
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    time_col: str = "Time",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort by Time (stable sort) and split into chronological train/val/test."""
    df_sorted = df.sort_values(by=time_col, kind="mergesort").reset_index(drop=True)
    n = len(df_sorted)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train = df_sorted.iloc[:train_end].copy()
    val = df_sorted.iloc[train_end:val_end].copy()
    test = df_sorted.iloc[val_end:].copy()
    return train, val, test
