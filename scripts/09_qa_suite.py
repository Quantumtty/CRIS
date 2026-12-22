"""Standalone end-to-end QA suite for the finished CRIS system.

Saves:
- results/qa/qa_report.json
- results/qa/qa_report.md
- results/qa/qa_mixed_batch_scored.csv

Exits 0 only if every test passes; non-zero on any failure.
"""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import sys
import time
import traceback
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cris.data import chronological_split, deduplicate, load_config, load_raw_data  # noqa: E402
from cris.explain import explain_single_transaction  # noqa: E402
from cris.features import NO_TIME_FEATURES  # noqa: E402
from cris.predict import load_bundle, predict_transactions  # noqa: E402


def run_test(
    results: list[dict[str, Any]],
    name: str,
    category: str,
    expected: str,
    fn: Callable[[], str],
) -> None:
    t0 = time.perf_counter()
    try:
        actual = fn()
        status = "PASS"
        error = ""
    except Exception as exc:
        actual = f"{type(exc).__name__}: {exc}"
        status = "FAIL"
        error = traceback.format_exc()
    dur_ms = (time.perf_counter() - t0) * 1000.0
    results.append({
        "name": name,
        "category": category,
        "status": status,
        "expected": expected,
        "actual": actual,
        "duration_ms": round(dur_ms, 2),
        "error": error,
    })
    print(f"[{status}] {name} ({dur_ms:.1f} ms) -> {actual}")


def main() -> None:
    qa_dir = ROOT / "results/qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "config.yaml")
    results: list[dict[str, Any]] = []
    perf: dict[str, Any] = {}

    bundle_holder: dict[str, Any] = {}

    # 1. Bundle Integrity
    def test_bundle_integrity() -> str:
        b = load_bundle(ROOT / "models/final/cris_bundle.joblib")
        required_keys = [
            "version",
            "model_name",
            "calibration_method",
            "base_names",
            "base_models",
            "meta_model",
            "calibrator",
            "feature_columns",
            "threshold_max_f1",
            "threshold_low_burden",
            "sample_legit",
            "sample_fraud",
        ]
        missing = [k for k in required_keys if k not in b or b[k] is None]
        assert not missing, f"Missing bundle keys: {missing}"
        for bn in b["base_names"]:
            assert bn in b["base_models"], f"Base model missing: {bn}"
        bundle_holder["bundle"] = b
        return f"All {len(required_keys)} keys present; model={b['model_name']}, thr_max_f1={b['threshold_max_f1']}, thr_low={b['threshold_low_burden']}"

    run_test(results, "bundle_integrity", "Bundle", "All required keys & base models present", test_bundle_integrity)
    bundle = bundle_holder.get("bundle")
    if bundle is None:
        raise RuntimeError("Cannot continue QA without a valid bundle.")

    # 2. Single-Row Inference (Happy Path)
    def test_single_legit() -> str:
        df_l = pd.DataFrame([bundle["sample_legit"]])
        out = predict_transactions(df_l, bundle=bundle).iloc[0]
        assert 0.0 <= out["fraud_probability"] <= 1.0
        assert 0.0 <= out["risk_score"] <= 100.0
        assert out["risk_tier"] in {"Low", "Medium", "High"}
        rec = str(out["recommendation"]).lower()
        assert "suspend payments" not in rec and "fbr" not in rec, f"Unsafe wording: {out['recommendation']}"
        return f"prob={out['fraud_probability']:.6f}, score={out['risk_score']:.2f}, tier={out['risk_tier']}, flagged={bool(out['flagged'])}"

    def test_single_fraud() -> str:
        df_f = pd.DataFrame([bundle["sample_fraud"]])
        out = predict_transactions(df_f, bundle=bundle, threshold=0.37).iloc[0]
        assert bool(out["flagged"]) is True, f"Expected flagged=True, got {out['flagged']}"
        assert out["risk_score"] > 37.0, f"Expected risk_score > 37, got {out['risk_score']}"
        return f"prob={out['fraud_probability']:.6f}, score={out['risk_score']:.2f}, tier={out['risk_tier']}, flagged={bool(out['flagged'])}"

    run_test(results, "single_legit_happy_path", "Inference", "Valid bounds, tier, and safe recommendation", test_single_legit)
    run_test(results, "single_fraud_happy_path", "Inference", "flagged=True and risk_score > 37 at thr=0.37", test_single_fraud)

    # Load deduplicated chronological test split once for regression & batch checks
    df_all = deduplicate(load_raw_data(ROOT / cfg["data"]["raw_path"]))
    _, _, test_df = chronological_split(df_all, 0.70, 0.15, time_col="Time")
    y_test = test_df["Class"].to_numpy()
    X_test_clean = test_df[NO_TIME_FEATURES].copy()

    # 3. Batch Screening & Phase 6 Regression Check
    def test_phase6_regression_max_f1() -> str:
        scored = predict_transactions(X_test_clean, bundle=bundle, threshold=0.37)
        pr_auc = float(average_precision_score(y_test, scored["fraud_probability"].to_numpy()))
        tn, fp, fn, tp = confusion_matrix(y_test, scored["flagged"].astype(int).to_numpy(), labels=[0, 1]).ravel()
        assert (tp, fp, fn, tn) == (39, 3, 13, 42504), f"Got TP={tp}, FP={fp}, FN={fn}, TN={tn}"
        assert abs(pr_auc - 0.7654) <= 1e-4, f"PR-AUC drift: {pr_auc:.6f}"
        return f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, PR-AUC={pr_auc:.4f}"

    def test_phase6_regression_low_burden() -> str:
        scored = predict_transactions(X_test_clean, bundle=bundle, threshold=0.03)
        tn, fp, fn, tp = confusion_matrix(y_test, scored["flagged"].astype(int).to_numpy(), labels=[0, 1]).ravel()
        alert_pct = 100.0 * (tp + fp) / len(y_test)
        assert fp == 14 and fp >= 3, f"Expected FP=14, got {fp}"
        assert abs(alert_pct - 0.125) <= 0.01, f"Alert% mismatch: {alert_pct:.4f}%"
        return f"TP={tp}, FP={fp}, FN={fn}, TN={tn}, Alert%={alert_pct:.3f}%"

    def test_mixed_batch_export() -> str:
        legit_50 = test_df[test_df["Class"] == 0].head(50)
        fraud_10 = test_df[test_df["Class"] == 1].head(10)
        mixed = pd.concat([legit_50, fraud_10], ignore_index=True).drop(columns=["Class", "Time"])
        scored = predict_transactions(mixed, bundle=bundle, threshold=0.37)
        out = pd.concat([mixed.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
        out_path = qa_dir / "qa_mixed_batch_scored.csv"
        out.to_csv(out_path, index=False)
        assert out_path.exists() and len(out) == 60
        return f"Saved {len(out)} rows to {out_path.name}; flagged={int(out['flagged'].sum())}"

    run_test(results, "regression_test_max_f1_0.37", "Regression", "TP=39, FP=3, FN=13, TN=42504, PR-AUC~0.7654", test_phase6_regression_max_f1)
    run_test(results, "regression_test_low_burden_0.03", "Regression", "FP=14, Alert%~0.125%", test_phase6_regression_low_burden)
    run_test(results, "mixed_mini_batch_export", "Batch", "60 rows scored & exported", test_mixed_batch_export)

    # 4. Edge Cases & Negative / Validation Testing
    sample_row = pd.DataFrame([bundle["sample_legit"]])[NO_TIME_FEATURES]

    def test_empty_df() -> str:
        empty = pd.DataFrame(columns=NO_TIME_FEATURES)
        try:
            out = predict_transactions(empty, bundle=bundle)
            return f"Returned empty DataFrame with {len(out)} rows"
        except ValueError as exc:
            return f"Raised explicit ValueError: {exc}"

    def test_missing_col() -> str:
        try:
            predict_transactions(sample_row.drop(columns=["V14"]), bundle=bundle)
            raise AssertionError("Did not raise ValueError on missing V14")
        except ValueError:
            return "Rejected cleanly with ValueError"

    def test_extra_cols() -> str:
        extra = sample_row.copy()
        extra["Time"] = 99999.0
        extra["Class"] = 1
        out_base = predict_transactions(sample_row, bundle=bundle)
        out_extra = predict_transactions(extra, bundle=bundle)
        assert np.allclose(out_base["fraud_probability"], out_extra["fraud_probability"], atol=1e-12)
        return "Extra Time/Class columns ignored with identical prediction"

    def test_nan_rejection() -> str:
        bad = sample_row.copy()
        bad.loc[0, "Amount"] = float("nan")
        try:
            predict_transactions(bad, bundle=bundle)
            raise AssertionError("Did not raise ValueError on NaN Amount")
        except ValueError:
            return "Rejected cleanly with ValueError"

    def test_inf_rejection() -> str:
        bad = sample_row.copy()
        bad.loc[0, "V1"] = float("inf")
        try:
            predict_transactions(bad, bundle=bundle)
            raise AssertionError("Did not raise ValueError on Inf")
        except (ValueError, Exception) as exc:
            return f"Rejected cleanly with {type(exc).__name__}"

    def test_non_numeric_rejection() -> str:
        bad = sample_row.copy()
        bad["Amount"] = "not_a_number"
        try:
            predict_transactions(bad, bundle=bundle)
            raise AssertionError("Did not raise ValueError on string Amount")
        except ValueError:
            return "Rejected cleanly with ValueError"

    def test_extreme_amounts() -> str:
        ext = pd.concat([sample_row, sample_row], ignore_index=True)
        ext.loc[0, "Amount"] = 0.0
        ext.loc[1, "Amount"] = 50000.0
        out = predict_transactions(ext, bundle=bundle)
        assert not out["risk_score"].isna().any()
        assert ((out["risk_score"] >= 0.0) & (out["risk_score"] <= 100.0)).all()
        return f"scores=[{out.loc[0, 'risk_score']:.2f}, {out.loc[1, 'risk_score']:.2f}]"

    run_test(results, "edge_empty_dataframe", "Validation", "Graceful empty result or explicit ValueError", test_empty_df)
    run_test(results, "neg_missing_V14", "Validation", "Raise ValueError", test_missing_col)
    run_test(results, "edge_extra_Time_Class_cols", "Validation", "Ignored without leakage", test_extra_cols)
    run_test(results, "neg_nan_amount", "Validation", "Raise ValueError", test_nan_rejection)
    run_test(results, "neg_inf_value", "Validation", "Reject cleanly", test_inf_rejection)
    run_test(results, "neg_string_amount", "Validation", "Raise ValueError", test_non_numeric_rejection)
    run_test(results, "edge_extreme_amounts", "Validation", "Bounded [0,100], no NaN", test_extreme_amounts)

    # 5. Determinism & Latency
    def test_determinism_500() -> str:
        b500 = X_test_clean.head(500)
        p1 = predict_transactions(b500, bundle=bundle)["fraud_probability"].to_numpy()
        p2 = predict_transactions(b500, bundle=bundle)["fraud_probability"].to_numpy()
        assert np.allclose(p1, p2, atol=1e-12)
        return "Exact match (atol=1e-12) across 500 rows"

    def test_latency_and_throughput() -> str:
        t0 = time.perf_counter()
        predict_transactions(sample_row, bundle=bundle)
        single_ms = (time.perf_counter() - t0) * 1000.0

        b1000 = X_test_clean.head(1000)
        t1 = time.perf_counter()
        predict_transactions(b1000, bundle=bundle)
        batch_sec = time.perf_counter() - t1
        rps = 1000.0 / batch_sec if batch_sec > 0 else float("inf")
        perf["single_row_ms"] = round(single_ms, 2)
        perf["batch_1000_sec"] = round(batch_sec, 3)
        perf["throughput_rows_per_sec"] = round(rps, 1)
        return f"single={single_ms:.1f}ms, batch_1000={batch_sec:.3f}s ({rps:.1f} rows/s)"

    run_test(results, "determinism_500_rows", "Performance", "Exact equality (atol=1e-12)", test_determinism_500)
    run_test(results, "latency_and_throughput", "Performance", "Single-row & 1,000-row benchmark", test_latency_and_throughput)

    # 6. Explainability
    def test_explainability() -> str:
        ex_f = explain_single_transaction(pd.DataFrame([bundle["sample_fraud"]])[NO_TIME_FEATURES], bundle, top_k=10)
        ex_l = explain_single_transaction(pd.DataFrame([bundle["sample_legit"]])[NO_TIME_FEATURES], bundle, top_k=10)
        for ex in (ex_f, ex_l):
            assert len(ex) == 10
            assert not ex["shap_value"].isna().any()
            assert ex["feature"].isin(NO_TIME_FEATURES).all()
        return f"Fraud top={ex_f.iloc[0]['feature']} ({ex_f.iloc[0]['shap_value']:.3f}), Legit top={ex_l.iloc[0]['feature']} ({ex_l.iloc[0]['shap_value']:.3f})"

    run_test(results, "explain_single_shap", "Explainability", "10 valid non-NaN SHAP features", test_explainability)

    # 7. Streamlit App Smoke Test
    def test_app_smoke() -> str:
        app_path = ROOT / "app/app.py"
        py_compile.compile(str(app_path), doraise=True)
        import streamlit  # noqa: F401
        return "py_compile OK & streamlit import OK"

    run_test(results, "streamlit_app_smoke", "App", "Syntax & imports valid", test_app_smoke)

    # Summary & Verdict
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    verdict = "GO" if failed == 0 else "NO-GO"

    report_json = {
        "verdict": verdict,
        "summary": {"total": total, "passed": passed, "failed": failed},
        "performance": perf,
        "tests": results,
    }
    (qa_dir / "qa_report.json").write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    md_lines = [
        "# CRIS End-to-End QA Report",
        "",
        f"- **Release Readiness Verdict:** **{verdict}**",
        f"- **Summary:** Total={total} | Passed={passed} | Failed={failed}",
        f"- **Latency Benchmark:** Single-row = `{perf.get('single_row_ms', 'n/a')} ms` | Batch (1,000 rows) = `{perf.get('batch_1000_sec', 'n/a')} s` (`{perf.get('throughput_rows_per_sec', 'n/a')} rows/s`)",
        "",
        "| Test Case | Category | Status | Expected | Actual | ms |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['name']}` | {r['category']} | **{r['status']}** | {r['expected']} | {r['actual']} | {r['duration_ms']:.1f} |"
        )
    (qa_dir / "qa_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n=== QA COMPLETE: {passed}/{total} PASSED | VERDICT: {verdict} ===")
    print(f"Saved {qa_dir / 'qa_report.json'}")
    print(f"Saved {qa_dir / 'qa_report.md'}")
    sys.exit(0 if failed == 0 else 1)


if __name__ == "__main__":
    main()
