# CRIS End-to-End QA Report

- **Release Readiness Verdict:** **GO**
- **Summary:** Total=17 | Passed=17 | Failed=0
- **Latency Benchmark:** Single-row = `74.95 ms` | Batch (1,000 rows) = `0.181 s` (`5520.6 rows/s`)

| Test Case | Category | Status | Expected | Actual | ms |
| --- | --- | --- | --- | --- | ---: |
| `bundle_integrity` | Bundle | **PASS** | All required keys & base models present | All 12 keys present; model=stack_rf_xgb_svm_to_lr, thr_max_f1=0.37, thr_low=0.03 | 683.7 |
| `single_legit_happy_path` | Inference | **PASS** | Valid bounds, tier, and safe recommendation | prob=0.000284, score=0.03, tier=Low, flagged=False | 173.2 |
| `single_fraud_happy_path` | Inference | **PASS** | flagged=True and risk_score > 37 at thr=0.37 | prob=0.915639, score=91.56, tier=High, flagged=True | 75.8 |
| `regression_test_max_f1_0.37` | Regression | **PASS** | TP=39, FP=3, FN=13, TN=42504, PR-AUC~0.7654 | TP=39, FP=3, FN=13, TN=42504, PR-AUC=0.7654 | 1734.5 |
| `regression_test_low_burden_0.03` | Regression | **PASS** | FP=14, Alert%~0.125% | TP=39, FP=14, FN=13, TN=42493, Alert%=0.125% | 1776.2 |
| `mixed_mini_batch_export` | Batch | **PASS** | 60 rows scored & exported | Saved 60 rows to qa_mixed_batch_scored.csv; flagged=8 | 95.2 |
| `edge_empty_dataframe` | Validation | **PASS** | Graceful empty result or explicit ValueError | Raised explicit ValueError: Feature column 'V1' must be numeric. | 2.6 |
| `neg_missing_V14` | Validation | **PASS** | Raise ValueError | Rejected cleanly with ValueError | 1.2 |
| `edge_extra_Time_Class_cols` | Validation | **PASS** | Ignored without leakage | Extra Time/Class columns ignored with identical prediction | 124.7 |
| `neg_nan_amount` | Validation | **PASS** | Raise ValueError | Rejected cleanly with ValueError | 3.8 |
| `neg_inf_value` | Validation | **PASS** | Reject cleanly | Rejected cleanly with ValueError | 11.0 |
| `neg_string_amount` | Validation | **PASS** | Raise ValueError | Rejected cleanly with ValueError | 3.3 |
| `edge_extreme_amounts` | Validation | **PASS** | Bounded [0,100], no NaN | scores=[0.03, 0.72] | 72.3 |
| `determinism_500_rows` | Performance | **PASS** | Exact equality (atol=1e-12) | Exact match (atol=1e-12) across 500 rows | 235.3 |
| `latency_and_throughput` | Performance | **PASS** | Single-row & 1,000-row benchmark | single=74.9ms, batch_1000=0.181s (5520.6 rows/s) | 256.4 |
| `explain_single_shap` | Explainability | **PASS** | 10 valid non-NaN SHAP features | Fraud top=V14 (4.319), Legit top=V4 (-2.435) | 344.5 |
| `streamlit_app_smoke` | App | **PASS** | Syntax & imports valid | py_compile OK & streamlit import OK | 1056.1 |
