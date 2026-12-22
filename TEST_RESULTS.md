# CRIS Test Results

## 1. Project Summary and Final Model

This document consolidates the verified evaluation, unit test, QA, and explainability results for the CRIS credit card fraud screening system.

1. Dataset: Kaggle MLG ULB Credit Card Fraud dataset (`284,807` raw rows, `283,726` deduplicated rows, `473` fraud cases).
2. Split strategy: Chronological 70 / 15 / 15 split sorted by `Time` with zero duplicate feature rows crossing split boundaries.
3. Feature set: `Amount` (scaled inside the pipeline with `RobustScaler`) and anonymous PCA components `V1` through `V28`. Raw `Time` is excluded.
4. Final model: `stack_rf_xgb_svm_to_lr` combining tuned XGBoost, SMOTE Random Forest, and calibrated RBF SVM (`CalibratedClassifierCV` inside a `RandomUnderSampler` pipeline) with a Logistic Regression meta learner trained on 5 fold out of fold probabilities.
5. Calibration: Platt sigmoid scaling fitted strictly on training out of fold predictions. Risk score is defined as `100 * calibrated P(fraud)`.
6. Frozen operating thresholds from validation: `0.37` (high precision / max F1) and `0.03` (low burden review).

## 2. Sealed Chronological Test Set Results

Evaluated once on the sealed chronological test split (`42,559` rows, `52` fraud, `0.1222%` fraud rate). Confidence intervals use 2,000 stratified bootstrap resamples (`seed=42`). Expected cost assumes `FN = 100` and `FP = 1`.

| Model | Calibration | Operating Point | Thr | PR AUC [95% CI] | ROC AUC | Brier | ECE | Precision | Recall | F1 [95% CI] | TP | FP | FN | TN | Alert % | Expected Cost |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | max_f1 | 0.37 | 0.7654 [0.6529, 0.8686] | 0.9789 | 0.000364 | 0.000138 | 0.9286 | 0.7500 | 0.8298 [0.7416, 0.9000] | 39 | 3 | 13 | 42504 | 0.099% | 1303 |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | low_burden_fp_le_10 | 0.03 | 0.7654 [0.6529, 0.8686] | 0.9789 | 0.000364 | 0.000138 | 0.7358 | 0.7500 | 0.7429 [0.6531, 0.8302] | 39 | 14 | 13 | 42493 | 0.125% | 1314 |
| random_forest_balanced | isotonic | max_f1 | 0.28 | 0.7648 [0.6530, 0.8680] | 0.9484 | 0.000380 | 0.000175 | 0.8298 | 0.7500 | 0.7879 [0.6990, 0.8654] | 39 | 8 | 13 | 42499 | 0.110% | 1308 |
| xgboost_tuned | uncalibrated | max_f1 | 0.55 | 0.7655 [0.6534, 0.8678] | 0.9842 | 0.000413 | 0.000276 | 0.8810 | 0.7115 | 0.7872 [0.6946, 0.8713] | 37 | 5 | 15 | 42502 | 0.099% | 1505 |
| rf_smote_0.1 | isotonic | max_f1 | 0.41 | 0.7724 [0.6608, 0.8738] | 0.9776 | 0.000370 | 0.000232 | 0.9286 | 0.7500 | 0.8298 [0.7447, 0.9000] | 39 | 3 | 13 | 42504 | 0.099% | 1303 |
| dummy_most_frequent | none | default_0.50 | 0.50 | 0.0012 [0.0012, 0.0012] | 0.5000 | 0.001222 | 0.001222 | 0.0000 | 0.0000 | 0.0000 [0.0000, 0.0000] | 0 | 0 | 52 | 42507 | 0.000% | 5200 |

Source file: `results/tables/phase6_final_test.md` and `results/tables/phase6_final_test.csv`.

## 3. Automated Unit Test Summary

Executed with `pytest` on `tests/test_pipeline.py`:

| Test Function | Status |
| --- | --- |
| test_data_dedup_and_chronological_splits | PASSED |
| test_predict_validation_bounds_and_determinism | PASSED |
| test_local_shap_explanation | PASSED |

Result: `3 passed, 3 warnings` (upstream SHAP matplotlib deprecation notices).

## 4. End to End QA Suite Summary

Executed with `scripts/09_qa_suite.py`:

1. Release readiness verdict: **GO**
2. Checks passed: `17 / 17` (`0` failed)
3. Single row inference latency: `66.75 ms`
4. Batch throughput (`1,000` rows): `0.141 s` (`7075.7 rows/s`)
5. Regression match at `0.37`: `TP=39, FP=3, FN=13, TN=42504, PR-AUC=0.7654`
6. Regression match at `0.03`: `TP=39, FP=14, FN=13, TN=42493, Alert%=0.125%`

Source file: `results/qa/qa_report.md` and `results/qa/qa_report.json`.

## 5. Key Explainability Finding

Global SHAP importance computed with `TreeExplainer` on the XGBoost base learner across a `2,000` row validation sample (`results/tables/shap_global_importance.csv`):

| Rank | Feature | Mean Absolute SHAP |
| ---: | --- | ---: |
| 1 | V4 | 1.2288516 |
| 2 | V14 | 0.88206744 |
| 3 | V12 | 0.44460696 |
| 4 | V10 | 0.33349308 |
| 5 | V8 | 0.29046828 |

Columns `V1` through `V28` are anonymized PCA components produced by the dataset providers and must not be assigned business meanings.
