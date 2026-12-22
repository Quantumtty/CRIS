# Phase 5: Alert-Threshold Operating Points (`val`, Test Sealed)

- Cost assumption: `FN = 100`, `FP = 1` (100:1 ratio)
- Risk score replacement: `risk_score = 100 * calibrated_P(fraud)` (0–100)

| Model | Calibration | Operating Point | Thr | Prec | Rec | F1 | TP | FP | FN | TN | Alert % | Exp. Cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_forest_balanced | isotonic | default_0.50 | 0.50 | 1.0000 | 0.7455 | 0.8542 | 41 | 0 | 14 | 42504 | 0.096% | 1400 |
| random_forest_balanced | isotonic | max_f1 | 0.28 | 0.9773 | 0.7818 | 0.8687 | 43 | 1 | 12 | 42503 | 0.103% | 1201 |
| random_forest_balanced | isotonic | cost_100to1 | 0.01 | 0.7121 | 0.8545 | 0.7769 | 47 | 19 | 8 | 42485 | 0.155% | 819 |
| random_forest_balanced | isotonic | low_burden_fp_le_10 | 0.07 | 0.8824 | 0.8182 | 0.8491 | 45 | 6 | 10 | 42498 | 0.120% | 1006 |
| rf_smote_0.1 | isotonic | default_0.50 | 0.50 | 0.9773 | 0.7818 | 0.8687 | 43 | 1 | 12 | 42503 | 0.103% | 1201 |
| rf_smote_0.1 | isotonic | max_f1 | 0.41 | 0.9565 | 0.8000 | 0.8713 | 44 | 2 | 11 | 42502 | 0.108% | 1102 |
| rf_smote_0.1 | isotonic | cost_100to1 | 0.02 | 0.3267 | 0.8909 | 0.4780 | 49 | 101 | 6 | 42403 | 0.352% | 701 |
| rf_smote_0.1 | isotonic | low_burden_fp_le_10 | 0.41 | 0.9565 | 0.8000 | 0.8713 | 44 | 2 | 11 | 42502 | 0.108% | 1102 |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | default_0.50 | 0.50 | 1.0000 | 0.7636 | 0.8660 | 42 | 0 | 13 | 42504 | 0.099% | 1300 |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | max_f1 | 0.37 | 1.0000 | 0.7818 | 0.8776 | 43 | 0 | 12 | 42504 | 0.101% | 1200 |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | cost_100to1 | 0.01 | 0.6316 | 0.8727 | 0.7328 | 48 | 28 | 7 | 42476 | 0.179% | 728 |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | low_burden_fp_le_10 | 0.03 | 0.8214 | 0.8364 | 0.8288 | 46 | 10 | 9 | 42494 | 0.132% | 910 |
| xgboost_tuned | uncalibrated | default_0.50 | 0.50 | 0.9556 | 0.7818 | 0.8600 | 43 | 2 | 12 | 42502 | 0.106% | 1202 |
| xgboost_tuned | uncalibrated | max_f1 | 0.55 | 1.0000 | 0.7818 | 0.8776 | 43 | 0 | 12 | 42504 | 0.101% | 1200 |
| xgboost_tuned | uncalibrated | cost_100to1 | 0.01 | 0.3025 | 0.8909 | 0.4516 | 49 | 113 | 6 | 42391 | 0.381% | 713 |
| xgboost_tuned | uncalibrated | low_burden_fp_le_10 | 0.55 | 1.0000 | 0.7818 | 0.8776 | 43 | 0 | 12 | 42504 | 0.101% | 1200 |
