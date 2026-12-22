# Phase 5: Probability Calibration (`train` OOF -> `val`, Test Sealed)

| Model | Calibration | Brier Score | Log Loss | PR-AUC | ROC-AUC | ECE (10-bin) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| random_forest_balanced | uncalibrated | 0.000333 | 0.002604 | 0.8702 | 0.9710 | 0.000765 |
| random_forest_balanced | platt_sigmoid | 0.000429 | 0.002641 | 0.8702 | 0.9710 | 0.000748 |
| random_forest_balanced | isotonic | 0.000317 | 0.001922 | 0.8605 | 0.9711 | 0.000168 |
| rf_smote_0.1 | uncalibrated | 0.000562 | 0.008782 | 0.8656 | 0.9892 | 0.007626 |
| rf_smote_0.1 | platt_sigmoid | 0.000324 | 0.001907 | 0.8656 | 0.9892 | 0.000231 |
| rf_smote_0.1 | isotonic | 0.000317 | 0.001888 | 0.8514 | 0.9883 | 0.000280 |
| stack_rf_xgb_svm_to_lr | uncalibrated | 0.000302 | 0.002199 | 0.8633 | 0.9786 | 0.000332 |
| stack_rf_xgb_svm_to_lr | platt_sigmoid | 0.000291 | 0.002065 | 0.8633 | 0.9786 | 0.000158 |
| stack_rf_xgb_svm_to_lr | isotonic | 0.000294 | 0.001974 | 0.8443 | 0.9764 | 0.000206 |
| xgboost_tuned | uncalibrated | 0.000304 | 0.001865 | 0.8572 | 0.9875 | 0.000164 |
| xgboost_tuned | platt_sigmoid | 0.000304 | 0.001902 | 0.8572 | 0.9875 | 0.000165 |
| xgboost_tuned | isotonic | 0.000340 | 0.002026 | 0.8454 | 0.9866 | 0.000164 |
