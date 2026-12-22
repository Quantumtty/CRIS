# Phase 4: Stacking & Ensemble Comparison (`train` 5-fold OOF -> `val`, Test Sealed)

- Features: `drop_time` (`V1`–`V28` passthrough, `Amount` scaled with `RobustScaler`)
- OOF scheme: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train` only
- SVM calibration: `CalibratedClassifierCV(SVC(kernel='rbf', C=1.0, gamma=0.01), ensemble=False)` inside `RandomUnderSampler(0.1)` Pipeline
- Threshold: `0.50` (default; calibrated and tuned in Phase 5)

| Model | Type | PR-AUC | ROC-AUC | Bal. Acc | Acc (ref) | Prec | Rec | F1 | TP | FP | FN | TN | Alert % | Sec |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_forest_balanced | standalone_ref | 0.8702 | 0.9710 | 0.8727 | 0.9997 | 1.0000 | 0.7455 | 0.8542 | 41 | 0 | 14 | 42504 | 0.096% | 17.1 |
| rf_smote_0.1 | standalone_ref | 0.8656 | 0.9892 | 0.8999 | 0.9996 | 0.8980 | 0.8000 | 0.8462 | 44 | 5 | 11 | 42499 | 0.115% | 166.0 |
| stack_rf_xgb_svm_to_lr | ensemble | 0.8633 | 0.9786 | 0.8818 | 0.9997 | 1.0000 | 0.7636 | 0.8660 | 42 | 0 | 13 | 42504 | 0.099% | 205.5 |
| soft_vote_rf_xgb_svm | ensemble | 0.8633 | 0.9785 | 0.8999 | 0.9996 | 0.8800 | 0.8000 | 0.8381 | 44 | 6 | 11 | 42498 | 0.117% | 205.3 |
| stack_rf_xgb_dt_svm_to_lr | ensemble | 0.8612 | 0.9793 | 0.8818 | 0.9997 | 0.9767 | 0.7636 | 0.8571 | 42 | 1 | 13 | 42503 | 0.101% | 234.4 |
| xgboost_tuned | standalone_ref | 0.8572 | 0.9875 | 0.8909 | 0.9997 | 0.9556 | 0.7818 | 0.8600 | 43 | 2 | 12 | 42502 | 0.106% | 28.8 |
| stack_paper_dt_xgb_svm_to_lr | ensemble | 0.8543 | 0.9570 | 0.8636 | 0.9996 | 0.9524 | 0.7273 | 0.8247 | 40 | 2 | 15 | 42502 | 0.099% | 68.4 |
| stack_paper_dt_xgb_svm_to_rf | ensemble | 0.8467 | 0.9508 | 0.8818 | 0.9996 | 0.9545 | 0.7636 | 0.8485 | 42 | 2 | 13 | 42502 | 0.103% | 72.0 |
