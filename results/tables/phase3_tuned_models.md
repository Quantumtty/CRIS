# Phase 3: Tuned Models & Imbalance Comparison (`train -> val`, Test Sealed)

- Features: `drop_time` (`V1`–`V28` passthrough, `Amount` scaled with `RobustScaler` in Pipeline)
- CV: `StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` on `train` only, optimizing `average_precision` (PR-AUC)
- SVM sampling: `RandomUnderSampler(sampling_strategy=0.1, random_state=42)` inside Pipeline (366 fraud + 3,660 legit = 4,026 rows)
- Threshold: `0.50` (default; tuned in Phase 5)

| Model | CV PR-AUC | Val PR-AUC | ROC-AUC | Bal. Acc | Acc (ref) | Prec | Rec | F1 | TP | FP | FN | TN | Alert % | Sec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rf_smote_0.1 | — | 0.8656 | 0.9892 | 0.8999 | 0.9996 | 0.8980 | 0.8000 | 0.8462 | 44 | 5 | 11 | 42499 | 0.115% | 29.1 |
| xgboost_tuned | 0.8593 | 0.8572 | 0.9875 | 0.8909 | 0.9997 | 0.9556 | 0.7818 | 0.8600 | 43 | 2 | 12 | 42502 | 0.106% | 166.8 |
| random_forest_tuned | 0.8397 | 0.8557 | 0.9796 | 0.8364 | 0.9996 | 1.0000 | 0.6727 | 0.8043 | 37 | 0 | 18 | 42504 | 0.087% | 544.0 |
| xgb_smote_0.1 | — | 0.8446 | 0.9903 | 0.8998 | 0.9994 | 0.7586 | 0.8000 | 0.7788 | 44 | 14 | 11 | 42490 | 0.136% | 5.7 |
| rf_rus_0.1 | — | 0.8440 | 0.9806 | 0.9359 | 0.9989 | 0.5455 | 0.8727 | 0.6713 | 48 | 40 | 7 | 42464 | 0.207% | 0.6 |
| xgb_rus_0.1 | — | 0.8422 | 0.9836 | 0.9351 | 0.9973 | 0.3097 | 0.8727 | 0.4571 | 48 | 107 | 7 | 42397 | 0.364% | 0.6 |
| svm_rbf_rus_tuned | 0.7165 | 0.8174 | 0.9557 | 0.9343 | 0.9958 | 0.2182 | 0.8727 | 0.3491 | 48 | 172 | 7 | 42332 | 0.517% | 70.0 |
| logreg_tuned | 0.7421 | 0.7695 | 0.9818 | 0.7454 | 0.9992 | 0.7941 | 0.4909 | 0.6067 | 27 | 7 | 28 | 42497 | 0.080% | 34.1 |
| decision_tree_tuned | 0.7317 | 0.7475 | 0.8865 | 0.8636 | 0.9996 | 0.9091 | 0.7273 | 0.8081 | 40 | 4 | 15 | 42500 | 0.103% | 152.8 |
