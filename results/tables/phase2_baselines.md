# Phase 2: Validation Baselines (Chronological `train -> val`, Test Sealed)

- Boundary duplicate feature rows: `train/val=0`, `val/test=0`
- Train: 198,608 rows (366 fraud); `scale_pos_weight=541.64`
- Validation: 42,559 rows (55 fraud, 0.1292%)
- Threshold: `0.50` (default, untuned)

| Model | Features | PR-AUC | ROC-AUC | Bal. Acc | Acc (ref only) | Prec | Rec | F1 | TP | FP | FN | TN | Alert % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dummy_most_frequent | with_time | 0.0013 | 0.5000 | 0.5000 | 0.9987 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 55 | 42504 | 0.000% |
| logreg_balanced | with_time | 0.8365 | 0.9825 | 0.9523 | 0.9773 | 0.0503 | 0.9273 | 0.0954 | 51 | 963 | 4 | 41541 | 2.383% |
| decision_tree_balanced | with_time | 0.3056 | 0.8177 | 0.8177 | 0.9986 | 0.4795 | 0.6364 | 0.5469 | 35 | 38 | 20 | 42466 | 0.172% |
| random_forest_balanced | with_time | 0.8637 | 0.9698 | 0.8818 | 0.9997 | 1.0000 | 0.7636 | 0.8660 | 42 | 0 | 13 | 42504 | 0.099% |
| xgboost_weighted | with_time | 0.8312 | 0.9843 | 0.8909 | 0.9996 | 0.9149 | 0.7818 | 0.8431 | 43 | 4 | 12 | 42500 | 0.110% |
| logreg_balanced | drop_time | 0.8371 | 0.9812 | 0.9484 | 0.9694 | 0.0378 | 0.9273 | 0.0727 | 51 | 1297 | 4 | 41207 | 3.167% |
| decision_tree_balanced | drop_time | 0.3932 | 0.8270 | 0.8270 | 0.9990 | 0.6000 | 0.6545 | 0.6261 | 36 | 24 | 19 | 42480 | 0.141% |
| random_forest_balanced | drop_time | 0.8702 | 0.9710 | 0.8727 | 0.9997 | 1.0000 | 0.7455 | 0.8542 | 41 | 0 | 14 | 42504 | 0.096% |
| xgboost_weighted | drop_time | 0.8365 | 0.9922 | 0.9000 | 0.9997 | 0.9362 | 0.8000 | 0.8627 | 44 | 3 | 11 | 42501 | 0.110% |
