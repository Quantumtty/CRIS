# Data Audit Report

- **Raw file:** `data/raw/creditcard.csv`
- **SHA-256:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
- **Raw rows / cols:** 284,807 rows, 31 columns
- **Missing values:** 0
- **Raw class counts:** legitimate=284,315, fraud=492 (0.1727%)
- **Exact duplicate rows:** 1,081 total (19 fraud, 1,062 legitimate)
- **Deduplicated rows:** 283,726 (legitimate=283,253, fraud=473, 0.1667%)

## Decision on Deduplication

Exact duplicates are removed **before splitting** so that identical transactions cannot appear across train, validation, and test sets. Note that 20% of 283,726 (deduplicated) is 56,745.2 (~56,746), which matches the old paper's test set size of 56,746 (TN+FP+FN+TP = 55132+1519+12+83 = 56,746).

## Chronological Split (70 / 15 / 15 by Time, deduplicated)

| Split | Rows | Fraud | Fraud Rate (%) | Time Min | Time Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 198,608 | 366 | 0.1843 | 0 | 132906 |
| val | 42,559 | 55 | 0.1292 | 132906 | 151320 |
| test | 42,559 | 52 | 0.1222 | 151320 | 172792 |

## Fraud Rate Over Time (4 equal Time bins, deduplicated)

| Time Bin | Rows | Fraud | Fraud Rate (%) |
| --- | ---: | ---: | ---: |
| (-172.792, 43198.0] | 47,189 | 146 | 0.3094 |
| (43198.0, 86396.0] | 97,045 | 126 | 0.1298 |
| (86396.0, 129594.0] | 47,285 | 87 | 0.1840 |
| (129594.0, 172792.0] | 92,207 | 114 | 0.1236 |

## Summary Statistics (deduplicated)

- `Time`: min=0.00, max=172792.00, mean=94811.08, std=47481.05
- `Amount` (all): min=0.00, median=22.00, mean=88.47, max=25691.16
- `Amount` (fraud): median=9.82, mean=123.87
- `Amount` (legitimate): median=22.00, mean=88.41

## Important Feature Note

`V1`–`V28` are anonymous PCA components produced by the dataset providers for confidentiality. They **must not** be given domain or business meanings.
