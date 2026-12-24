# CRIS Credit Card Fraud Screening

## Overview

CRIS is a credit card fraud screening application built with Python and Streamlit. It uses a frozen stacking ensemble model (`stack_rf_xgb_svm_to_lr`) combining Random Forest, tuned XGBoost, and a calibrated RBF SVM with a Logistic Regression meta learner. Probabilities are calibrated with Platt sigmoid scaling so the risk score (`0 to 100`) reflects a real probability of fraud. Local and global explanations are generated with SHAP using the XGBoost base learner.

All recommendations are strictly human in the loop (`Flag for manual analyst review` or `No action required`). Anonymous PCA columns `V1` through `V28` are never assigned invented business meanings.

## Verified Test Results

Evaluated once on the sealed chronological test split (`42,559` transactions, `52` fraud cases, `0.1222%` fraud rate) at the frozen validation threshold `0.37`:

| Metric | Value |
| --- | --- |
| PR AUC | 0.7654 |
| Precision | 92.9% |
| Recall | 75.0% |
| False Alarms | 3 out of 42,559 transactions |

## Final Project Folder Structure

```
CRIS/
  .streamlit/config.toml
  app/app.py                       (5-tab workbench: Overview, Policy Lab, Single Check, Batch CSV, Diagnostics)
  app/reports.py                   (self-contained HTML executive summary reports)
  data/raw/creditcard.csv          (ignored by Git)
  models/final/cris_bundle.joblib
  results/figures/
  results/logs/
  results/qa/
  results/tables/
  scripts/
  src/cris/
  tests/test_pipeline.py
  .gitignore
  config.yaml
  pyrefly.toml
  README.md
  requirements.txt
  TEST_RESULTS.md
```

## How to Clone and Run on Windows PowerShell

1. Clone the repository and enter the folder:

```powershell
git clone <your repository url>
cd CRIS
```

2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install pinned dependencies:

```powershell
pip install -r requirements.txt
```

4. Run unit tests:

```powershell
pytest -v
```

5. Run the standalone QA suite:

```powershell
python scripts/09_qa_suite.py
```

6. Launch the Streamlit application:

```powershell
streamlit run app/app.py
```

## Dataset Note

The raw dataset file `data/raw/creditcard.csv` is excluded from Git because it is 143.84 MB, which exceeds the GitHub 100 MB file limit. To retrain from scratch, download the public MLG ULB Credit Card Fraud Detection dataset from Kaggle and place `creditcard.csv` inside `data/raw/`.
