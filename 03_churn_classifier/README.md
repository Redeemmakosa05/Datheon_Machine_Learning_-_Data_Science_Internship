# Customer Churn Classifier — Random Forest & XGBoost
Datheon Internship — Project 3

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook churn_classifier.ipynb   # Kernel → Restart & Run All (~4–5 min)
```
Mac note: if XGBoost fails with a `libomp` error, run `brew install libomp`.

## Results (held-out 20% test set, 1,409 customers)
| Model | Test ROC-AUC | CV ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| **XGB + scale_pos_weight** | **0.847** | 0.850 | 0.661 | 0.783 | 0.542 | 0.640 |
| RF + class_weight | 0.844 | 0.848 | 0.656 | 0.706 | 0.568 | 0.629 |
| XGB + SMOTE | 0.842 | 0.847 | 0.651 | 0.762 | 0.526 | 0.622 |
| LogReg baseline | 0.841 | 0.846 | 0.633 | 0.725 | 0.539 | 0.618 |
| RF + SMOTE | 0.840 | 0.846 | 0.637 | 0.743 | 0.539 | 0.625 |

All models clear the 0.80 ROC-AUC target. Thresholds chosen from out-of-fold CV predictions, not the test set.
Top drivers: month-to-month contract, short tenure, fibre-optic internet, no online security / tech support, electronic-cheque payment.
