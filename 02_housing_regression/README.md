# California Housing Price Prediction — OLS vs Ridge vs Lasso
Datheon Internship — Project 2

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook housing_regression.ipynb   # then Kernel → Restart & Run All
```
Full run takes a few minutes; most of it is the Lasso GridSearchCV.
`build_notebook.py` regenerates the notebook from source if you edit it.

## Results (held-out 20% test set, 4,128 rows)
| Model | Test RMSE | Test MAE | Test R² | Non-zero coefs |
|---|---|---|---|---|
| OLS (degree 1) | $65,274 | $47,350 | 0.673 | 18 / 18 |
| OLS (degree 2) | $67,741 | $41,910 | 0.648 | 109 / 109 |
| Ridge (degree 2, α=100) | $59,760 | $42,400 | 0.726 | 109 / 109 |
| **Lasso (degree 2, α=100)** | **$59,680** | **$42,311** | **0.727** | **63 / 109** |
