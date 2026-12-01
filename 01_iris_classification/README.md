# Iris Supervised Classification — Datheon Internship

Logistic Regression vs Decision Tree on the Iris dataset (150 rows, 3 classes).

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python iris_classifier.py
```
Plots and `benchmark_results.csv` are written to `outputs/`.

## Method
- 80/20 **stratified** split (`random_state=42`) — 120 train / 30 test, 10 per class in test
- `StandardScaler` inside a `Pipeline`, so it is fit on training data only (no test-set leakage)
- Metrics: accuracy, macro precision / recall / F1 on the test set, plus 5-fold stratified CV
- Decision boundaries use petal length + width only (a 4-D model can't be drawn in 2-D)

## Results (test set, 30 samples)
| Model | Accuracy | Precision | Recall | F1 | 5-fold CV |
|---|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 | 0.953 ± 0.045 |
| Decision Tree (max_depth=4) | 0.933 | 0.933 | 0.933 | 0.933 | 0.953 ± 0.034 |

Both models confuse exactly one versicolor ↔ virginica pair; setosa is perfectly separable.
With only 30 test samples, one error = 3.3 percentage points, so the models are statistically tied.
