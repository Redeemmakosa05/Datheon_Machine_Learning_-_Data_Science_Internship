# Datheon Machine Learning & Data Science Internship

Project work by **Redemption (Redeem) Makosa**: four end-to-end machine learning projects covering classification, regression, imbalanced learning and NLP.

| # | Project | Task | Models | Headline result |
|---|---|---|---|---|
| 01 | [Iris Classification](01_iris_classification/) | Multi-class classification | Logistic Regression, Decision Tree | 93.3% test accuracy, 95.3% 5-fold CV |
| 02 | [California Housing Regression](02_housing_regression/) | Regression with regularisation | OLS, Ridge (L2), Lasso (L1) + GridSearchCV | Lasso: RMSE $59.7k, R² 0.727 (63 of 109 features kept) |
| 03 | [Customer Churn Classifier](03_churn_classifier/) | Imbalanced binary classification | Random Forest, XGBoost (SMOTE vs class weighting) | XGBoost: ROC-AUC 0.847 (target > 0.80) |
| 04 | [Sentiment Analysis (NLP)](04_sentiment_nlp/) | Text classification with TF-IDF | Multinomial Naive Bayes, Logistic Regression | Logistic Regression: 85.8% accuracy, ROC-AUC 0.939 |

## Repository layout
```
01_iris_classification/   script + plots (outputs/)
02_housing_regression/    notebook, build script, dataset
03_churn_classifier/      notebook, build script, dataset
04_sentiment_nlp/         notebook, build script, sample dataset
```
Each project folder has its own `README.md` (method and results) and `requirements.txt`.

## Running a project
```bash
cd 02_housing_regression          # or any project folder
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook                  # open the .ipynb → Kernel → Restart & Run All
```
Project 01 is a plain script: `python iris_classifier.py`.

## Practices applied throughout
- **No data leakage:** scaling, imputation, SMOTE and TF-IDF are fitted inside scikit-learn / imbalanced-learn `Pipeline`s, so they only ever see training folds.
- **Stratified splits** and k-fold cross-validation alongside held-out test sets.
- **Honest baselines:** every advanced model is compared against a simpler one, and the notebooks report where the gains are small.
- **Documented limitations:** censored targets (housing), moderate rather than severe imbalance (churn), domain shift and negation handling (NLP).

> The notebooks are generated from each folder's `build_notebook.py`. Edit the script and re-run it, or edit the notebook directly, but not both.
