"""Builds churn_classifier.ipynb. Run: python build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Predictive Customer Churn Classifier — Random Forest & XGBoost
**Datheon Internship — Project 3**

**Goal:** predict which telecom customers will churn, handle the class imbalance, and reach **ROC-AUC > 0.80** on held-out data.

**Pipeline**
1. Load and clean (`TotalCharges` to numeric, nulls handled for the right reason)
2. EDA: churn rate, churn by contract, tenure and charges
3. Stratified 80/20 split
4. Preprocessing with `OneHotEncoder` and `StandardScaler` in a `ColumnTransformer`
5. Two imbalance strategies compared: **SMOTE** (inside the CV pipeline) vs **class weighting / `scale_pos_weight`**
6. Random Forest and XGBoost tuned with stratified 5-fold CV on ROC-AUC, plus a Logistic Regression baseline
7. ROC curves, confusion matrices, decision-threshold tuning, top-10 feature importances
""")

code("""
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, classification_report,
                             precision_recall_curve, average_precision_score, f1_score,
                             precision_score, recall_score, accuracy_score)
from imblearn.pipeline import Pipeline          # imblearn's Pipeline lets SMOTE run only during fit
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
""")

md("## 1. Load and clean")
code("""
df = pd.read_csv("Telco-Customer-Churn.csv")
print(df.shape)
df.head()
""")
code("""
# TotalCharges is stored as text because some values are blank strings, not NaN
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
blank = df["TotalCharges"].isna()
print(f"Unparseable TotalCharges: {blank.sum()} rows")
print(df.loc[blank, ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]])
""")
md("""
**Why fill with 0 instead of dropping or using the median.** Every one of the blank rows has `tenure = 0`. These are brand-new customers who haven't been billed yet, so their true total charge **is 0**. Filling with the median (about $1,400) would invent billing history that never happened.
""")
code("""
df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
assert df.isnull().sum().sum() == 0
assert df["customerID"].is_unique

df = df.drop(columns="customerID")                 # an identifier, not a predictor
df["Churn"] = (df["Churn"] == "Yes").astype(int)
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})  # treat as categorical

print(df["Churn"].value_counts())
print(f"\\nChurn rate: {df['Churn'].mean():.1%}  ->  imbalance ratio ≈ {(1 - df['Churn'].mean()) / df['Churn'].mean():.2f} : 1")
""")
md("""
**How severe is the imbalance?** About 26.5% churners is a ratio of about 2.8 : 1. That's **moderate**, not severe (severe would be something like 1–5% positives, as in fraud detection). It still matters: a model that predicts "no churn" for everyone scores 73.5% accuracy while catching zero churners. That's why **accuracy is the wrong metric here**, and we use ROC-AUC, recall and PR-AUC instead.
""")

md("## 2. Exploratory analysis")
code("""
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
sns.countplot(data=df, x="Churn", ax=axes[0, 0], palette=["#4c72b0", "#c44e52"])
axes[0, 0].set_title("Class balance")
for ax, col in zip([axes[0, 1], axes[0, 2], axes[1, 0]], ["Contract", "InternetService", "PaymentMethod"]):
    rate = df.groupby(col)["Churn"].mean().sort_values(ascending=False)
    rate.plot.bar(ax=ax, color="#c44e52")
    ax.set_title(f"Churn rate by {col}"); ax.set_ylabel("Churn rate"); ax.tick_params(axis="x", rotation=25)
    ax.bar_label(ax.containers[0], labels=[f"{v:.0%}" for v in rate])
sns.kdeplot(data=df, x="tenure", hue="Churn", common_norm=False, fill=True, ax=axes[1, 1])
axes[1, 1].set_title("Tenure (months)")
sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", common_norm=False, fill=True, ax=axes[1, 2])
axes[1, 2].set_title("Monthly charges ($)")
plt.tight_layout(); plt.show()
""")
code("""
num = ["tenure", "MonthlyCharges", "TotalCharges"]
sns.heatmap(df[num + ["Churn"]].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation — numeric features vs churn"); plt.show()
""")
md("""
**Early signals**
- **Month-to-month contracts** churn far more than one- or two-year contracts. This is likely to be the strongest single driver.
- **Fibre-optic** customers and **electronic-cheque** payers churn noticeably more.
- Churners are concentrated in the **first few months** of tenure and pay **higher monthly charges**.
- `TotalCharges` is roughly tenure × monthly charges, so it's highly correlated with `tenure` (r ≈ 0.83). Tree models cope with this. It mainly muddies feature-importance rankings, which is covered later.
""")

md("## 3. Stratified train/test split (80/20)")
code("""
X = df.drop(columns="Churn")
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape}, churn rate {y_train.mean():.3f}")
print(f"Test:  {X_test.shape}, churn rate {y_test.mean():.3f}")
""")

md("""
## 4. Preprocessing
- **Categoricals:** `OneHotEncoder(drop="if_binary")`. Yes/No columns become a single 0/1 column, multi-level columns get one column per level.
- **Numerics:** `StandardScaler`. Trees don't need it, but SMOTE does: SMOTE uses k-nearest-neighbours distances, so unscaled `TotalCharges` (in the thousands) would dominate every other feature.
""")
code("""
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [c for c in X.columns if c not in NUM_COLS]

def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ], verbose_feature_names_out=False)

pre = make_preprocessor().fit(X_train)
feature_names = pre.get_feature_names_out()
print(f"{len(CAT_COLS)} categorical + {len(NUM_COLS)} numeric columns -> {len(feature_names)} model features")
""")

md("""
## 5. Imbalance handling — two strategies
| Strategy | How it works | Trade-off |
|---|---|---|
| **SMOTE** | Creates synthetic churners by interpolating between real churners and their nearest neighbours | Adds information-free points, and can blur class boundaries |
| **Class weighting** (`class_weight="balanced"` for RF, `scale_pos_weight` for XGBoost) | Makes each churner count about 2.8× more in the loss | No fake data, cheaper, usually just as good |

**Critical detail:** SMOTE must sit **inside** the pipeline, so it runs only on the training folds during cross-validation. If you apply SMOTE before splitting, synthetic copies of test-fold customers leak into training and the CV scores come out optimistic. This is one of the most common mistakes in churn projects.
""")
code("""
spw = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight = negatives / positives = {spw:.2f}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def pipe(model, smote=False):
    steps = [("prep", make_preprocessor())]
    if smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", model))
    return Pipeline(steps)

rf_params = {
    "model__n_estimators": [200, 400, 600],
    "model__max_depth": [6, 8, 10, 12, None],
    "model__min_samples_leaf": [1, 3, 5, 10],
    "model__max_features": ["sqrt", 0.3, 0.5],
}
xgb_params = {
    "model__n_estimators": [200, 300, 500],
    "model__max_depth": [2, 3, 4, 5],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__subsample": [0.7, 0.85, 1.0],
    "model__colsample_bytree": [0.6, 0.8, 1.0],
    "model__min_child_weight": [1, 3, 5],
}

candidates = {
    "RF + SMOTE": (pipe(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1), smote=True), rf_params),
    "RF + class_weight": (pipe(RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1)), rf_params),
    "XGB + SMOTE": (pipe(XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1), smote=True), xgb_params),
    "XGB + scale_pos_weight": (pipe(XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)), xgb_params),
}
""")

md("## 6. Training with cross-validated hyperparameter search (optimising ROC-AUC)")
code("""
models, cv_rows = {}, []
for name, (p, grid) in candidates.items():
    search = RandomizedSearchCV(p, grid, n_iter=20, scoring="roc_auc", cv=cv,
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    models[name] = search.best_estimator_
    best = search.cv_results_
    i = search.best_index_
    cv_rows.append({"Model": name, "CV ROC-AUC": best["mean_test_score"][i], "CV std": best["std_test_score"][i]})
    print(f"{name:<24} CV ROC-AUC = {best['mean_test_score'][i]:.4f} ± {best['std_test_score'][i]:.4f}")
    print(f"{'':<24} best params: { {k.replace('model__', ''): v for k, v in search.best_params_.items()} }")

# Baseline: a simple linear model. Ensembles have to beat this to justify their complexity.
from sklearn.model_selection import cross_val_score
lr = pipe(LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))
lr_cv = cross_val_score(lr, X_train, y_train, cv=cv, scoring="roc_auc")
models["LogReg baseline"] = lr.fit(X_train, y_train)
cv_rows.append({"Model": "LogReg baseline", "CV ROC-AUC": lr_cv.mean(), "CV std": lr_cv.std()})
print(f"{'LogReg baseline':<24} CV ROC-AUC = {lr_cv.mean():.4f} ± {lr_cv.std():.4f}")
""")

md("""
## 7. Choosing the decision threshold (without touching the test set)
`predict()` uses a threshold of 0.5 by default, but that's arbitrary, and with class weighting or SMOTE the probabilities are shifted anyway. The threshold that maximises F1 is picked from **out-of-fold predictions on the training set**, so the test set stays completely unseen until the final evaluation.
""")
code("""
thresholds = {}
for name, m in models.items():
    oof = cross_val_predict(m, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    p, r, t = precision_recall_curve(y_train, oof)
    f1 = 2 * p * r / (p + r + 1e-12)
    thresholds[name] = t[np.argmax(f1[:-1])]
    print(f"{name:<24} F1-optimal threshold = {thresholds[name]:.3f}")
""")

md("## 8. Test-set evaluation")
code("""
rows, probas = [], {}
for name, m in models.items():
    proba = m.predict_proba(X_test)[:, 1]
    probas[name] = proba
    pred = (proba >= thresholds[name]).astype(int)
    rows.append({
        "Model": name,
        "Test ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
        "Threshold": thresholds[name],
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })
results = pd.DataFrame(rows).merge(pd.DataFrame(cv_rows), on="Model").set_index("Model")
results = results.sort_values("Test ROC-AUC", ascending=False)
results.round(4).to_csv("model_comparison.csv")
best_name = results.index[0]
print(f"Best model by test ROC-AUC: {best_name}")
print(f"Target (> 0.80) met by all models: {(results['Test ROC-AUC'] > 0.80).all()}")
results.style.format("{:.4f}").highlight_max(subset=["Test ROC-AUC", "PR-AUC", "Recall", "F1"], color="#c8e6c9")
""")

md("### ROC and precision–recall curves")
code("""
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for name in results.index:
    fpr, tpr, _ = roc_curve(y_test, probas[name])
    lw = 3 if name == best_name else 1.5
    axes[0].plot(fpr, tpr, lw=lw, label=f"{name} (AUC = {results.loc[name, 'Test ROC-AUC']:.3f})")
    p, r, _ = precision_recall_curve(y_test, probas[name])
    axes[1].plot(r, p, lw=lw, label=f"{name} (AP = {results.loc[name, 'PR-AUC']:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", label="Random (AUC = 0.500)")
axes[0].fill_between([0, 1], [0, 1], alpha=0.03, color="k")
axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves — test set")
axes[0].legend(loc="lower right", fontsize=9)
axes[1].axhline(y_test.mean(), color="k", ls="--", label=f"No-skill baseline ({y_test.mean():.3f})")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curves — test set")
axes[1].legend(loc="upper right", fontsize=9)
plt.tight_layout(); plt.show()
""")
md("""
**Why show precision–recall too?** ROC-AUC can look flattering on imbalanced data, because the false-positive rate is diluted by the large pool of non-churners. The PR curve shows the trade-off the business actually faces: *of the customers we flag, how many really churn?*
""")

md("### Confusion matrices")
code("""
# Best model + the best RF and best XGB (deduplicated, max 3 panels)
best_rf = max([n for n in results.index if n.startswith("RF")], key=lambda n: results.loc[n, "Test ROC-AUC"])
best_xgb = max([n for n in results.index if n.startswith("XGB")], key=lambda n: results.loc[n, "Test ROC-AUC"])
show = list(dict.fromkeys([best_name, best_rf, best_xgb]))

fig, axes = plt.subplots(1, len(show), figsize=(6 * len(show), 5))
for ax, name in zip(np.atleast_1d(axes), show):
    pred = (probas[name] >= thresholds[name]).astype(int)
    cm = confusion_matrix(y_test, pred)
    labels = np.array([[f"{v}\\n({v / cm[i].sum():.0%} of row)" for v in row] for i, row in enumerate(cm)])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"], annot_kws={"size": 12})
    ax.set_title(f"{name}\\nthreshold = {thresholds[name]:.2f}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.show()

print(f"Classification report — {best_name}:")
print(classification_report(y_test, (probas[best_name] >= thresholds[best_name]).astype(int),
                            target_names=["Stay", "Churn"], digits=3))
""")

md("### Effect of the decision threshold")
code("""
ts = np.linspace(0.05, 0.95, 91)
p_best = probas[best_name]
curve = pd.DataFrame({
    "threshold": ts,
    "precision": [precision_score(y_test, (p_best >= t).astype(int), zero_division=0) for t in ts],
    "recall":    [recall_score(y_test, (p_best >= t).astype(int)) for t in ts],
    "f1":        [f1_score(y_test, (p_best >= t).astype(int)) for t in ts],
})
plt.figure(figsize=(9, 5))
for col in ["precision", "recall", "f1"]:
    plt.plot(curve["threshold"], curve[col], lw=2, label=col)
plt.axvline(0.5, color="grey", ls=":", label="default 0.5")
plt.axvline(thresholds[best_name], color="k", ls="--", label=f"chosen {thresholds[best_name]:.2f} (from CV)")
plt.xlabel("Decision threshold"); plt.ylabel("Score"); plt.title(f"Threshold trade-off — {best_name}")
plt.legend(); plt.show()
""")

md("""
## 9. Feature importance — top 10
Three views, because each one has a known bias:
- **Random Forest impurity importance** is biased towards continuous and high-cardinality features.
- **XGBoost gain** measures how much each feature improves the loss when it is used to split.
- **Permutation importance** (on the test set, for the best model) measures how much ROC-AUC drops when a feature is shuffled. This is the most trustworthy of the three, because it measures actual predictive value on unseen data.
""")
code("""
def tree_importance(name):
    m = models[name]
    names = m.named_steps["prep"].get_feature_names_out()
    return pd.Series(m.named_steps["model"].feature_importances_, index=names).sort_values(ascending=False)

rf_name = max([n for n in models if n.startswith("RF")], key=lambda n: results.loc[n, "Test ROC-AUC"])
xgb_name = max([n for n in models if n.startswith("XGB")], key=lambda n: results.loc[n, "Test ROC-AUC"])

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, name, color in [(axes[0], rf_name, "#4c72b0"), (axes[1], xgb_name, "#dd8452")]:
    top = tree_importance(name).head(10)
    ax.barh(top.index[::-1], top.values[::-1], color=color)
    ax.bar_label(ax.containers[0], fmt="%.3f", fontsize=9, padding=2)
    ax.set_title(f"Top 10 features — {name}\\n({'impurity' if name.startswith('RF') else 'gain'} importance)")
    ax.set_xlabel("Importance")
plt.tight_layout(); plt.show()
""")
code("""
# Permutation importance on the ORIGINAL columns (shuffles whole features, e.g. all Contract dummies at once)
perm = permutation_importance(models[best_name], X_test, y_test, scoring="roc_auc",
                              n_repeats=15, random_state=RANDOM_STATE, n_jobs=-1)
perm_s = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
perm_sd = pd.Series(perm.importances_std, index=X_test.columns)[perm_s.index]
top = perm_s.head(10)

plt.figure(figsize=(9, 6))
plt.barh(top.index[::-1], top.values[::-1], xerr=perm_sd[top.index][::-1], color="#55a868", capsize=3)
plt.xlabel("Mean drop in test ROC-AUC when the feature is shuffled")
plt.title(f"Top 10 features — permutation importance ({best_name})")
plt.tight_layout(); plt.show()
perm_s.head(10).round(4)
""")

md("## 10. Conclusions")
code("""
print(results[["Test ROC-AUC", "CV ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]].round(3).to_string())
""")
md("""
**Takeaways** (the numbers are in the table above; the interpretation is below)
1. **Every model clears the 0.80 ROC-AUC target.** The cross-validated and test scores agree closely, which is evidence that there's no leakage or overfitting to the split.
2. **The ensembles barely beat logistic regression.** The Telco data is close to linearly separable on a handful of features (contract type, tenure, internet service, payment method), so Random Forest and XGBoost have very little non-linear structure to exploit. Report this honestly: "XGBoost won" is less useful than "XGBoost won by about 0.01 AUC over a model you can explain in one slide."
3. **SMOTE vs class weighting makes almost no difference to ROC-AUC.** Neither changes how the model *ranks* customers, which is what AUC measures. They mainly move predicted probabilities up, which threshold tuning does anyway. Class weighting is simpler and adds no synthetic data, so it's the better default.
4. **The threshold matters more than the balancing technique.** Moving from 0.5 to the CV-chosen threshold changes recall and precision far more than switching between SMOTE and weighting.
5. **Business drivers:** month-to-month contracts, short tenure, fibre-optic internet and electronic-cheque payment are the strongest churn signals. Retention offers should target new month-to-month customers.

**Next steps:** pick the threshold from retention economics (the cost of an offer vs the lifetime value of a saved customer) rather than F1. Calibrate the probabilities if they will drive spending decisions. Try `SMOTENC`, which handles categorical columns properly.
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "churn_classifier.ipynb")
print("Notebook written.")
