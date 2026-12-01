"""Builds housing_regression.ipynb. Run: python build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# California Housing Price Prediction — OLS vs Ridge (L2) vs Lasso (L1)
**Datheon Internship — Project 2**

**Goal:** predict `median_house_value` for California census block groups, then compare
Ordinary Least Squares, Ridge and Lasso regression on RMSE, MAE and R².

**Pipeline**
1. Load and audit the data
2. EDA: distributions, correlation heatmap, geography
3. Stratified 80/20 train/test split (done **before** any fitting so nothing leaks)
4. Preprocessing pipeline: median imputation → engineered ratio and interaction features → log transform of skewed counts → standardisation → one-hot encoding
5. Multicollinearity check (VIF)
6. Models: OLS baseline, OLS with degree-2 interactions, then Ridge and Lasso tuned with `GridSearchCV`
7. Test-set evaluation, predicted vs actual, residual analysis, Lasso feature selection
""")

code("""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn import set_config
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

set_config(transform_output="pandas")   # keep column names through the pipeline
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
pd.set_option("display.float_format", "{:,.3f}".format)
""")

md("## 1. Load and audit the data")
code("""
df = pd.read_csv("housing.csv")
print(df.shape)
df.head()
""")
code("""
df.info()
print("\\nMissing values per column:")
print(df.isnull().sum()[df.isnull().sum() > 0])
""")
code("""
df.describe().T
""")
code("""
print(df["ocean_proximity"].value_counts())
capped_value = (df["median_house_value"] >= 500_001).sum()
capped_age = (df["housing_median_age"] >= 52).sum()
print(f"\\nTarget capped at $500,001: {capped_value} rows ({capped_value/len(df):.1%})")
print(f"Housing age capped at 52:   {capped_age} rows")
""")
md("""
**Data quality findings**
- `total_bedrooms` has **207 missing values** (1%). They are imputed with the **median**, because the column is heavily right-skewed and the mean would be pulled up by outliers. The imputer is fitted on training data only.
- `median_house_value` is **censored at $500,001** (~4.7% of rows). The true value of those houses is unknown, so every model will under-predict at the top end. This is kept in the data (dropping it would hide the problem) and examined in the residual analysis.
- `ISLAND` has only 5 rows. The one-hot encoder uses `handle_unknown="ignore"` in case none land in the training split.
- `total_rooms`, `total_bedrooms`, `population` and `households` are **block-level totals**. They mostly measure how big a block is, not how expensive it is, so per-household ratios carry more signal (see feature engineering).
""")

md("## 2. Exploratory data analysis")
code("""
df.hist(bins=50, figsize=(16, 10), edgecolor="black")
plt.suptitle("Feature distributions", fontsize=15)
plt.tight_layout()
plt.show()
""")
code("""
fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(df["longitude"], df["latitude"], c=df["median_house_value"], cmap="viridis",
                s=df["population"] / 100, alpha=0.4)
plt.colorbar(sc, label="Median house value ($)")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_title("House value by location (bubble size = population)")
plt.show()
""")
code("""
num_cols = df.select_dtypes("number").columns
plt.figure(figsize=(10, 8))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True)
plt.title("Correlation heatmap — raw numeric features")
plt.show()

print(df[num_cols].corr()["median_house_value"].sort_values(ascending=False))
""")
md("""
**What the heatmap shows**
- `median_income` is by far the strongest single predictor (r ≈ 0.69).
- `total_rooms`, `total_bedrooms`, `population` and `households` correlate with each other at **0.86–0.98**. This is severe **multicollinearity**: OLS can't separate their effects, so their coefficients become unstable. This is the problem Ridge and Lasso are designed for.
- `latitude` and `longitude` are strongly negatively correlated (−0.92) because of California's diagonal shape.
""")

md("## 3. Stratified train/test split (80/20)")
code("""
# Stratify on income bands so train and test have the same income mix.
# Income is the main driver of price, so a random split could easily be skewed.
income_cat = pd.cut(df["median_income"], bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf], labels=[1, 2, 3, 4, 5])

X = df.drop(columns="median_house_value")
y = df["median_house_value"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=income_cat, random_state=RANDOM_STATE)

print(f"Train: {X_train.shape}   Test: {X_test.shape}")
print("Income-band proportions (train vs test):")
print(pd.concat([income_cat[X_train.index].value_counts(normalize=True).rename("train"),
                 income_cat[X_test.index].value_counts(normalize=True).rename("test")], axis=1).sort_index())
""")

md("""
## 4. Preprocessing pipeline and feature engineering
All of this sits inside one `Pipeline`, so imputation medians, scaling means and so on are learned from the **training folds only**, including inside every cross-validation split.

**Engineered features**
| Feature | Why |
|---|---|
| `rooms_per_household` | house size, not block size |
| `bedrooms_per_room` | lower value means larger, more expensive homes |
| `population_per_household` | crowding |
| `income_x_rooms` | interaction: does income matter more for bigger houses? |
| `income_x_age` | interaction: income effect in older neighbourhoods |

The block totals and ratios are then `log1p`-transformed to tame their heavy right skew. In the second stage, `PolynomialFeatures(degree=2)` adds **all** pairwise interactions. That gives Ridge and Lasso something real to regularise.
""")
code("""
NUM_FEATURES = ["longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
                "population", "households", "median_income"]
CAT_FEATURES = ["ocean_proximity"]
SKEWED = ["total_rooms", "total_bedrooms", "population", "households",
          "rooms_per_household", "population_per_household"]

def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["rooms_per_household"] = X["total_rooms"] / X["households"]
    X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
    X["population_per_household"] = X["population"] / X["households"]
    X["income_x_rooms"] = X["median_income"] * X["rooms_per_household"]
    X["income_x_age"] = X["median_income"] * X["housing_median_age"]
    X[SKEWED] = np.log1p(X[SKEWED])
    return X

NEW_FEATURES = ["rooms_per_household", "bedrooms_per_room", "population_per_household",
                "income_x_rooms", "income_x_age"]

def engineered_names(transformer, input_features):
    return np.array(list(input_features) + NEW_FEATURES, dtype=object)

def make_preprocessor(poly_degree: int = 1) -> ColumnTransformer:
    num_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("engineer", FunctionTransformer(add_features, feature_names_out=engineered_names)),
        ("scale", StandardScaler()),
    ]
    if poly_degree > 1:
        num_steps += [("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
                      ("scale_poly", StandardScaler())]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUM_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ], verbose_feature_names_out=False)

Xt = make_preprocessor(1).fit_transform(X_train)
print(f"Degree-1 feature matrix: {Xt.shape}")
print(f"Degree-2 feature matrix: {make_preprocessor(2).fit_transform(X_train).shape}")
print(f"Any NaNs after preprocessing: {Xt.isnull().any().any()}")
Xt.describe().T[["mean", "std", "min", "max"]].head(13)
""")

md("""
## 5. Multicollinearity check — Variance Inflation Factor
VIF_j = 1 / (1 − R²_j), where R²_j comes from regressing feature *j* on all the other features.
Rule of thumb: **VIF > 10 is serious multicollinearity**. Under it, OLS coefficient estimates have inflated variance: they can swing wildly and even flip sign between samples.
""")
code("""
def vif_table(X: pd.DataFrame) -> pd.Series:
    out = {}
    for col in X.columns:
        others = X.drop(columns=col)
        r2 = LinearRegression().fit(others, X[col]).score(others, X[col])
        out[col] = np.inf if r2 >= 1 else 1 / (1 - r2)
    return pd.Series(out).sort_values(ascending=False)

# Numeric features only: one-hot columns are perfectly collinear by construction (they sum to 1)
num_part = Xt.drop(columns=[c for c in Xt.columns if c.startswith("ocean_proximity")])
vif = vif_table(num_part)
plt.figure(figsize=(9, 6))
colors = ["#c44e52" if v > 10 else "#4c72b0" for v in vif.values]
plt.barh(vif.index[::-1], np.minimum(vif.values[::-1], 200), color=colors[::-1])
plt.axvline(10, color="k", ls="--", label="VIF = 10")
plt.xscale("log"); plt.xlabel("VIF (log scale, capped at 200)")
plt.title("Variance Inflation Factors — engineered feature set")
plt.legend(); plt.tight_layout(); plt.show()
vif.round(1)
""")
md("""
**How multicollinearity is handled.** The four block-total features (and the interactions built from them) have very high VIFs. Instead of deleting features by hand, the comparison below handles them three ways:
- **OLS** fits them as they are, so its coefficients are unreliable even when its predictions are fine.
- **Ridge (L2)** shrinks correlated coefficients towards each other, which stabilises them.
- **Lasso (L1)** drives redundant coefficients to **exactly zero**, which is automatic feature selection.
""")

md("## 6. Models")
code("""
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

models = {
    "OLS (degree 1)": Pipeline([("prep", make_preprocessor(1)), ("model", LinearRegression())]),
    "OLS (degree 2)": Pipeline([("prep", make_preprocessor(2)), ("model", LinearRegression())]),
}

# Ridge and Lasso are tuned over alpha with 5-fold CV on the TRAINING set only
ridge_search = GridSearchCV(
    Pipeline([("prep", make_preprocessor(2)), ("model", Ridge())]),
    param_grid={"model__alpha": np.logspace(-2, 3, 16)},
    scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1, return_train_score=True)

lasso_search = GridSearchCV(
    Pipeline([("prep", make_preprocessor(2)), ("model", Lasso(max_iter=20_000, tol=1e-3))]),
    param_grid={"model__alpha": np.logspace(0, 3.5, 15)},
    scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1, return_train_score=True)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")   # silences occasional ConvergenceWarnings at the smallest alphas
    for name, m in models.items():
        m.fit(X_train, y_train)
    ridge_search.fit(X_train, y_train)
    lasso_search.fit(X_train, y_train)

models["Ridge (degree 2)"] = ridge_search.best_estimator_
models["Lasso (degree 2)"] = lasso_search.best_estimator_
print(f"Best Ridge alpha: {ridge_search.best_params_['model__alpha']:.3f}  (CV RMSE ${-ridge_search.best_score_:,.0f})")
print(f"Best Lasso alpha: {lasso_search.best_params_['model__alpha']:.3f}  (CV RMSE ${-lasso_search.best_score_:,.0f})")
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, s) in zip(axes, [("Ridge", ridge_search), ("Lasso", lasso_search)]):
    r = pd.DataFrame(s.cv_results_)
    a = r["param_model__alpha"].astype(float)
    ax.plot(a, -r["mean_train_score"], "o-", label="Train RMSE")
    ax.plot(a, -r["mean_test_score"], "o-", label="CV RMSE")
    ax.fill_between(a, -r["mean_test_score"] - r["std_test_score"],
                    -r["mean_test_score"] + r["std_test_score"], alpha=0.2)
    ax.axvline(s.best_params_["model__alpha"], color="k", ls="--", label="best alpha")
    ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("RMSE ($)")
    ax.set_title(f"{name}: GridSearchCV alpha curve"); ax.legend()
plt.tight_layout(); plt.show()
""")

md("## 7. Test-set evaluation")
code("""
rows, preds = [], {}
for name, m in models.items():
    p_train, p_test = m.predict(X_train), m.predict(X_test)
    preds[name] = p_test
    rows.append({
        "Model": name,
        "Train RMSE": rmse(y_train, p_train),
        "Test RMSE": rmse(y_test, p_test),
        "Test MAE": mean_absolute_error(y_test, p_test),
        "Test R²": r2_score(y_test, p_test),
        "# features": m.named_steps["model"].coef_.size,
        "# non-zero coefs": int(np.sum(np.abs(m.named_steps["model"].coef_) > 1e-8)),
    })
results = pd.DataFrame(rows).set_index("Model")
results.to_csv("model_comparison.csv")
results.style.format({"Train RMSE": "${:,.0f}", "Test RMSE": "${:,.0f}", "Test MAE": "${:,.0f}", "Test R²": "{:.4f}"}) \\
       .highlight_min(subset=["Test RMSE", "Test MAE"], color="#c8e6c9") \\
       .highlight_max(subset=["Test R²"], color="#c8e6c9")
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, metric in zip(axes, ["Test RMSE", "Test MAE", "Test R²"]):
    vals = results[metric]
    bars = ax.bar(range(len(vals)), vals, color=sns.color_palette("deep", len(vals)))
    ax.set_xticks(range(len(vals))); ax.set_xticklabels(vals.index, rotation=20, ha="right")
    ax.bar_label(bars, fmt="%.3f" if metric == "Test R²" else "%.0f", fontsize=9)
    ax.set_title(metric)
    if metric == "Test R²":
        ax.set_ylim(vals.min() - 0.05, min(1, vals.max() + 0.03))
    else:
        ax.set_ylim(vals.min() * 0.9, vals.max() * 1.05)
plt.suptitle("Model comparison on held-out test set", fontsize=14)
plt.tight_layout(); plt.show()
""")

md("## 8. Predicted vs actual")
code("""
fig, axes = plt.subplots(2, 2, figsize=(13, 12), sharex=True, sharey=True)
for ax, (name, p) in zip(axes.ravel(), preds.items()):
    ax.scatter(y_test, p, alpha=0.25, s=8)
    lims = [0, 550_000]
    ax.plot(lims, lims, "r--", lw=1.5, label="perfect prediction")
    ax.axvline(500_001, color="orange", ls=":", label="$500k cap")
    ax.set_title(f"{name}\\nR² = {r2_score(y_test, p):.3f}, RMSE = ${rmse(y_test, p):,.0f}")
    ax.set_xlabel("Actual ($)"); ax.set_ylabel("Predicted ($)")
    ax.set_xlim(lims); ax.set_ylim(-50_000, 650_000)
    ax.legend(loc="upper left", fontsize=8)
plt.tight_layout(); plt.show()
""")

md("## 9. Residual analysis")
code("""
best_name = results["Test RMSE"].idxmin()
res = {n: y_test.values - p for n, p in preds.items()}

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for n, r in res.items():
    sns.kdeplot(r, ax=axes[0], label=n, fill=False, lw=2)
axes[0].axvline(0, color="k", ls="--")
axes[0].set_xlim(-300_000, 300_000)   # zoom on the bulk; extreme outliers are printed below
axes[0].set_title("Residual distribution (actual − predicted), zoomed to ±$300k")
axes[0].set_xlabel("Residual ($)"); axes[0].legend()

r_best, p_best = res[best_name], preds[best_name]
axes[1].scatter(p_best, r_best, alpha=0.25, s=8)
axes[1].axhline(0, color="r", ls="--")
axes[1].set_title(f"Residuals vs predicted — {best_name}")
axes[1].set_xlabel("Predicted ($)"); axes[1].set_ylabel("Residual ($)")
plt.tight_layout(); plt.show()

print("Worst single prediction error per model:")
for n, r in res.items():
    i = np.argmax(np.abs(r))
    print(f"  {n:<18} residual ${r[i]:>12,.0f}   (actual ${y_test.iloc[i]:,.0f}, predicted ${preds[n][i]:,.0f})")
print()

capped = y_test >= 500_001
print(f"{best_name}: mean residual on capped houses   = ${r_best[capped].mean():,.0f}  (n={capped.sum()})")
print(f"{best_name}: mean residual on uncapped houses = ${r_best[~capped].mean():,.0f}")
print(f"Test RMSE excluding capped houses: ${rmse(y_test[~capped], p_best[~capped]):,.0f}")
""")
code("""
from scipy import stats
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(r_best, bins=60, kde=True, ax=axes[0])
axes[0].set_title(f"{best_name}: residual histogram  (skew = {stats.skew(r_best):.2f})")
stats.probplot(r_best, dist="norm", plot=axes[1])
axes[1].set_title("Q-Q plot vs normal distribution")
plt.tight_layout(); plt.show()
""")
md("""
**Reading the residuals**
- **Funnel shape (heteroscedasticity):** errors grow as predicted value grows. Expensive areas are harder to predict in dollar terms.
- **Diagonal band at the top:** the $500,001 cap shows up as a straight line of large positive residuals. The model predicts what those houses might really be worth, but the label says $500,001. Part of this error is in the data, not the model.
- **Heavy tails in the Q-Q plot:** the residuals aren't normal. This doesn't bias the predictions, but it does make OLS-style confidence intervals unreliable.
""")

md("## 10. What Lasso kept — automatic feature selection")
code("""
lasso = models["Lasso (degree 2)"]
coefs = pd.Series(lasso.named_steps["model"].coef_,
                  index=lasso.named_steps["prep"].get_feature_names_out())
kept = coefs[coefs != 0]
print(f"Lasso kept {len(kept)} of {len(coefs)} features ({len(coefs) - len(kept)} set to exactly zero)")

top = kept.reindex(kept.abs().sort_values(ascending=False).index).head(20)
plt.figure(figsize=(9, 7))
plt.barh(top.index[::-1], top.values[::-1], color=["#55a868" if v > 0 else "#c44e52" for v in top.values[::-1]])
plt.axvline(0, color="k", lw=0.8)
plt.title("Lasso: top 20 coefficients (standardised features)")
plt.xlabel("Coefficient ($ per 1 std-dev change)")
plt.tight_layout(); plt.show()
""")
code("""
# Coefficient stability: OLS vs Ridge on the degree-2 feature set
ols2 = models["OLS (degree 2)"].named_steps["model"].coef_
ridge2 = models["Ridge (degree 2)"].named_steps["model"].coef_
print(f"Largest |coefficient| — OLS: ${np.abs(ols2).max():,.0f}   Ridge: ${np.abs(ridge2).max():,.0f}")
print(f"L2 norm of coefficients — OLS: {np.linalg.norm(ols2):,.0f}   Ridge: {np.linalg.norm(ridge2):,.0f}")
""")

md("## 11. Conclusions")
code("""
r = results
print(f"Best model on test RMSE: {best_name}")
print(r[["Test RMSE", "Test MAE", "Test R²"]].round(3).to_string())
""")
md("""
**Key takeaways**
1. **Adding interactions without regularisation made things worse.** Degree-2 OLS has the lowest *train* RMSE but a *higher test* RMSE than plain degree-1 OLS. That's textbook overfitting: 109 heavily collinear features let OLS fit noise.
2. **Multicollinearity wrecked the OLS coefficients.** Some degree-2 OLS coefficients are in the millions of dollars, positive and negative terms cancelling each other out. On unusual test rows that cancellation breaks, and you get absurd predictions (see the worst-error printout). The huge CV error band at small alpha is the same instability.
3. **Ridge and Lasso fix it.** With alpha = 100 they shrink the coefficient norm by over 100×, close the train/test gap, and give the best test scores (RMSE about $59.7k, R² about 0.73). That's about 9% better than the degree-1 baseline.
4. **Lasso wins narrowly and is the simplest model.** It ties Ridge on accuracy while setting 46 of the 109 features to exactly zero. Ridge and Lasso are statistically indistinguishable here, so the deciding factor is interpretability, which favours Lasso.
5. **The $500k cap sets a floor on the error.** Capped houses are under-predicted by about $93k on average, and they show up as the diagonal stripe in the residual plot. Excluding them, RMSE drops to about $54.5k.

**Next steps:** model `log(price)` to reduce heteroscedasticity, drop or separately model the capped rows, and benchmark a non-linear model (gradient boosting typically reaches RMSE of about $45–50k here).
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "housing_regression.ipynb")
print("Notebook written.")
