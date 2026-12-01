"""
Datheon Internship — Supervised Classification on the Iris Dataset
==================================================================

Pipeline:
  1. Load iris.csv with Pandas and sanity-check it
  2. Exploratory pairplot (Seaborn)
  3. 80/20 stratified train/test split
  4. StandardScaler fitted on the TRAINING set only (inside a Pipeline -> no leakage)
  5. Train LogisticRegression and DecisionTreeClassifier
  6. Benchmark accuracy, precision, recall, F1 (macro-averaged) + 5-fold CV
  7. Confusion-matrix heatmaps
  8. Decision-boundary plots (2-D, petal features)

Run:  python iris_classifier.py
Outputs go to ./outputs/
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to files; works with no display attached
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "iris.csv"
OUT_DIR = BASE_DIR / "outputs"
RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET = "species"
BOUNDARY_FEATURES = ["petal_length", "petal_width"]  # most separable pair

sns.set_theme(style="whitegrid")
PALETTE = ["#4C72B0", "#DD8452", "#55A868"]


# ----------------------------------------------------------------------------
# 1. Load + validate
# ----------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)

    missing_cols = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"CSV is missing columns: {missing_cols}")
    if df[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError("Dataset contains missing values")

    print("=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape}")
    print(f"Class distribution:\n{df[TARGET].value_counts().to_string()}")
    dupes = df.duplicated().sum()
    print(f"Exact duplicate rows: {dupes} (kept — they are real measurements)")
    print(f"\nSummary statistics:\n{df[FEATURES].describe().round(2)}\n")
    return df


# ----------------------------------------------------------------------------
# 2. EDA
# ----------------------------------------------------------------------------
def plot_pairplot(df: pd.DataFrame) -> None:
    g = sns.pairplot(df, hue=TARGET, palette=PALETTE, diag_kind="kde",
                     plot_kws={"alpha": 0.7, "s": 35, "edgecolor": "white"})
    g.figure.suptitle("Iris — Pairwise Feature Relationships", y=1.02, fontsize=14)
    g.savefig(OUT_DIR / "01_pairplot.png", dpi=150, bbox_inches="tight")
    plt.close(g.figure)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, square=True, ax=ax)
    ax.set_title("Feature Correlation Matrix")
    fig.savefig(OUT_DIR / "02_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 3–5. Models
# ----------------------------------------------------------------------------
def build_models() -> dict:
    """Scaler lives INSIDE each pipeline, so it is fit only on training folds.
    The tree doesn't need scaling (splits are scale-invariant) but we keep it
    for a like-for-like comparison, as the brief requires."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
        ]),
    }


def evaluate(name, model, X_train, X_test, y_train, y_test, X_all, y_all) -> dict:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_all, y_all, cv=cv, scoring="accuracy")

    metrics = {
        "Model": name,
        "Train Accuracy": accuracy_score(y_train, model.predict(X_train)),
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Precision (macro)": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "F1 (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "5-Fold CV Acc (mean)": cv_scores.mean(),
        "5-Fold CV Acc (std)": cv_scores.std(),
    }

    print("=" * 70)
    print(f"{name.upper()}")
    print("=" * 70)
    print(classification_report(y_test, y_pred, digits=3))
    print(f"5-fold CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}\n")
    return metrics, y_pred


# ----------------------------------------------------------------------------
# 6. Confusion matrices
# ----------------------------------------------------------------------------
def plot_confusion_matrices(y_test, predictions: dict, labels) -> None:
    fig, axes = plt.subplots(1, len(predictions), figsize=(6 * len(predictions), 5))
    for ax, (name, y_pred) in zip(np.atleast_1d(axes), predictions.items()):
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    annot_kws={"size": 14})
        acc = np.trace(cm) / cm.sum()
        ax.set_title(f"{name}\nTest accuracy = {acc:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# 7. Decision boundaries
# ----------------------------------------------------------------------------
def plot_decision_boundaries(df, train_idx, test_idx, labels) -> None:
    """A 4-D model can't be drawn on a 2-D plane, so we retrain the same model
    types on the two petal features only. The plot shows HOW each algorithm
    carves up space — not the exact 4-feature models scored above."""
    X2 = df[BOUNDARY_FEATURES].values
    y = df[TARGET].values
    label_to_int = {lab: i for i, lab in enumerate(labels)}
    y_int = np.array([label_to_int[v] for v in y])

    X_tr, X_te = X2[train_idx], X2[test_idx]
    y_tr, y_te = y_int[train_idx], y_int[test_idx]

    x_min, x_max = X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5
    y_min, y_max = X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    grid = np.c_[xx.ravel(), yy.ravel()]

    bg = ListedColormap(["#c6d4ea", "#f4d3bd", "#c8e2cd"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (name, model) in zip(axes, build_models().items()):
        model.fit(X_tr, y_tr)
        Z = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, Z, cmap=bg, alpha=0.9)
        ax.contour(xx, yy, Z, colors="k", linewidths=0.6, alpha=0.5)
        for i, lab in enumerate(labels):
            m_tr, m_te = y_tr == i, y_te == i
            ax.scatter(X_tr[m_tr, 0], X_tr[m_tr, 1], c=PALETTE[i], edgecolor="k",
                       s=40, label=f"{lab} (train)")
            ax.scatter(X_te[m_te, 0], X_te[m_te, 1], c=PALETTE[i], edgecolor="k",
                       s=90, marker="*", label=f"{lab} (test)")
        acc = accuracy_score(y_te, model.predict(X_te))
        ax.set_title(f"{name} — decision boundary\n(2-feature model, test acc = {acc:.3f})")
        ax.set_xlabel("Petal length (cm)")
        ax.set_ylabel("Petal width (cm)")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    axes[0].legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_decision_boundaries.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(results: pd.DataFrame) -> None:
    cols = ["Test Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    long = results.melt(id_vars="Model", value_vars=cols, var_name="Metric", value_name="Score")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=long, x="Metric", y="Score", hue="Model", palette=PALETTE[:2], ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=9, padding=2)
    ax.set_ylim(0.8, 1.02)
    ax.set_title("Model Benchmark on Held-out 20% Test Set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "05_metric_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    df = load_data(DATA_PATH)
    labels = sorted(df[TARGET].unique())

    plot_pairplot(df)

    X, y = df[FEATURES], df[TARGET]
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows "
          f"(stratified, random_state={RANDOM_STATE})\n")

    rows, preds = [], {}
    for name, model in build_models().items():
        m, y_pred = evaluate(name, model, X_train, X_test, y_train, y_test, X, y)
        rows.append(m)
        preds[name] = y_pred

    results = pd.DataFrame(rows)
    print("=" * 70)
    print("BENCHMARK SUMMARY")
    print("=" * 70)
    print(results.round(4).to_string(index=False))
    results.round(4).to_csv(OUT_DIR / "benchmark_results.csv", index=False)

    plot_confusion_matrices(y_test, preds, labels)
    plot_decision_boundaries(df, train_idx, test_idx, labels)
    plot_metric_comparison(results)

    print(f"\nAll plots and results saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
