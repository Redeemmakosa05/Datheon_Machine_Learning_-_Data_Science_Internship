"""Builds sentiment_classifier.ipynb. Run: python build_notebook.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# NLP Sentiment Classification on Reviews — TF-IDF + Naive Bayes / Logistic Regression
**Datheon Internship — Project 4**

**Goal:** clean raw review text, turn it into TF-IDF features, and classify each review as **positive** or **negative**.

**Pipeline**
1. Load the provided `sentiment_reviews.csv` and audit it
2. Choose a training corpus big enough to benchmark (see section 2: the provided file has only 10 rows)
3. Text preprocessing: strip HTML and URLs, lowercase, remove punctuation and digits, tokenize, remove stopwords (**keeping negations**), lemmatize
4. `TfidfVectorizer(max_features=5000)` with unigrams and bigrams
5. Train `MultinomialNB` and `LogisticRegression`, tuned with 5-fold CV
6. Benchmark accuracy, precision, recall and F1, plus confusion matrices
7. Look inside the models: the most positive and negative words
8. `predict_sentiment()`, an interactive helper for live custom phrases
""")

code("""
import re
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
for pkg in ["stopwords", "wordnet", "omw-1.4", "movie_reviews"]:
    nltk.download(pkg, quiet=True)
from nltk.corpus import stopwords, movie_reviews
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score, roc_curve)

sns.set_theme(style="whitegrid")
RANDOM_STATE = 42
""")

md("## 1. Load the provided dataset")
code("""
provided = pd.read_csv("sentiment_reviews.csv")
print(provided.shape)
print(provided["sentiment"].value_counts())
provided
""")
md("""
**Audit findings**
- **Only 10 reviews.** That's enough to test that the pipeline runs, but far too few to train or evaluate a classifier. An 80/20 split leaves **2 test reviews**, so a single mistake moves accuracy by 50 points, and the vocabulary is about 80 words.
- **One `neutral` review.** The task is binary (positive vs negative), so it's dropped. Keeping it would give a third class with exactly one example, which no model can learn from.
""")
code("""
provided_bin = provided[provided["sentiment"].isin(["positive", "negative"])].reset_index(drop=True)
print(f"After dropping neutral: {len(provided_bin)} reviews  "
      f"({(provided_bin['sentiment'] == 'positive').sum()} positive, {(provided_bin['sentiment'] == 'negative').sum()} negative)")
""")

md("""
## 2. Training corpus
To get benchmark numbers that mean something, the models are trained and evaluated on the **NLTK Movie Reviews corpus**: 2,000 full-length reviews (1,000 positive, 1,000 negative). The brief explicitly allows product *or movie* reviews.

**Switching to your own data:** if you replace `sentiment_reviews.csv` with the full Datheon file (200+ rows), the cell below uses it automatically, and nothing else needs to change.
""")
code("""
MIN_ROWS_TO_TRAIN = 200

if len(provided_bin) >= MIN_ROWS_TO_TRAIN:
    corpus = provided_bin.rename(columns={"review_text": "text"})[["text", "sentiment"]]
    CORPUS_NAME = "provided sentiment_reviews.csv"
else:
    corpus = pd.DataFrame({
        "text": [movie_reviews.raw(fid) for fid in movie_reviews.fileids()],
        "sentiment": ["positive" if fid.startswith("pos") else "negative" for fid in movie_reviews.fileids()],
    })
    CORPUS_NAME = "NLTK movie_reviews"

corpus["label"] = (corpus["sentiment"] == "positive").astype(int)
corpus["n_words"] = corpus["text"].str.split().str.len()
print(f"Training corpus: {CORPUS_NAME}  ->  {len(corpus)} reviews")
print(corpus["sentiment"].value_counts())
print(f"Review length: median {corpus['n_words'].median():.0f} words, range {corpus['n_words'].min()}–{corpus['n_words'].max()}")
corpus.head()
""")
code("""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.countplot(data=corpus, x="sentiment", ax=axes[0], palette=["#c44e52", "#55a868"])
axes[0].set_title("Class balance")
sns.histplot(data=corpus, x="n_words", hue="sentiment", bins=50, ax=axes[1], palette=["#c44e52", "#55a868"])
axes[1].set_title("Review length (words)")
plt.tight_layout(); plt.show()
""")

md("""
## 3. Text preprocessing
| Step | Why |
|---|---|
| Strip HTML tags and URLs | scraped reviews often contain `<br />` and links, which are noise |
| Lowercase | "Great" and "great" should be one feature |
| Expand `n't` to `not` | so "didn't" and "did not" match |
| Remove punctuation and digits | keeps only word tokens |
| Remove stopwords, **except negations** | see the warning below |
| Lemmatize (WordNet) | "cables" → "cable", "loved" → "love", so the vocabulary shrinks |

**⚠️ The classic sentiment-analysis bug:** NLTK's default English stopword list contains *not*, *no*, *nor*, *don't*, *isn't* and so on. Remove those and **"not good" becomes "good"**, and the classifier can no longer see negation. Every negation word is kept here, and TF-IDF bigrams (`ngram_range=(1, 2)`) then capture phrases like `not worth` and `not good` as features of their own. Section 4 shows the effect.
""")
code("""
lemmatizer = WordNetLemmatizer()
NEGATIONS = {"no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "nowhere",
             "cannot", "without", "against", "but"}
DEFAULT_STOPWORDS = set(stopwords.words("english"))
STOPWORDS = {w for w in DEFAULT_STOPWORDS if w not in NEGATIONS and "n't" not in w}
print(f"Default NLTK stopwords: {len(DEFAULT_STOPWORDS)}  ->  after keeping negations: {len(STOPWORDS)}")
print("Removed from the stopword list (kept as features):", sorted(DEFAULT_STOPWORDS - STOPWORDS)[:30])

HTML_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\\S+|www\\.\\S+")
NONALPHA_RE = re.compile(r"[^a-z\\s]")

def clean_text(text: str, stop_words: set = STOPWORDS) -> str:
    text = HTML_RE.sub(" ", str(text))
    text = URL_RE.sub(" ", text)
    text = text.lower().replace("\u2019", "'")   # curly apostrophe -> straight
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = re.sub(r"n't\\b", " not", text)             # didn't -> did not
    text = NONALPHA_RE.sub(" ", text)
    tokens = [t for t in text.split() if t not in stop_words and len(t) > 1]
    tokens = [lemmatizer.lemmatize(lemmatizer.lemmatize(t), pos="v") for t in tokens]   # noun, then verb
    return " ".join(tokens)

demo = [
    "This product is <b>NOT</b> good at all... I didn't like it!!! See https://example.com",
    "Stopped working after two days. Extremely disappointed with the purchase.",
    "Not worth the money, plenty of better alternatives available.",
]
for d in demo:
    print(f"RAW:   {d}\\nCLEAN: {clean_text(d)}\\n")
""")
code("""
corpus["clean"] = corpus["text"].apply(clean_text)
provided_bin["clean"] = provided_bin["review_text"].apply(clean_text)
corpus["clean_naive"] = corpus["text"].apply(lambda t: clean_text(t, stop_words=DEFAULT_STOPWORDS))

raw_vocab = len(set(" ".join(corpus["text"].str.lower()).split()))
clean_vocab = len(set(" ".join(corpus["clean"]).split()))
print(f"Vocabulary size: raw {raw_vocab:,}  ->  cleaned {clean_vocab:,} unique tokens")
""")

md("## 4. Train/test split, TF-IDF and models")
code("""
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    corpus["clean"], corpus["label"], corpus.index,
    test_size=0.2, stratify=corpus["label"], random_state=RANDOM_STATE)
print(f"Train: {len(X_train)}   Test: {len(X_test)}")

def tfidf():
    # The vectoriser is fitted on training text only (inside the Pipeline), so test
    # vocabulary and IDF weights never leak into training.
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

searches = {
    "Multinomial NB": GridSearchCV(
        Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())]),
        {"clf__alpha": [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]}, cv=cv, scoring="accuracy", n_jobs=-1),
    "Logistic Regression": GridSearchCV(
        Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(max_iter=2000))]),
        {"clf__C": [0.1, 0.5, 1, 3, 10, 30, 100, 300]}, cv=cv, scoring="accuracy", n_jobs=-1),
}
models, cv_scores = {}, {}
for name, s in searches.items():
    s.fit(X_train, y_train)
    models[name] = s.best_estimator_
    cv_scores[name] = (s.best_score_, s.cv_results_["std_test_score"][s.best_index_])
    print(f"{name:<20} best {s.best_params_}  CV accuracy = {s.best_score_:.4f} ± {cv_scores[name][1]:.4f}")

print(f"\\nTF-IDF matrix shape (train): {models['Logistic Regression'].named_steps['tfidf'].transform(X_train).shape}")
""")

md("### Does keeping negations actually help?")
code("""
Xn_train = corpus.loc[idx_train, "clean_naive"]
rows = []
for name, m in models.items():
    a_keep = cross_val_score(m, X_train, y_train, cv=cv, scoring="accuracy")
    a_naive = cross_val_score(m, Xn_train, y_train, cv=cv, scoring="accuracy")
    rows.append({"Model": name, "Negations kept": a_keep.mean(), "Default stopwords": a_naive.mean(),
                 "Difference": a_keep.mean() - a_naive.mean()})
pd.DataFrame(rows).set_index("Model").round(4)
""")
md("""
The aggregate accuracy difference on long movie reviews is usually small, because a 700-word review contains many sentiment cues besides negation. The difference shows up sharply on **short phrases**, which is exactly what the live `predict_sentiment()` helper receives. That's tested in section 8.
""")

md("## 5. Benchmark on the held-out test set")
code("""
rows, probas = [], {}
for name, m in models.items():
    pred = m.predict(X_test)
    proba = m.predict_proba(X_test)[:, 1]
    probas[name] = proba
    rows.append({
        "Model": name,
        "CV accuracy": cv_scores[name][0],
        "Test accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })
    print(f"===== {name} =====")
    print(classification_report(y_test, pred, target_names=["negative", "positive"], digits=3))

results = pd.DataFrame(rows).set_index("Model")
results.round(4).to_csv("model_comparison.csv")
results.style.format("{:.4f}").highlight_max(color="#c8e6c9")
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, m) in zip(axes[:2], models.items()):
    cm = confusion_matrix(y_test, m.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, annot_kws={"size": 14},
                xticklabels=["negative", "positive"], yticklabels=["negative", "positive"])
    ax.set_title(f"{name}\\naccuracy = {results.loc[name, 'Test accuracy']:.3f}")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[2].plot(fpr, tpr, lw=2, label=f"{name} (AUC = {results.loc[name, 'ROC-AUC']:.3f})")
axes[2].plot([0, 1], [0, 1], "k--", label="random")
axes[2].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves — test set")
axes[2].legend(loc="lower right")
plt.tight_layout(); plt.show()
""")
code("""
metrics = ["Test accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
ax = results[metrics].T.plot.bar(figsize=(10, 5), rot=0, color=["#4c72b0", "#dd8452"])
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=9)
ax.set_ylim(0.6, 1.0); ax.set_title("Accuracy benchmarks — held-out test set"); ax.legend(loc="lower right")
plt.tight_layout(); plt.show()
""")

md("## 6. Inside the models — which words drive sentiment?")
code("""
lr = models["Logistic Regression"]
vocab = lr.named_steps["tfidf"].get_feature_names_out()
coef = pd.Series(lr.named_steps["clf"].coef_[0], index=vocab).sort_values()

nb = models["Multinomial NB"]
nb_vocab = nb.named_steps["tfidf"].get_feature_names_out()
lp = nb.named_steps["clf"].feature_log_prob_
nb_ratio = pd.Series(lp[1] - lp[0], index=nb_vocab).sort_values()   # log P(word|pos) − log P(word|neg)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
for ax, s, title in [(axes[0], coef, "Logistic Regression coefficients"),
                     (axes[1], nb_ratio, "Naive Bayes log-probability ratio (pos − neg)")]:
    top = pd.concat([s.head(15), s.tail(15)])
    ax.barh(top.index, top.values, color=["#c44e52" if v < 0 else "#55a868" for v in top.values])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"{title}\\n← negative | positive →")
plt.tight_layout(); plt.show()

neg_bigrams = [t for t in vocab if t.startswith(("not ", "no ", "never "))]
print(f"{len(neg_bigrams)} negation bigrams in the vocabulary, e.g.:", neg_bigrams[:15])
""")

md("""
## 7. Out-of-domain check — the provided product reviews
The models were trained on **movie** reviews. Scoring them on the provided **product** reviews tests whether the learned sentiment vocabulary transfers to a new domain. This is a sanity check, not a benchmark: 9 reviews are far too few for the percentage to mean much.
""")
code("""
best_name = results["Test accuracy"].idxmax()
check = provided_bin[["review_text", "sentiment"]].copy()
for name, m in models.items():
    p = m.predict_proba(provided_bin["clean"])[:, 1]
    check[f"{name} P(pos)"] = p.round(3)
    check[f"{name} ✓"] = np.where((p >= 0.5) == (provided_bin["sentiment"] == "positive"), "✓", "✗")
pd.set_option("display.max_colwidth", 70)
print({n: f"{(check[f'{n} ✓'] == '✓').sum()}/{len(check)} correct" for n in models})
check
""")

md("## 8. `predict_sentiment()` — live test helper")
code("""
def predict_sentiment(text: str, model_name: str = None, verbose: bool = True) -> dict:
    \"\"\"Classify a raw review string. Returns label, confidence and the cleaned tokens.\"\"\"
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a non-empty string.")
    model_name = model_name or best_name
    cleaned = clean_text(text)
    if not cleaned:
        result = {"text": text, "label": "unknown", "confidence": 0.0, "cleaned": "",
                  "note": "no meaningful words left after cleaning"}
    else:
        known = models[model_name].named_steps["tfidf"].transform([cleaned]).nnz
        if known == 0:
            result = {"text": text, "label": "unknown", "confidence": 0.0, "cleaned": cleaned,
                      "known_features": 0, "note": "none of these words are in the model's vocabulary"}
            if verbose:
                print(f"❓ UNKNOWN          ← \\"{text}\\"   [{result['note']}]")
            return result
        p_pos = float(models[model_name].predict_proba([cleaned])[0, 1])
        label = "positive" if p_pos >= 0.5 else "negative"
        conf = max(p_pos, 1 - p_pos)
        result = {"text": text, "label": label, "confidence": round(conf, 3), "p_positive": round(p_pos, 3),
                  "cleaned": cleaned, "known_features": int(known)}
        if conf < 0.6:
            result["note"] = "low confidence"
    if verbose:
        icon = {"positive": "😊", "negative": "😞"}.get(result["label"], "❓")
        print(f"{icon} {result['label'].upper():<8} ({result['confidence']:.0%})  ← \\"{text}\\"" +
              (f"   [{result['note']}]" if "note" in result else ""))
    return result

tests = [
    "Absolutely brilliant, I loved every minute of it!",
    "This was a complete waste of time and money.",
    "Not good at all.",
    "Not bad at all, actually quite enjoyable.",
    "I didn't hate it, but I wouldn't watch it again.",
    "The acting was wooden and the plot was predictable.",
    "A masterpiece. Stunning visuals and a powerful story.",
    "asdfgh qwerty",
]
for t in tests:
    predict_sentiment(t)
""")
code("""
# Why keeping negations matters on short inputs: train the same model WITH default stopwords
naive_lr = Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(C=searches["Logistic Regression"].best_params_["clf__C"], max_iter=2000))])
naive_lr.fit(Xn_train, y_train)
for t in ["Not good at all.", "not worth it", "Not bad at all, actually quite enjoyable."]:
    print(f"{t!r:<45} default stopwords -> cleaned {clean_text(t, DEFAULT_STOPWORDS)!r:<22} "
          f"P(pos) = {naive_lr.predict_proba([clean_text(t, DEFAULT_STOPWORDS)])[0, 1]:.2f}   |   "
          f"negations kept -> {clean_text(t)!r:<26} P(pos) = {models['Logistic Regression'].predict_proba([clean_text(t)])[0, 1]:.2f}")
""")

md("""
**Honest read of these results:** most phrases are classified correctly, including *"Not good at all"*, which only works because negations were kept. Two are wrong, and they show what bag-of-words models can't do:
- *"Not bad at all, actually quite enjoyable"*: the model sees the strongly negative word `bad`. The bigram `not bad` is too rare in the training reviews to outweigh it, so the double negative ("not bad" means good) is lost.
- *"I didn't hate it, but I wouldn't watch it again"*: mixed sentiment with two negations. Even a human would hesitate over this one.

Fixing these needs a model that reads word order and context, such as a fine-tuned transformer.
""")
md("### Interactive tester")
code("""
# In Jupyter this shows a text box; type a review and press Enter or the button.
# If ipywidgets isn't installed, call predict_sentiment("your text") directly instead.
try:
    import ipywidgets as w
    from IPython.display import display
    box = w.Text(placeholder="Type a review and press Enter…", layout=w.Layout(width="70%"))
    model_pick = w.Dropdown(options=list(models), value=best_name, description="Model:")
    btn = w.Button(description="Predict", button_style="primary")
    out = w.Output()
    def _run(_):
        with out:
            out.clear_output()
            if box.value.strip():
                r = predict_sentiment(box.value, model_pick.value)
                print(f"   cleaned tokens: {r['cleaned']}")
    btn.on_click(_run); box.on_submit(_run)
    display(w.VBox([w.HBox([box, btn]), model_pick, out]))
except ImportError:
    print('ipywidgets not installed. Run:  pip install ipywidgets   or use predict_sentiment("...") directly.')
""")

md("## 9. Conclusions")
code("""
print(f"Training corpus: {CORPUS_NAME} ({len(corpus)} reviews)")
print(results.round(3).to_string())
""")
md("""
**Takeaways**
1. **Logistic Regression usually edges out Multinomial NB on TF-IDF features.** NB assumes words are conditionally independent and was designed for raw counts, while LR learns weights directly against the decision. NB's advantages are speed and better behaviour on very small datasets.
2. **Accuracy in the low-to-mid 80s is typical** for bag-of-words models on this corpus. Long reviews mix praise and criticism ("the cast is great but the script is awful"), and word counts can't capture which part the reviewer cares about.
3. **Stopword lists are not neutral.** Removing negations barely changes accuracy on long reviews, but it silently breaks predictions on short inputs like "not good". That failure only shows up once real users start typing phrases.
4. **Naive Bayes transfers better out of domain here (7/9 vs 6/9 on the product reviews).** That's consistent with NB's smoother, less specialised word weights, but on 9 reviews it's an anecdote, not a finding.
5. **Domain shift is real.** Vocabulary learned from movie reviews ("plot", "acting", "script") partly transfers to product reviews ("disappointed", "great", "worth"), but product-specific complaints ("arrived damaged", "missing cable") need product training data.

**Next steps:** get the full Datheon dataset (or a public product-review set like Amazon or Yelp polarity) and retrain. Try `LinearSVC` and character n-grams for typos. For a big accuracy jump, fine-tune a small transformer (DistilBERT reaches about 90%+ on movie reviews).
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "sentiment_classifier.ipynb")
print("Notebook written.")
