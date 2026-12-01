# NLP Sentiment Classification — TF-IDF + Naive Bayes / Logistic Regression
Datheon Internship — Project 4

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook sentiment_classifier.ipynb   # Kernel → Restart & Run All (~1 min)
```
First run downloads NLTK data (stopwords, wordnet, movie_reviews) — needs internet once.

## Data
The provided `sentiment_reviews.csv` has only 10 rows (1 neutral), too few to benchmark.
Models are trained/evaluated on the NLTK movie_reviews corpus (2,000 reviews, balanced).
Replace `sentiment_reviews.csv` with the full Datheon file (200+ rows) and the notebook uses it automatically.

## Results (held-out 20% test set, 400 reviews)
| Model | CV acc | Test acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Multinomial NB (α=0.5) | 0.839 | 0.818 | 0.819 | 0.815 | 0.817 | 0.915 |
| **Logistic Regression (C=30)** | **0.876** | **0.858** | **0.845** | **0.875** | **0.860** | **0.939** |

## Live testing
```python
predict_sentiment("Not worth the money at all")
```
or use the text-box widget at the end of the notebook.
