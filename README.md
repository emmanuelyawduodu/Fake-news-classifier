# 📰 Fake News Classifier
![Fake News Classifier app](assets/demo.png)

A Streamlit app that classifies the **writing style** of a news article as likely *Fake* or *Real*, shows **which words drove the score**, and documents the model's evidence and limits.

Built by [Emmanuel Duodu](https://github.com/emmanuelyawduodu).

<!-- Add a screenshot or GIF here once the app is running: ![demo](assets/demo.png) -->

## What makes it more than a notebook
- **Explainable:** every prediction highlights the words pushing the score toward fake (red) or real (green).
- **Leakage-aware:** the public dataset's real articles almost all start with a Reuters dateline, so a naive model hits about 99% by spotting the publisher. This project removes those source tags and reports **both** numbers side by side.
- **Honest evaluation:** stratified held-out test set, cross-validation, three models compared, confusion matrix.
- **Reproducible:** `train.py` rebuilds the model from the CSVs. Unit tests cover cleaning, training and explanation.

## Results

Run `python train.py` and paste the table it prints here (numbers depend on your run):

| Metric | Value |
|---|---|
| Best model | Logistic Regression |
| Test accuracy | 1.0000 |
| Test F1 (fake class) | 1.0000 |
| 5-fold CV F1 | 1.0000 +/- 0.0000 |
| Accuracy with source tags kept (leaky baseline) | 1.0000 |

## How it works
1. Combine `title + text`, drop duplicates and near-empty rows.
2. Clean text: lowercase, strip URLs/HTML, **remove publisher fingerprints** (datelines, "Reuters", "21st Century Wire", photo credits).
3. TF-IDF with unigrams and bigrams (100k features, sublinear tf).
4. Compare Logistic Regression, Linear SVM and Passive-Aggressive on a stratified 80/20 split; keep the best (preferring Logistic Regression when it is within 0.2 points, because it gives probabilities).
5. Explain predictions with per-word contributions (tf-idf value x model coefficient).

## Run it locally
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Command Prompt)
python -m pip install -r requirements-dev.txt

# 1) Download the Kaggle "Fake and Real News Dataset" and put Fake.csv and True.csv in data/
# 2) Train (about a few minutes)
python train.py

# 3) Run the app and the tests
python -m streamlit run streamlit_app.py
python -m pytest -q
```

## Deploy on Streamlit Community Cloud (free)
1. Train locally, then commit the `models/` folder (`pipeline.joblib`, `metrics.json`). Do **not** commit the CSVs.
2. Push the repo to GitHub, then create the app at [share.streamlit.io](https://share.streamlit.io) with `streamlit_app.py` as the main file.
3. Use the same scikit-learn version for training and deployment (the app warns if they differ).

If no model is committed, the app lets a visitor upload `Fake.csv` and `True.csv` and trains in the browser session.

## Limitations (read before trusting it)
- It judges **style, not truth**. A calm, well-written false story can score as real.
- Data is mostly US politics, 2016-2017. Other topics, countries and years are out of distribution.
- Labels come from the *source* of each article, not claim-by-claim verification.
- Short or non-English text is unreliable.

## Project structure
```
streamlit_app.py   Streamlit UI
core.py            cleaning, training, scoring, explanation
train.py           command-line training
tests/             pytest unit tests
models/            trained pipeline + metrics (commit after training)
data/              put Fake.csv and True.csv here (git-ignored)
```

## Dataset
*Fake and Real News Dataset* (Kaggle, from the ISOT research lab): `Fake.csv` and `True.csv`.
