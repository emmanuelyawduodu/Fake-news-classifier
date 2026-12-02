"""Core logic for the Fake News Detector: cleaning, training, scoring, explanation.

Kept separate from the Streamlit UI so it can be tested and reused from the command line.
"""
from __future__ import annotations

import html
import json
import platform
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABELS = {0: "Real", 1: "Fake"}

# --------------------------------------------------------------------------- cleaning
# In the public "Fake and Real News" dataset almost every real article starts with a
# Reuters dateline such as "WASHINGTON (Reuters) - ...". A model that sees that tag can
# score ~99% without reading the content. These patterns remove such source fingerprints.
_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z0-9 .,'/\-]{0,60}\((?:Reuters|REUTERS)\)\s*[-\u2013\u2014]?\s*")
_SOURCE_TAGS = [
    r"\(?reuters\)?",
    r"21st century wire(?: says)?",
    r"21wire",
    r"featured image(?: via)?",
    r"getty images?",
    r"image via",
    r"photo by [^.]{0,60}",
    r"screenshot",
]
_SOURCE_RE = re.compile("|".join(_SOURCE_TAGS))
_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<.*?>")
_NON_WORD = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str, remove_source_tags: bool = True) -> str:
    """Normalise text for the model. With remove_source_tags=False it mimics the naive pipeline."""
    text = str(text or "")
    if remove_source_tags:
        text = _DATELINE.sub("", text)
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    if remove_source_tags:
        text = _SOURCE_RE.sub(" ", text)
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


# --------------------------------------------------------------------------- data
def build_dataset(fake_df: pd.DataFrame, true_df: pd.DataFrame) -> pd.DataFrame:
    """Combine the two CSVs into one frame with columns text, label (1 = fake)."""
    frames = []
    for df, label in ((true_df, 0), (fake_df, 1)):
        title = df["title"].fillna("") if "title" in df else ""
        body = df["text"].fillna("") if "text" in df else ""
        frames.append(pd.DataFrame({"text": (title + ". " + body).str.strip(), "label": label}))
    data = pd.concat(frames, ignore_index=True)
    data = data[data["text"].str.len() > 0].drop_duplicates(subset="text")
    return data.reset_index(drop=True)


def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7, min_df=3, ngram_range=(1, 2),
                                  max_features=100_000, sublinear_tf=True, dtype=np.float32)),
        ("clf", clf),
    ])


def candidates():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=4.0),
        "Linear SVM": LinearSVC(C=1.0),
        "Passive Aggressive": PassiveAggressiveClassifier(max_iter=100, random_state=42),
    }


# --------------------------------------------------------------------------- training
def _scores(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "precision": float(p),
            "recall": float(r), "f1": float(f)}


def top_features(pipe: Pipeline, k: int = 20) -> dict:
    names = pipe.named_steps["tfidf"].get_feature_names_out()
    coef = pipe.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    return {"real": [(str(names[i]), float(coef[i])) for i in order[:k]],
            "fake": [(str(names[i]), float(coef[i])) for i in order[::-1][:k]]}


def train_and_evaluate(data: pd.DataFrame, seed: int = 42, cv: int = 5, progress=None):
    """Train candidate models and return (best_pipeline, metrics dict).

    Also runs a leakage experiment: the same model trained with and without the source tags.
    """
    say = progress or (lambda msg: None)
    y_all = data["label"].to_numpy()

    say("Experiment 1: naive cleaning (source tags kept)...")
    naive = data["text"].map(lambda t: clean_text(t, remove_source_tags=False))
    Xtr, Xte, ytr, yte = train_test_split(naive, y_all, test_size=0.2, random_state=seed, stratify=y_all)
    naive_pipe = make_pipeline(LogisticRegression(max_iter=1000, C=4.0)).fit(Xtr, ytr)
    leaky = _scores(yte, naive_pipe.predict(Xte))

    say("Experiment 2: cleaning source tags, comparing models...")
    cleaned = data["text"].map(clean_text)
    keep = cleaned.str.len() >= 30
    cleaned, y = cleaned[keep], y_all[keep.to_numpy()]
    Xtr, Xte, ytr, yte = train_test_split(cleaned, y, test_size=0.2, random_state=seed, stratify=y)

    table, fitted = [], {}
    for name, clf in candidates().items():
        say(f"Training {name}...")
        t0 = time.time()
        pipe = make_pipeline(clf).fit(Xtr, ytr)
        s = _scores(yte, pipe.predict(Xte))
        s.update(model=name, train_seconds=round(time.time() - t0, 1))
        table.append(s)
        fitted[name] = pipe
    best_name = max(table, key=lambda r: r["f1"])["model"]
    lr_row = next(r for r in table if r["model"] == "Logistic Regression")
    if max(r["f1"] for r in table) - lr_row["f1"] < 0.002:  # prefer the model that gives probabilities
        best_name = "Logistic Regression"
    best = fitted[best_name]

    cv_result = None
    if cv and cv >= 2:
        say(f"{cv}-fold cross-validation for {best_name}...")
        scores = cross_val_score(make_pipeline(candidates()[best_name]), Xtr, ytr, scoring="f1",
                                 cv=StratifiedKFold(cv, shuffle=True, random_state=seed), n_jobs=1)
        cv_result = {"folds": cv, "f1_mean": float(scores.mean()), "f1_std": float(scores.std())}

    pred = best.predict(Xte)
    cm = confusion_matrix(yte, pred, labels=[0, 1]).tolist()
    metrics = {
        "best_model": best_name,
        "test": _scores(yte, pred),
        "confusion_matrix": cm,
        "comparison": table,
        "cross_validation": cv_result,
        "leakage_experiment": {"naive_accuracy": leaky["accuracy"], "naive_f1": leaky["f1"],
                               "cleaned_accuracy": _scores(yte, pred)["accuracy"],
                               "cleaned_f1": _scores(yte, pred)["f1"]},
        "top_features": top_features(best),
        "n_total": int(len(data)), "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "class_balance": {"real": int((y == 0).sum()), "fake": int((y == 1).sum())},
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "seed": seed,
    }
    return best, metrics


# --------------------------------------------------------------------------- persistence
def save_artifacts(pipe: Pipeline, metrics: dict, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out / "pipeline.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def load_artifacts(model_dir):
    """Return (pipeline, metrics, warning) or None when no model has been trained yet."""
    d = Path(model_dir)
    if not (d / "pipeline.joblib").exists() or not (d / "metrics.json").exists():
        return None
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    warning = ""
    if metrics.get("sklearn_version") != sklearn.__version__:
        warning = (f"Model was trained with scikit-learn {metrics.get('sklearn_version')} but this environment "
                   f"has {sklearn.__version__}. Retrain with train.py if results look wrong.")
    return joblib.load(d / "pipeline.joblib"), metrics, warning


# --------------------------------------------------------------------------- inference
@dataclass
class Verdict:
    prob_fake: float
    label: str
    uncertain: bool
    n_words: int
    calibrated: bool


def score(pipe: Pipeline, raw_text: str, band: float = 0.15) -> Verdict:
    cleaned = clean_text(raw_text)
    X = pipe.named_steps["tfidf"].transform([cleaned])
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        p, calibrated = float(clf.predict_proba(X)[0][1]), True
    else:
        p, calibrated = float(1 / (1 + np.exp(-clf.decision_function(X)[0]))), False
    return Verdict(prob_fake=p, label=LABELS[int(p >= 0.5)], uncertain=abs(p - 0.5) < band,
                   n_words=len(raw_text.split()), calibrated=calibrated)


def explain(pipe: Pipeline, raw_text: str, top_k: int = 8) -> dict:
    """Which terms pushed the score toward Fake (positive) or Real (negative)."""
    cleaned = clean_text(raw_text)
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    X = vec.transform([cleaned]).tocoo()
    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    contrib = {str(names[j]): float(v * coef[j]) for j, v in zip(X.col, X.data)}
    ordered = sorted(contrib.items(), key=lambda kv: kv[1])
    return {"toward_real": [kv for kv in ordered if kv[1] < 0][:top_k],
            "toward_fake": [kv for kv in ordered[::-1] if kv[1] > 0][:top_k],
            "all": contrib}


def highlight_html(raw_text: str, contrib: dict) -> str:
    """Return the text as HTML with words shaded red (toward Fake) or green (toward Real)."""
    if not contrib:
        return html.escape(raw_text)
    biggest = max(abs(v) for v in contrib.values()) or 1.0
    parts = []
    for tok in re.findall(r"[A-Za-z]+|[^A-Za-z]+", raw_text):
        v = contrib.get(tok.lower())
        if v:
            a = 0.15 + 0.6 * min(1.0, abs(v) / biggest)
            colour = f"rgba(255,93,93,{a:.2f})" if v > 0 else f"rgba(51,200,120,{a:.2f})"
            parts.append(f'<mark style="background:{colour};color:inherit;padding:0 2px;border-radius:3px">'
                         f"{html.escape(tok)}</mark>")
        else:
            parts.append(html.escape(tok))
    return "".join(parts).replace("\n", "<br>")
