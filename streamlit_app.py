"""Fake News Classifier - Streamlit app by Emmanuel Duodu.

Classifies the *writing style* of a news article as likely Fake or Real with a TF-IDF + linear model,
shows which words drove the score, and documents the model's evidence and limits honestly.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Fake News Detector | Emmanuel Duodu", page_icon="📰", layout="wide")
MODEL_DIR = Path(__file__).parent / "models"

EXAMPLES = {
    "Wire-style report": (
        "CAPITAL CITY - The finance ministry said on Tuesday that the national budget deficit narrowed in the third "
        "quarter, citing higher tax receipts and lower spending, according to a statement. Officials said the figures "
        "are preliminary and will be revised once all regional data is submitted. Analysts had expected a wider gap."),
    "Sensational post": (
        "You won't BELIEVE what they are hiding from you!!! The so-called experts keep lying to the public while the "
        "mainstream media stays silent. Share this before they delete it, because the truth about what is happening "
        "is being censored right now and nobody wants you to see it."),
    "Too short to judge": "Big news today.",
}


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return core.load_artifacts(MODEL_DIR)


def pick_example(text):
    st.session_state["article"] = text


# --------------------------------------------------------------------------- header / sidebar
st.title("📰 Fake News Detector")
st.caption("Machine learning on article **writing style**, with word-level explanations. "
           "By [Emmanuel Duodu](https://github.com/emmanuelyawduodu)")

with st.sidebar:
    st.header("About")
    st.write("TF-IDF word and bigram features with a linear classifier, trained on the public "
             "*Fake and Real News* dataset. It flags style patterns. It does **not** fact-check claims.")
    st.markdown("[Source code on GitHub](https://github.com/emmanuelyawduodu)")

loaded = get_model()
if loaded is None and "trained" in st.session_state:
    loaded = st.session_state["trained"]

if loaded is None:
    st.warning("No trained model found in `models/`. Train one now from the two CSV files "
               "(or run `python train.py` locally and commit the `models/` folder).")
    up_fake = st.file_uploader("Fake.csv", type="csv")
    up_true = st.file_uploader("True.csv", type="csv")
    if st.button("Train model", disabled=not (up_fake and up_true), type="primary"):
        with st.status("Training...", expanded=True) as status:
            data = core.build_dataset(pd.read_csv(up_fake), pd.read_csv(up_true))
            pipe, metrics = core.train_and_evaluate(data, cv=0, progress=st.write)
            st.session_state["trained"] = (pipe, metrics, "")
            status.update(label="Done", state="complete")
        st.rerun()
    st.stop()

pipe, metrics, warning = loaded
if warning:
    st.warning(warning)

tab_run, tab_model, tab_limits = st.tabs(["🔍 Analyze", "📊 Model & evidence", "⚠️ Limits"])

# --------------------------------------------------------------------------- analyze
with tab_run:
    st.write("Paste an article (headline plus body works best), or try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, text) in zip(cols, EXAMPLES.items()):
        col.button(name, on_click=pick_example, args=(text,), use_container_width=True)
    article = st.text_area("Article text", key="article", height=220,
                           placeholder="Paste the news article here...")
    go = st.button("Analyze", type="primary", disabled=not article.strip())

    if go and article.strip():
        v = core.score(pipe, article)
        ex = core.explain(pipe, article)
        left, right = st.columns([1, 2])
        with left:
            if v.uncertain:
                st.metric("Verdict", "Uncertain", help="The score is close to 50%.")
            else:
                st.metric("Verdict", f"Likely {v.label}")
            st.progress(v.prob_fake, text=f"Fake-style score: {v.prob_fake:.0%}")
            if not v.calibrated:
                st.caption("Score is a rescaled margin, not a calibrated probability.")
            if v.n_words < 40:
                st.warning("Very short text. Results on short inputs are unreliable.")
        with right:
            st.markdown("**Words that shaped the score** "
                        "(<span style='color:#ff5d5d'>red = fake-style</span>, "
                        "<span style='color:#33c878'>green = real-style</span>)", unsafe_allow_html=True)
            st.markdown(core.highlight_html(article, ex["all"]), unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.subheader("Pushing toward Fake")
        c1.dataframe(pd.DataFrame(ex["toward_fake"], columns=["term", "contribution"]),
                     hide_index=True, use_container_width=True)
        c2.subheader("Pushing toward Real")
        c2.dataframe(pd.DataFrame(ex["toward_real"], columns=["term", "contribution"]),
                     hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- model evidence
with tab_model:
    t = metrics["test"]
    st.subheader(f"Best model: {metrics['best_model']}")
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{t['accuracy']:.2%}")
    b.metric("Precision (fake)", f"{t['precision']:.2%}")
    c.metric("Recall (fake)", f"{t['recall']:.2%}")
    d.metric("F1 (fake)", f"{t['f1']:.2%}")
    cv = metrics.get("cross_validation")
    st.caption(f"Held-out test set: {metrics['n_test']:,} articles of {metrics['n_total']:,} "
               f"(stratified split, seed {metrics['seed']})."
               + (f" {cv['folds']}-fold CV F1 on the training split: {cv['f1_mean']:.3f} ± {cv['f1_std']:.3f}." if cv else ""))

    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(metrics["comparison"])[["model", "accuracy", "precision", "recall", "f1", "train_seconds"]],
                 hide_index=True, use_container_width=True)

    st.subheader("Confusion matrix (test set)")
    cm = pd.DataFrame(metrics["confusion_matrix"], index=["Actually real", "Actually fake"],
                      columns=["Predicted real", "Predicted fake"])
    st.dataframe(cm, use_container_width=True)

    st.subheader("Data-leakage check")
    lk = metrics["leakage_experiment"]
    st.write("In this dataset almost every real article begins with a Reuters dateline. A model that keeps that "
             "tag can look near-perfect without reading the story. The same model, trained both ways:")
    st.bar_chart(pd.DataFrame({"accuracy": [lk["naive_accuracy"], lk["cleaned_accuracy"]]},
                              index=["Source tags kept", "Source tags removed"]))
    st.caption("This app uses the cleaned version, so its headline numbers are lower but more honest.")

    st.subheader("Most influential terms overall")
    f1c, f2c = st.columns(2)
    f1c.write("**Fake-style**")
    f1c.dataframe(pd.DataFrame(metrics["top_features"]["fake"], columns=["term", "weight"]).head(15),
                  hide_index=True, use_container_width=True)
    f2c.write("**Real-style**")
    f2c.dataframe(pd.DataFrame(metrics["top_features"]["real"], columns=["term", "weight"]).head(15),
                  hide_index=True, use_container_width=True)
    st.caption(f"Trained {metrics['trained_at']} with scikit-learn {metrics['sklearn_version']}.")

# --------------------------------------------------------------------------- limits
with tab_limits:
    st.markdown("""
**What this model does:** it recognises writing style that resembles the fake or real articles it was trained on.

**What it does not do:** check facts, sources, images or claims. A false story written in a calm news style can
score as *real*, and a true story written in an emotional style can score as *fake*.

**Known limits**
- Training data covers mostly US politics from 2016-2017. Other topics, countries and years are out of distribution.
- Labels reflect the *source* (a wire service versus flagged sites), not a claim-by-claim verdict.
- Source fingerprints (datelines, site names) were removed, but other hidden shortcuts may remain.
- Short texts and non-English text are unreliable.

**Use it as** a teaching demo of text classification and explainability, not as a truth detector.
""")
