"""Fake News Classifier - Streamlit app by Emmanuel Duodu.

Explainable NLP: rates the *writing style* of a news article, shows which words and sentences drove the
score, tests robustness to publisher tags, and scores whole CSV files. Not a fact-checker.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

import core
import features
import ui

GITHUB_URL = "https://github.com/emmanuelnanaduodu99/Fake-news-classifier"  # edit if your username differs
AUTHOR = "Emmanuel Duodu"
MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Fake News Classifier | " + AUTHOR, page_icon="📰", layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()

EXAMPLES = {
    "Wire-style report": (
        "CAPITAL CITY - The finance ministry said on Tuesday that the national budget deficit narrowed in the third "
        "quarter, citing higher tax receipts and lower spending, according to a statement. Officials said the figures "
        "are preliminary and will be revised once all regional data is submitted. Analysts had expected a wider gap. "
        "A spokesman declined to comment further, and the next update is due next month."),
    "Sensational post": (
        "BREAKING: You won't believe what they are hiding from you!!! The so-called experts keep lying to the public "
        "while the mainstream media stays silent. Sources close to the government say the truth about the economy has "
        "been censored. Share this before it gets deleted, because the elites are panicking right now. Wake up, people!"),
    "Too short to judge": "Big news today.",
}


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return core.load_artifacts(MODEL_DIR)


def set_text(key: str, text: str) -> None:
    st.session_state[key] = text


def fetch_into_article() -> None:
    url = st.session_state.get("url_input", "")
    try:
        title, text = features.fetch_article(url)
        st.session_state["article"] = (title + "\n\n" + text) if title else text
        st.session_state["fetch_msg"] = ("ok", f"Loaded: {title or url}")
    except ValueError as exc:
        st.session_state["fetch_msg"] = ("err", str(exc))


def verdict_text(v) -> tuple[str, str]:
    if v.uncertain:
        return "Uncertain", ui.AMBER
    return (f"Likely {v.label}", ui.RED if v.label == "Fake" else ui.GREEN)


def analyse(text: str, source: str) -> dict:
    v = core.score(pipe, text)
    res = {"text": text, "verdict": v, "ex": core.explain(pipe, text, top_k=10),
           "sentences": features.score_sentences(pipe, text), "signals": features.style_signals(text),
           "source": source, "time": datetime.now().strftime("%H:%M:%S")}
    hist = st.session_state.setdefault("history", [])
    hist.insert(0, {"time": res["time"], "source": source, "verdict": verdict_text(v)[0],
                    "fake_style_score": round(v.prob_fake, 3), "words": v.n_words})
    del hist[25:]
    return res


def report_dict(res: dict) -> dict:
    v = res["verdict"]
    return {"verdict": verdict_text(v)[0], "fake_style_score": round(v.prob_fake, 4), "words": v.n_words,
            "model": metrics["best_model"], "style_signals": res["signals"],
            "words_toward_fake": res["ex"]["toward_fake"], "words_toward_real": res["ex"]["toward_real"],
            "sentences": [{"text": s, "fake_style_score": round(p, 4)} for s, p in res["sentences"]],
            "disclaimer": "Rates writing style only; it does not check facts."}


# --------------------------------------------------------------------------- hero + sidebar
ui.hero(["Paste an article. See what the model sees.",
         "Word-level and sentence-level explanations.",
         "Trained with the publisher-tag shortcut removed.",
         "Judges writing style, not truth."])

with st.sidebar:
    st.markdown("### 📰 Fake News Classifier")
    st.caption("Explainable NLP with TF-IDF and a linear model. Rates writing style. It does not fact-check.")
    st.markdown(f"[Source code on GitHub]({GITHUB_URL})")
    st.markdown("**Session history**")
    if st.session_state.get("history"):
        ui.table(pd.DataFrame(st.session_state["history"]).head(8))
        if st.button("Clear history"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.caption("Your analyses appear here.")

# --------------------------------------------------------------------------- model or fallback trainer
loaded = get_model() or st.session_state.get("trained")
if loaded is None:
    ui.card("No trained model found",
            "Run <code>python train.py</code> locally and commit the <code>models/</code> folder, "
            "or train here by uploading the two Kaggle CSV files.")
    up_fake = st.file_uploader("Fake.csv", type="csv")
    up_true = st.file_uploader("True.csv", type="csv")
    if st.button("Train model", disabled=not (up_fake and up_true), type="primary"):
        with st.status("Training...", expanded=True) as status:
            data = core.build_dataset(pd.read_csv(up_fake), pd.read_csv(up_true))
            pipe_new, metrics_new = core.train_and_evaluate(data, cv=0, progress=st.write)
            st.session_state["trained"] = (pipe_new, metrics_new, "")
            status.update(label="Done", state="complete")
        st.rerun()
    st.stop()

pipe, metrics, warning = loaded
if warning:
    st.warning(warning)

tab_run, tab_cmp, tab_batch, tab_model, tab_how, tab_limits = st.tabs(
    ["🔍 Analyze", "⚖️ Compare", "📦 Batch", "📊 Model & evidence", "🧠 How it works", "⚠️ Limits"])

# --------------------------------------------------------------------------- analyze
with tab_run:
    mode = st.radio("Input", ["Paste text", "From a web address"], horizontal=True, label_visibility="collapsed")
    if mode == "From a web address":
        c_url, c_btn = st.columns([5, 1])
        c_url.text_input("Article URL", key="url_input", placeholder="https://example.com/news/article",
                         label_visibility="collapsed")
        with c_btn:
            ui.button("Fetch article", on_click=fetch_into_article, key="fetch_btn")
        msg = st.session_state.get("fetch_msg")
        if msg:
            (st.success if msg[0] == "ok" else st.error)(msg[1])
    else:
        st.caption("Try an example:")
        cols = st.columns(len(EXAMPLES))
        for i, (name, text) in enumerate(EXAMPLES.items()):
            with cols[i]:
                ui.button(name, on_click=set_text, args=("article", text), key=f"ex{i}")

    article = st.text_area("Article text", key="article", height=210, label_visibility="collapsed",
                           placeholder="Paste the news article here (headline plus body works best)...")
    if st.button("Analyze article", type="primary", disabled=not article.strip()):
        st.session_state["result"] = analyse(article, "URL" if mode == "From a web address" else "Pasted text")

    res = st.session_state.get("result")
    if res:
        v, sig = res["verdict"], res["signals"]
        label, colour = verdict_text(v)
        left, right = st.columns([1, 1.6])
        with left:
            ui.gauge(v.prob_fake, label)
        with right:
            sc = res["sentences"]
            fake_sent = sum(1 for _, p in sc if p >= 0.5)
            top_f = ", ".join(f"<b>{t}</b>" for t, _ in res["ex"]["toward_fake"][:3]) or "none"
            top_r = ", ".join(f"<b>{t}</b>" for t, _ in res["ex"]["toward_real"][:3]) or "none"
            pills = "".join(f'<span class="pill">{x}</span>' for x in [
                f"{v.n_words} words", f"{sig['sentences']} sentences", f"{sig['attribution_cues']} attribution cues"])
            if v.n_words < 40:
                pills += '<span class="pill warn">very short text: unreliable</span>'
            ui.card("Result", f'<div class="verdict" style="color:{colour}">{label}</div>{pills}'
                    f'<p class="muted" style="margin-top:10px">Words pushing toward fake: {top_f}.<br>'
                    f'Words pushing toward real: {top_r}.<br>'
                    f'{fake_sent} of {len(sc)} sentences read fake-style on their own.</p>'
                    '<p class="muted">This rates writing style only. It cannot confirm that claims are true.</p>')

        ui.card("X-ray view: words that shaped the score",
                '<div class="muted" style="margin-bottom:8px"><span style="color:#ff5d7a">■ fake-style</span> &nbsp; '
                '<span style="color:#2ee59d">■ real-style</span> &nbsp; darker = stronger</div>'
                f'<div class="xray">{core.highlight_html(res["text"], res["ex"]["all"])}</div>')

        if res["sentences"]:
            ui.card("Sentence heat strip", '<div class="muted">Each block is one sentence. Hover to read it and see its score.</div>'
                    + ui.sentence_strip_html(res["sentences"]))
            with st.expander("Read sentence by sentence"):
                st.markdown(ui.sentence_list_html(res["sentences"]), unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            ui.card("Pushing toward Fake", ui.bars_html(res["ex"]["toward_fake"], ui.RED))
        with c2:
            ui.card("Pushing toward Real", ui.bars_html(res["ex"]["toward_real"], ui.GREEN))

        m = "".join([
            ui.meter_html("Sensationalism index", f"{sig['sensational_index']}/100", sig["sensational_index"], ui.AMBER),
            ui.meter_html("Exclamation marks", f"{sig['exclamations']}", min(sig["exclaim_per_100"] * 20, 100), ui.VIOLET),
            ui.meter_html("ALL-CAPS words", f"{sig['caps_pct']}%", min(sig["caps_pct"] * 10, 100), ui.VIOLET),
            ui.meter_html("Avg sentence length", f"{sig['avg_sentence_words']} w", min(sig["avg_sentence_words"] * 3, 100), ui.CYAN),
            ui.meter_html("Attribution cues", f"{sig['attribution_cues']}", min(sig["attribution_cues"] * 15, 100), ui.GREEN)])
        hits = "".join(f'<span class="pill warn">{h}</span>' for h in sig["clickbait_hits"]) or '<span class="muted">none found</span>'
        ui.card("Writing-style signals (rule-based, not machine learning)",
                m + f'<div style="margin-top:8px"><span class="muted">Clickbait phrases:</span> {hits}</div>')

        with st.expander("Robustness test: does a publisher tag fool the model?"):
            t = features.publisher_tag_test(pipe, res["text"])
            st.write("The model was trained with source tags removed. We add a fake wire dateline to the start of "
                     "your text and score it again. A model that reads style should barely move.")
            a, b, c = st.columns(3)
            a.metric("Without tag", f"{t['without_tag']:.0%}")
            b.metric("With dateline added", f"{t['with_tag']:.0%}")
            c.metric("Change", f"{t['delta'] * 100:+.1f} pts")

        rep = report_dict(res)
        d1, d2 = st.columns(2)
        d1.download_button("Download report (JSON)", json.dumps(rep, indent=2), "fake_news_report.json", "application/json")
        d2.download_button("Download sentence scores (CSV)",
                           pd.DataFrame(rep["sentences"]).to_csv(index=False), "sentence_scores.csv", "text/csv")

# --------------------------------------------------------------------------- compare
with tab_cmp:
    st.caption("Score two articles side by side.")
    ca, cb = st.columns(2)
    ca.text_area("Article A", key="cmp_a", height=170, placeholder="Paste article A...")
    cb.text_area("Article B", key="cmp_b", height=170, placeholder="Paste article B...")
    qa, qb = st.columns(2)
    with qa:
        ui.button("Load sensational example into A", on_click=set_text, args=("cmp_a", EXAMPLES["Sensational post"]), key="qa")
    with qb:
        ui.button("Load wire-style example into B", on_click=set_text, args=("cmp_b", EXAMPLES["Wire-style report"]), key="qb")
    a_txt, b_txt = st.session_state.get("cmp_a", ""), st.session_state.get("cmp_b", "")
    if st.button("Compare", type="primary", disabled=not (a_txt.strip() and b_txt.strip())):
        va, vb = core.score(pipe, a_txt), core.score(pipe, b_txt)
        g1, g2 = st.columns(2)
        with g1:
            ui.gauge(va.prob_fake, "A: " + verdict_text(va)[0])
        with g2:
            ui.gauge(vb.prob_fake, "B: " + verdict_text(vb)[0])
        diff = (va.prob_fake - vb.prob_fake) * 100
        who = "A" if diff > 0 else "B"
        st.info(f"Article {who} reads more fake-style, by {abs(diff):.0f} percentage points.")
        ea, eb = core.explain(pipe, a_txt, 6), core.explain(pipe, b_txt, 6)
        h1, h2 = st.columns(2)
        with h1:
            ui.card("A: top fake-style words", ui.bars_html(ea["toward_fake"], ui.RED))
        with h2:
            ui.card("B: top fake-style words", ui.bars_html(eb["toward_fake"], ui.RED))

# --------------------------------------------------------------------------- batch
with tab_batch:
    st.caption("Upload a CSV with one article per row. Up to 5,000 rows are scored.")
    up = st.file_uploader("CSV file", type="csv", key="batch_file")
    sample_clicked = st.button("Use a 3-row sample instead")
    df_in = None
    if sample_clicked:
        st.session_state["batch_df"] = pd.DataFrame({"text": list(EXAMPLES.values())})
    if up is not None:
        try:
            st.session_state["batch_df"] = pd.read_csv(up)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read that file: {exc}")
    df_in = st.session_state.get("batch_df")
    if df_in is not None and len(df_in.columns):
        text_cols = [c for c in df_in.columns if df_in[c].dtype == object] or list(df_in.columns)
        default = text_cols.index("text") if "text" in text_cols else 0
        col = st.selectbox("Column that contains the article text", text_cols, index=default)
        if st.button("Score file", type="primary"):
            st.session_state["batch_out"] = features.batch_score(pipe, df_in, col)
    out = st.session_state.get("batch_out")
    if out is not None:
        n = len(out)
        fk = (out["verdict"] == "Likely Fake").mean()
        un = (out["verdict"] == "Uncertain").mean()
        a, b, c = st.columns(3)
        a.metric("Articles scored", f"{n:,}")
        b.metric("Likely fake-style", f"{fk:.0%}")
        c.metric("Uncertain", f"{un:.0%}")
        hist = features.histogram(out["fake_style_score"])
        ui.card("Distribution of fake-style scores", ui.bars_html([(k, v) for k, v in hist], ui.VIOLET, fmt="{:,.0f}"))
        ui.table(out.head(200))
        st.download_button("Download scored CSV", out.to_csv(index=False), "scored_articles.csv", "text/csv")

# --------------------------------------------------------------------------- model evidence
with tab_model:
    t = metrics["test"]
    st.markdown(f"#### Best model: <span class='grad'>{metrics['best_model']}</span>", unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("Accuracy", f"{t['accuracy']:.2%}")
    b.metric("Precision (fake)", f"{t['precision']:.2%}")
    c.metric("Recall (fake)", f"{t['recall']:.2%}")
    d.metric("F1 (fake)", f"{t['f1']:.2%}")
    cv = metrics.get("cross_validation")
    st.caption(f"Held-out test set: {metrics['n_test']:,} of {metrics['n_total']:,} articles (stratified split, seed {metrics['seed']})."
               + (f" {cv['folds']}-fold CV F1: {cv['f1_mean']:.3f} ± {cv['f1_std']:.3f}." if cv else ""))

    lk = metrics["leakage_experiment"]
    ui.card("Data-leakage check: the finding behind this project",
            '<p class="muted">Almost every real article in this dataset starts with a Reuters dateline. A model that keeps that tag '
            'can look near-perfect without reading the story. Same model, trained both ways:</p>'
            + ui.meter_html("Tags kept", f"{lk['naive_accuracy']:.2%}", lk["naive_accuracy"] * 100, ui.AMBER)
            + ui.meter_html("Tags removed", f"{lk['cleaned_accuracy']:.2%}", lk["cleaned_accuracy"] * 100, ui.GREEN)
            + '<p class="muted">This app uses the cleaned version, so its headline numbers are lower but more honest.</p>')

    m1, m2 = st.columns([1, 1.2])
    with m1:
        ui.card("Confusion matrix (test set)", ui.confusion_html(metrics["confusion_matrix"]))
    with m2:
        st.markdown("**Model comparison**")
        ui.table(pd.DataFrame(metrics["comparison"])[["model", "accuracy", "precision", "recall", "f1", "train_seconds"]])
    f1c, f2c = st.columns(2)
    with f1c:
        ui.card("Most fake-style terms overall", ui.bars_html(metrics["top_features"]["fake"][:12], ui.RED, fmt="{:+.2f}"))
    with f2c:
        ui.card("Most real-style terms overall", ui.bars_html(metrics["top_features"]["real"][:12], ui.GREEN, fmt="{:+.2f}"))
    st.caption(f"Trained {metrics['trained_at']} with scikit-learn {metrics['sklearn_version']}.")

# --------------------------------------------------------------------------- how it works
with tab_how:
    ui.card("From text to verdict", ui.steps_html([
        ("Clean the text", "Lowercase, remove links and HTML, and strip publisher fingerprints such as datelines and photo credits."),
        ("Turn words into numbers", "TF-IDF with single words and word pairs gives every article a weighted vector of up to 100,000 features."),
        ("Score with a linear model", "A linear classifier multiplies each word's weight by its importance to give a fake-style score."),
        ("Explain the score", "Each word's contribution is its TF-IDF value times the model weight, so the explanation is exact, not approximate."),
        ("Check the shortcuts", "Sentence scoring, the publisher-tag test and the leakage experiment show whether the model is reading style or cheating."),
    ]))
    ui.card("Why the leakage fix matters",
            '<p class="muted">The first version of this project scored 99.5% by learning that "Reuters" means real. '
            'Adding or removing that one tag flipped its answers. Removing source fingerprints before training gives a lower but '
            'defensible number, and the Robustness test on the Analyze tab lets you check it yourself.</p>')

# --------------------------------------------------------------------------- limits
with tab_limits:
    ui.card("What this model does",
            "It recognises writing style that resembles the fake or real articles it was trained on.")
    ui.card("What it does not do",
            "It does not check facts, sources, images or claims. A false story written in a calm news style can score as "
            "<i>real</i>, and a true story written in an emotional style can score as <i>fake</i>.")
    ui.card("Known limits", "<ul><li>Training data covers mostly US politics from 2016-2017. Other topics, countries and years are out of distribution.</li>"
            "<li>Labels reflect the <i>source</i> of each article, not a claim-by-claim verdict.</li>"
            "<li>Source fingerprints were removed, but other hidden shortcuts may remain.</li>"
            "<li>Short texts and non-English text are unreliable.</li>"
            "<li>The style signals are simple rules, shown for context. They are not part of the model.</li></ul>")
    st.caption("Use it as a teaching demo of text classification and explainability, not as a truth detector.")

st.markdown(f'<div class="foot">Built by {AUTHOR} &nbsp;|&nbsp; <a href="{GITHUB_URL}" style="color:#22d3ee">Source on GitHub</a></div>',
            unsafe_allow_html=True)
