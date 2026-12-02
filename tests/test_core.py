import random

import pandas as pd

import core


def synthetic(n=300, seed=1):
    rnd = random.Random(seed)
    real_w = "ministry statement quarter budget officials report analysts forecast committee policy agreement election data".split()
    fake_w = "shocking hiding lying censored exposed secret truth media outrage unbelievable cover banned share".split()
    cities = ["WASHINGTON", "LONDON", "NEW YORK"]
    real = [f"{rnd.choice(cities)} (Reuters) - " + " ".join(rnd.choices(real_w, k=40)) for _ in range(n)]
    fake = [" ".join(rnd.choices(fake_w, k=40)) for _ in range(n)]
    mk = lambda xs: pd.DataFrame({"title": ["headline"] * len(xs), "text": xs})
    return core.build_dataset(mk(fake), mk(real))


def test_clean_text_removes_dateline_and_tags():
    out = core.clean_text("WASHINGTON (Reuters) - The Senate voted. Featured image via Getty Images https://x.co")
    assert "reuters" not in out and "getty" not in out and "http" not in out
    assert out.startswith("the senate voted")


def test_naive_cleaning_keeps_tag():
    assert "reuters" in core.clean_text("LONDON (Reuters) - Stocks rose.", remove_source_tags=False)


def test_train_score_explain_roundtrip(tmp_path):
    data = synthetic()
    pipe, metrics = core.train_and_evaluate(data, cv=2)
    assert metrics["test"]["accuracy"] > 0.9
    assert 0.0 <= metrics["leakage_experiment"]["naive_accuracy"] <= 1.0
    core.save_artifacts(pipe, metrics, tmp_path)
    pipe2, m2, warn = core.load_artifacts(tmp_path)
    v = core.score(pipe2, "shocking secret truth the media is hiding and lying about, share before it is banned " * 2)
    assert v.label == "Fake" and 0 <= v.prob_fake <= 1
    ex = core.explain(pipe2, "shocking secret truth media")
    assert ex["toward_fake"] and not ex["toward_real"][:0]
    assert "<mark" in core.highlight_html("shocking secret truth", ex["all"])


def test_load_artifacts_missing(tmp_path):
    assert core.load_artifacts(tmp_path) is None
