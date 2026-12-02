import random

import pandas as pd
import pytest

import core
import features


@pytest.fixture(scope="module")
def pipe():
    rnd = random.Random(1)
    real_w = "ministry statement quarter budget officials report analysts forecast committee policy agreement said".split()
    fake_w = "shocking hiding lying censored exposed secret truth media outrage unbelievable cover banned share".split()
    X = [" ".join(rnd.choices(real_w, k=40)) for _ in range(200)] + [" ".join(rnd.choices(fake_w, k=40)) for _ in range(200)]
    y = [0] * 200 + [1] * 200
    from sklearn.linear_model import LogisticRegression
    return core.make_pipeline(LogisticRegression(max_iter=500)).fit(X, y)


def test_split_sentences_filters_short():
    out = features.split_sentences("Hi there. This sentence has enough words to count. Ok.")
    assert out == ["This sentence has enough words to count."]


def test_style_signals_sensational_vs_calm():
    loud = features.style_signals("BREAKING!!! You won't believe this SHOCKING secret!!! Share this now!!! " * 3)
    calm = features.style_signals("The ministry said on Tuesday that the deficit narrowed, according to a statement. " * 3)
    assert loud["sensational_index"] > calm["sensational_index"]
    assert "shocking" in loud["clickbait_hits"] and calm["attribution_cues"] >= 3


def test_score_sentences_and_publisher_test(pipe):
    text = "Shocking secret truth the media is hiding from everyone. The ministry said the budget report was ready for analysts."
    sc = features.score_sentences(pipe, text)
    assert len(sc) == 2 and sc[0][1] > sc[1][1]
    t = features.publisher_tag_test(pipe, text)
    assert abs(t["delta"]) < 0.2


def test_batch_score_and_histogram(pipe):
    df = pd.DataFrame({"body": ["shocking secret truth banned media share " * 4, "ministry statement budget report said " * 4, None]})
    out = features.batch_score(pipe, df, "body")
    assert len(out) == 2 and set(out["verdict"]) <= {"Likely Fake", "Likely Real", "Uncertain"}
    h = features.histogram(out["fake_style_score"])
    assert sum(c for _, c in h) == 2 and len(h) == 10


def test_extract_text_skips_nav_and_scripts():
    page = ("<html><head><title> Big Story </title><script>var a=1;</script></head><body><nav><p>menu menu menu menu menu menu</p></nav>"
            "<p>This is the first real paragraph of the article text.</p><p>short</p></body></html>")
    title, text = features.extract_text(page)
    assert title == "Big Story" and "first real paragraph" in text and "menu" not in text and "short" not in text


@pytest.mark.parametrize("url", ["http://127.0.0.1/x", "http://localhost/", "ftp://example.com", "http://192.168.1.5/"])
def test_fetch_blocks_non_public(url):
    with pytest.raises(ValueError):
        features.fetch_article(url)
