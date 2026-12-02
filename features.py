"""Extra analysis features: sentence scoring, style signals, URL fetching, batch scoring.

Everything here is independent of Streamlit so it can be unit-tested.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd

import core

CLICKBAIT = [
    "you won't believe", "you will not believe", "shocking", "breaking", "share this", "they don't want you to know",
    "wake up", "exposed", "mainstream media", "banned", "censored", "secret", "the truth about", "must see",
    "going viral", "bombshell", "unbelievable", "what happens next", "doctors hate",
]
ATTRIBUTION = ["said", "according to", "told", "reported", "stated", "announced", "spokesman", "spokeswoman", "statement"]
SOURCE_TAG_PREFIX = "WASHINGTON (Reuters) - "


# --------------------------------------------------------------------------- text structure
def split_sentences(text: str, min_words: int = 4, limit: int = 60) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.split()) >= min_words][:limit]


def score_sentences(pipe, text: str) -> list[tuple[str, float]]:
    """P(fake-style) for each sentence, using the same model."""
    return [(s, core.score(pipe, s).prob_fake) for s in split_sentences(text)]


def style_signals(text: str) -> dict:
    """Transparent, rule-based writing-style indicators (not machine learning)."""
    words = re.findall(r"[A-Za-z']+", text)
    n = max(len(words), 1)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
    low = text.lower()
    caps = [w for w in words if len(w) >= 3 and w.isupper()]
    hits = [c for c in CLICKBAIT if c in low]
    attrib = sum(low.count(a) for a in ATTRIBUTION)
    exclaim = text.count("!")
    per100 = lambda x: 100.0 * x / n
    avg_len = n / max(len(sentences), 1)
    sensational = (min(per100(exclaim) * 12, 30) + min(per100(len(caps)) * 5, 25)
                   + min(len(hits) * 10, 30) + (15 if attrib == 0 and n > 40 else 0))
    return {
        "words": n, "sentences": len(sentences), "avg_sentence_words": round(avg_len, 1),
        "exclamations": exclaim, "exclaim_per_100": round(per100(exclaim), 2),
        "caps_words": len(caps), "caps_pct": round(per100(len(caps)), 2),
        "question_marks": text.count("?"), "clickbait_hits": hits, "attribution_cues": attrib,
        "sensational_index": int(min(100, round(sensational))),
    }


# --------------------------------------------------------------------------- robustness test
def publisher_tag_test(pipe, text: str) -> dict:
    """Score the text with and without a fake wire dateline. A robust model barely moves."""
    base = core.score(pipe, text).prob_fake
    tagged = core.score(pipe, SOURCE_TAG_PREFIX + text).prob_fake
    return {"without_tag": base, "with_tag": tagged, "delta": tagged - base}


# --------------------------------------------------------------------------- batch
def batch_score(pipe, df: pd.DataFrame, column: str, max_rows: int = 5000, max_chars: int = 5000) -> pd.DataFrame:
    sub = df[[column]].dropna().head(max_rows).copy()
    raw = sub[column].astype(str).str.slice(0, max_chars)
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    X = vec.transform(raw.map(core.clean_text))
    if hasattr(clf, "predict_proba"):
        p = clf.predict_proba(X)[:, 1]
    else:
        p = 1 / (1 + np.exp(-clf.decision_function(X)))
    out = pd.DataFrame({"text": raw.str.slice(0, 160).values, "words": raw.str.split().str.len().values,
                        "fake_style_score": np.round(p, 4)})
    out["verdict"] = np.where(np.abs(p - 0.5) < 0.15, "Uncertain", np.where(p >= 0.5, "Likely Fake", "Likely Real"))
    return out


def histogram(values, bins: int = 10) -> list[tuple[str, int]]:
    counts, edges = np.histogram(np.asarray(values, dtype=float), bins=bins, range=(0, 1))
    return [(f"{int(edges[i] * 100)}-{int(edges[i + 1] * 100)}%", int(c)) for i, c in enumerate(counts)]


# --------------------------------------------------------------------------- URL fetching
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self.title, self._in_title, self._skip, self._in_p = "", False, 0, False
        self.paragraphs: list[str] = []
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif tag == "p" and not self._skip:
            self._in_p, self._buf = True, []

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag == "title":
            self._in_title = False
        elif tag == "p" and self._in_p:
            text = " ".join("".join(self._buf).split())
            if len(text.split()) >= 6:
                self.paragraphs.append(text)
            self._in_p = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif self._in_p and not self._skip:
            self._buf.append(data)


def extract_text(markup: str) -> tuple[str, str]:
    """Return (title, article text) from an HTML page."""
    p = _TextExtractor()
    p.feed(markup)
    return " ".join(p.title.split()), "\n\n".join(p.paragraphs)


def is_public_host(host: str) -> bool:
    """False for localhost, private, link-local and other non-public addresses (basic SSRF guard)."""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return True


def fetch_article(url: str, timeout: float = 8.0, max_bytes: int = 1_500_000) -> tuple[str, str]:
    """Download a public web page and return (title, text). Raises ValueError with a friendly message."""
    import requests

    current = url.strip()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; FakeNewsClassifier/1.0)"}
    for _ in range(4):
        parsed = urlparse(current)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Enter a full web address starting with http:// or https://")
        if not is_public_host(parsed.hostname):
            raise ValueError("That address is not a public website.")
        try:
            r = requests.get(current, headers=headers, timeout=timeout, stream=True, allow_redirects=False)
        except requests.RequestException as exc:
            raise ValueError(f"Could not download the page ({type(exc).__name__}).") from exc
        if r.is_redirect or r.status_code in (301, 302, 303, 307, 308):
            current = urljoin(current, r.headers.get("Location", ""))
            continue
        if r.status_code != 200:
            raise ValueError(f"The site answered with status {r.status_code}.")
        if "html" not in r.headers.get("Content-Type", "").lower():
            raise ValueError("That address is not a web page.")
        body = b""
        for chunk in r.iter_content(65536):
            body += chunk
            if len(body) > max_bytes:
                break
        title, text = extract_text(body.decode(r.encoding or "utf-8", errors="ignore"))
        if len(text.split()) < 40:
            raise ValueError("Could not find enough article text on that page. Paste the text instead.")
        return title, text
    raise ValueError("Too many redirects.")
