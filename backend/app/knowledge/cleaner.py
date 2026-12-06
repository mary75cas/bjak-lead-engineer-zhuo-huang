"""Text cleaning and tokenisation shared by indexing, retrieval and validation."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a an the of in on at for to and or with as by from that this it its be been being is are was were
    has have had do does did doing he his him she her they them their you your i me my we our us
    what which who whom when where how why tell about can could would should will shall may might
    any some there than then so if into over just also not no yes right please give list
    describe explain share know more much many very s""".split()
)
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9#+.]*")


def clean_markdown(text: str) -> str:
    """Normalise unicode, strip comments/links/emphasis, collapse whitespace. Keeps headings and line breaks."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # [label](url) -> label
    text = re.sub(r"(\*\*|__|`)", "", text)
    text = re.sub(r"^[ \t]*[-*\u2022][ \t]+", "", text, flags=re.M)  # bullet markers: each bullet stays one line
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


ACRONYM_PLURALS = {"llms": "llm", "apis": "api", "sdks": "sdk", "ides": "ide", "dbs": "db", "cvs": "cv", "ais": "ai", "mls": "ml"}


def normalize_token(tok: str) -> str:
    tok = tok.strip(".")
    if tok in ACRONYM_PLURALS:
        return ACRONYM_PLURALS[tok]
    if len(tok) > 6 and tok.endswith("ing"):   # light stemming: mentoring/mentored/mentor, testing/tests/test
        return tok[:-3]
    if len(tok) > 5 and tok.endswith("ed") and not tok.endswith("eed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = [normalize_token(t) for t in TOKEN_RE.findall(text.lower())]
    return [t for t in tokens if t and (not drop_stopwords or t not in STOPWORDS)]
