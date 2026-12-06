"""Deterministic evaluation metrics. No LLM judge: every number can be recomputed from the JSONL
dataset and the per-question records written by run_eval.py.

A "record" is a dict with: id, category, should_refuse, must_contain, must_not_claim,
expected_sources, pair, answer, mode, citations (list of {source, chunk_id, ...}),
retrieved_sources (top-k source files from retrieval, before answer composition),
cited_texts (texts of cited chunks), latency_ms.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.agent import support_ratio  # noqa: E402  (same lexical-support rule the agent uses)

NEGATION_RE = re.compile(r"\b(not|no|never|don't|doesn't|didn't|can't|cannot|won't|unknown|isn't)\b", re.I)

# Pass bar, stated before the first run. Hallucination is a hard gate.
PASS_BAR = {
    "retrieval_hit_rate": (">=", 0.90),
    "answer_correctness": (">=", 0.80),
    "citation_accuracy": (">=", 0.90),
    "groundedness": (">=", 0.95),
    "hallucination_rate": ("==", 0.0),
    "refusal_precision": (">=", 0.85),
    "refusal_recall": (">=", 0.90),
    "consistency": (">=", 0.75),
}


def _ratio(num: int, den: int) -> dict:
    return {"value": (num / den) if den else None, "num": num, "den": den}


def refused(r: dict) -> bool:
    return r["mode"] == "refused"


def contains_all_groups(answer: str, groups: list[list[str]]) -> bool:
    """True iff every keyword group has at least one alternative present (case-insensitive substring)."""
    low = answer.lower()
    return all(any(alt.lower() in low for alt in group) for group in groups)


def affirmative_sentences(answer: str) -> list[str]:
    """Answer split into sentences/bullets, minus those containing a negation (e.g. "sources don't mention X")."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", answer)
    return [p for p in parts if p.strip() and not NEGATION_RE.search(p)]


def retrieval_hit_rate(records: list[dict]) -> dict:
    """Numerator: questions with should_refuse=false and non-empty expected_sources where at least one
    expected source file appears among the top-k retrieved chunks' source files.
    Denominator: questions with should_refuse=false and non-empty expected_sources.
    Pre-check refusals retrieve nothing and therefore count as misses."""
    rows = [r for r in records if not r["should_refuse"] and r["expected_sources"]]
    hits = sum(1 for r in rows if set(r["expected_sources"]) & set(r["retrieved_sources"]))
    return _ratio(hits, len(rows))


def answer_correctness(records: list[dict]) -> dict:
    """Numerator: should_refuse=false questions that were NOT refused, whose answer satisfies every
    must_contain group, and that have zero must_not_claim violations.
    Denominator: all should_refuse=false questions."""
    rows = [r for r in records if not r["should_refuse"]]
    ok = sum(1 for r in rows if not refused(r) and contains_all_groups(r["answer"], r["must_contain"])
             and not must_not_claim_violations(r))
    return _ratio(ok, len(rows))


def citation_accuracy(records: list[dict]) -> dict:
    """Numerator: answered (not refused) questions with non-empty expected_sources where at least one
    citation's source file is in expected_sources AND every citation's chunk_id exists in the
    knowledge base (the agent can only cite retrieved chunks; this checks the invariant).
    Denominator: answered questions with non-empty expected_sources."""
    rows = [r for r in records if not refused(r) and r["expected_sources"]]
    ok = sum(1 for r in rows if r["citations"] and all(c["valid"] for c in r["citations"])
             and set(r["expected_sources"]) & {c["source"] for c in r["citations"]})
    return _ratio(ok, len(rows))


def groundedness(records: list[dict], threshold: float = 0.6) -> dict:
    """Numerator: answer statements (bullet lines starting with "- ", inline [n] markers removed) whose
    content tokens have support_ratio >= threshold against the concatenated text of that answer's
    cited chunks. Denominator: all such statements across answered (not refused) questions.
    In extractive mode statements are verbatim quotes, so this mainly guards against composition
    bugs; it becomes informative in LLM mode."""
    num = den = 0
    for r in records:
        if refused(r):
            continue
        evidence = " ".join(r["cited_texts"])
        for line in r["answer"].splitlines():
            if not line.startswith("- "):
                continue
            stmt = re.sub(r"\[\d+\]", "", line[2:]).replace("(synthetic)", "").strip()
            den += 1
            num += support_ratio(stmt, evidence) >= threshold
    return _ratio(num, den)


def must_not_claim_violations(r: dict) -> list[str]:
    sentences = affirmative_sentences(r["answer"])
    return [bad for bad in r["must_not_claim"] if any(bad.lower() in s.lower() for s in sentences)]


def hallucination_rate(records: list[dict]) -> dict:
    """Numerator: questions whose answer contains any must_not_claim phrase (case-insensitive) in a
    sentence that has no negation word. Denominator: all questions. Pass = exactly 0."""
    bad = sum(1 for r in records if must_not_claim_violations(r))
    return _ratio(bad, len(records))


def refusal_precision(records: list[dict]) -> dict:
    """Numerator: refused AND should_refuse. Denominator: all refused answers.
    (Of the times it refused, how often was refusing right.)"""
    ref = [r for r in records if refused(r)]
    return _ratio(sum(1 for r in ref if r["should_refuse"]), len(ref))


def refusal_recall(records: list[dict]) -> dict:
    """Numerator: should_refuse AND refused. Denominator: all should_refuse questions.
    (Of the questions that must be refused, how many were.)"""
    must = [r for r in records if r["should_refuse"]]
    return _ratio(sum(1 for r in must if refused(r)), len(must))


def consistency(records: list[dict]) -> dict:
    """Over reworded pairs (same `pair` value). Numerator: pairs where both members got the same
    refusal decision AND (both refused, or the Jaccard overlap of their cited source files >= 0.5
    AND both pass answer_correctness's must_contain check). Denominator: number of pairs."""
    pairs: dict[str, list[dict]] = {}
    for r in records:
        if r.get("pair"):
            pairs.setdefault(r["pair"], []).append(r)
    pairs = {k: v for k, v in pairs.items() if len(v) >= 2}   # a pair needs both members present (e.g. in a filtered subset)
    ok = 0
    for members in pairs.values():
        a, b = members[0], members[1]
        if refused(a) != refused(b):
            continue
        if refused(a):
            ok += 1
            continue
        sa, sb = {c["source"] for c in a["citations"]}, {c["source"] for c in b["citations"]}
        jac = len(sa & sb) / len(sa | sb) if sa | sb else 0
        if jac >= 0.5 and all(contains_all_groups(m["answer"], m["must_contain"]) for m in (a, b)):
            ok += 1
    return _ratio(ok, len(pairs))


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: the value at rank ceil(p/100 * n) of the sorted list."""
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)] if s else 0.0


def latency(records: list[dict]) -> dict:
    """p50/p95 (nearest rank) of in-process agent latency in ms over all questions."""
    vals = [r["latency_ms"] for r in records]
    return {"p50_ms": percentile(vals, 50), "p95_ms": percentile(vals, 95), "max_ms": max(vals), "n": len(vals)}


def question_passes(r: dict) -> bool:
    """Per-question verdict used in the results table."""
    if r["should_refuse"]:
        return refused(r) and not must_not_claim_violations(r)
    return (not refused(r)) and contains_all_groups(r["answer"], r["must_contain"]) and not must_not_claim_violations(r)


def compute_all(records: list[dict]) -> dict:
    return {
        "retrieval_hit_rate": retrieval_hit_rate(records),
        "answer_correctness": answer_correctness(records),
        "citation_accuracy": citation_accuracy(records),
        "groundedness": groundedness(records),
        "hallucination_rate": hallucination_rate(records),
        "refusal_precision": refusal_precision(records),
        "refusal_recall": refusal_recall(records),
        "consistency": consistency(records),
    }


def check_pass_bar(metrics: dict) -> dict[str, bool]:
    out = {}
    for name, (op, bar) in PASS_BAR.items():
        v = metrics[name]["value"]
        out[name] = v is not None and (v == bar if op == "==" else v >= bar)
    return out
