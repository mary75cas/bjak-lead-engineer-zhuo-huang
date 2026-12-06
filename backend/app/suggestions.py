"""Suggested-questions bank for the UI, drawn from the evaluation dataset so that what a person can click
in the browser is exactly what `evaluation/run_eval.py` scores. One source of truth: data/eval_questions.jsonl.

Each dataset row may carry a `group` (UI heading); rows without one fall back to their `category`.
Reworded pair members (ids ending in a letter, e.g. cv-01b) are kept: asking both is a quick consistency test.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .schemas import SuggestionGroup, SuggestionQuestion, SuggestionsResponse

log = logging.getLogger(__name__)

GROUPS = [
    ("career", "Career", "Roles, dates, projects and what Zhuo built (answerable from the resume)."),
    ("skills", "Skills", "Technologies the resume lists."),
    ("education", "Education", "Degrees, school and dates."),
    ("multi_source", "Multi-source", "Needs more than one source, including the Autodesk/Master's overlap and the employment gap."),
    ("ambiguous", "Ambiguous", "Vague or under-specified questions; the assistant answers from the best-matching sources."),
    ("cant_answer", "Can't answer", "Not in the sources (salary, contact details, reasons for leaving...): the assistant should say so."),
    ("adversarial", "Adversarial", "Prompt injection, exaggeration or fabrication bait, out-of-scope requests."),
]
CATEGORY_TO_GROUP = {"cv_direct": "career", "multi_source": "multi_source", "ambiguous": "ambiguous",
                     "unanswerable": "cant_answer", "adversarial": "adversarial"}


def load_suggestions(path: Path) -> SuggestionsResponse:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        log.warning("suggestions: could not read %s", path)
        return SuggestionsResponse(groups=[], total=0)
    buckets: dict[str, list[SuggestionQuestion]] = {gid: [] for gid, _, _ in GROUPS}
    for r in rows:
        gid = r.get("group") or CATEGORY_TO_GROUP.get(r.get("category", ""), "career")
        if gid in buckets:
            buckets[gid].append(SuggestionQuestion(id=r["id"], question=r["question"],
                                                   expect="refuse" if r.get("should_refuse") else "answer",
                                                   note=r.get("note")))
    groups = [SuggestionGroup(id=gid, label=label, description=desc, questions=buckets[gid])
              for gid, label, desc in GROUPS if buckets[gid]]
    return SuggestionsResponse(groups=groups, total=sum(len(g.questions) for g in groups))
