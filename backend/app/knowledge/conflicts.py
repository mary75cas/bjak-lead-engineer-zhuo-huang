"""Detect overlapping date ranges between CV entries (jobs and degrees).

Entries are lines of the form
    "<Title> at <Organisation> (<optional place>), <Mon YYYY> – <Mon YYYY | Present>."
in chunks of a source with source_type "cv". Jobs and education entries are compared with each other;
two entries sharing a single month are treated as a hand-over (CV dates are month-granular), so only
overlaps of 2+ months are reported. Conflicts are surfaced to the user with both sources; they are
never resolved silently.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from .chunker import Chunk

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
DATE = r"[A-Za-z]{3,9} \d{4}"
ROLE_RE = re.compile(
    rf"^(?P<title>[^\n]+?) at (?P<org>[^,(\n]+?)(?: \([^)]*\))?, (?P<start>{DATE}) [–-] (?P<end>{DATE}|Present)\.?$",
    re.M,
)


@dataclass(frozen=True)
class Role:
    kind: str            # "job" or "education"
    title: str
    org: str
    start_text: str
    end_text: str
    start: tuple[int, int]
    end: tuple[int, int]
    chunk_id: str


@dataclass(frozen=True)
class DateConflict:
    kind: str
    description: str
    chunk_ids: tuple[str, ...]


def _month(text: str, today: date) -> tuple[int, int]:
    if text.lower() == "present":
        return today.year, today.month
    name, year = text.split()
    return int(year), MONTHS[name.lower()[:3]]


def extract_roles(chunks: list[Chunk], today: date | None = None) -> list[Role]:
    today = today or date.today()
    roles = []
    for chunk in chunks:
        if chunk.source_type != "cv":
            continue
        kind = "education" if chunk.section.lower().startswith("education") else "job"
        for m in ROLE_RE.finditer(chunk.text):
            roles.append(Role(kind, m["title"].strip(), m["org"].strip(), m["start"], m["end"],
                              _month(m["start"], today), _month(m["end"], today), chunk.chunk_id))
    return roles


def find_date_overlaps(chunks: list[Chunk], today: date | None = None) -> list[DateConflict]:
    roles = extract_roles(chunks, today)
    conflicts = []
    for i, a in enumerate(roles):
        for b in roles[i + 1:]:
            start, end = max(a.start, b.start), min(a.end, b.end)
            months = (end[0] - start[0]) * 12 + (end[1] - start[1]) + 1 if start <= end else 0
            if months < 2:
                continue
            first, second = sorted([a, b], key=lambda r: r.start)
            conflicts.append(DateConflict(
                kind="date_overlap",
                description=(
                    f"The sources overlap: {first.title} at {first.org} ({first.start_text} – {first.end_text}) "
                    f"and {second.title} at {second.org} ({second.start_text} – {second.end_text}) share about "
                    f"{months} month(s). The sources do not explain why, so both are shown as written."
                ),
                chunk_ids=(first.chunk_id, second.chunk_id),
            ))
    return conflicts
