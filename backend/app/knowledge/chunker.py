"""Heading-aware chunking with stable, human-readable chunk ids."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .cleaner import clean_markdown
from .loader import SourceDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # e.g. "cv#software-engineer-autodesk" - stable across rebuilds unless the heading changes
    source: str        # file name
    source_type: str
    title: str
    section: str       # heading path, e.g. "Experience > Software Engineer - Autodesk"
    text: str
    synthetic: bool
    as_of: str

    @property
    def index_text(self) -> str:
        return f"{self.title}\n{self.section}\n{self.text}"  # titles and headings carry entity names, so index them too


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"


def _split_long(text: str, max_words: int) -> list[str]:
    if len(text.split()) <= max_words:
        return [text]
    pieces, current = [], []
    for para in text.split("\n"):
        if current and len(" ".join(current + [para]).split()) > max_words:
            pieces.append("\n".join(current))
            current = []
        current.append(para)
    if current:
        pieces.append("\n".join(current))
    return pieces


def chunk_document(doc: SourceDocument, max_words: int = 400) -> list[Chunk]:
    sections: list[tuple[list[str], str]] = []
    path: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        text = clean_markdown("\n".join(buffer))
        if text:
            sections.append((list(path), text))
        buffer.clear()

    for line in doc.body.splitlines():
        match = HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = path[: level - 1] + [""] * max(0, level - 1 - len(path)) + [clean_markdown(match.group(2))]
        else:
            buffer.append(line)
    flush()

    chunks, seen = [], set()
    for heading_path, text in sections:
        named = [h for h in heading_path if h]
        section = " > ".join(named[1:] if len(named) > 1 else named) or doc.meta["title"]
        base_id = f"{doc.stem}#{slugify(named[-1] if named else 'body')}"
        pieces = _split_long(text, max_words)
        for i, piece in enumerate(pieces):
            chunk_id = base_id if len(pieces) == 1 else f"{base_id}-{i + 1}"
            n = 2
            while chunk_id in seen:
                chunk_id, n = f"{base_id}-{n}", n + 1
            seen.add(chunk_id)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    source=doc.name,
                    source_type=doc.meta["source_type"],
                    title=doc.meta["title"],
                    section=section,
                    text=piece,
                    synthetic=doc.synthetic,
                    as_of=doc.meta["as_of"],
                )
            )
    return chunks
