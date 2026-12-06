"""In-memory BM25 index built at start-up. ~20 chunks: a vector DB would add nothing but moving parts."""
from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .chunker import Chunk, chunk_document
from .cleaner import tokenize
from .conflicts import DateConflict, find_date_overlaps
from .loader import load_sources

log = logging.getLogger(__name__)


class BM25Index:
    """Okapi BM25 (k1=1.5, b=0.5; b lowered from the textbook 0.75 so long role chunks are not out-ranked by short skills lists) over pre-tokenised documents."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.5):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avgdl = sum(self.lengths) / max(len(docs), 1)
        df = Counter(term for d in docs for term in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str], weights: dict[str, float] | None = None) -> list[float]:
        out = []
        for tf, dl in zip(self.tfs, self.lengths):
            s = 0.0
            for term in set(query):
                f = tf.get(term, 0)
                if f:
                    s += (weights or {}).get(term, 1.0) * self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out


@dataclass
class KnowledgeBase:
    chunks: list[Chunk]
    index: BM25Index
    vocabulary: frozenset[str]          # every token in the corpus (incl. stopwords), used by premise checks
    conflicts: list[DateConflict] = field(default_factory=list)
    source_count: int = 0

    def get(self, chunk_id: str) -> Chunk | None:
        return next((c for c in self.chunks if c.chunk_id == chunk_id), None)


def build_knowledge_base(data_dir: Path) -> KnowledgeBase:
    docs = load_sources(data_dir)
    chunks = [c for d in docs for c in chunk_document(d)]
    index = BM25Index([tokenize(c.index_text) for c in chunks])
    # Premise checks ask "does any source mention this term?". Curation notes mention things precisely because they
    # are ABSENT from the resume (e.g. "no GPA"), so they must not count as evidence the term exists.
    vocabulary = frozenset(t for c in chunks if c.source_type != "curation_note"
                           for t in tokenize(c.index_text + " " + c.title, drop_stopwords=False))
    conflicts = find_date_overlaps(chunks)
    log.info("knowledge base: %d sources, %d chunks, %d conflicts", len(docs), len(chunks), len(conflicts))
    return KnowledgeBase(chunks, index, vocabulary, conflicts, len(docs))
