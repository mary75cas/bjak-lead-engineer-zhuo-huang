"""Retrieve relevant passages (with source metadata) and decide whether retrieval is confident."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .knowledge import KnowledgeBase
from .knowledge.chunker import Chunk
from .knowledge.cleaner import tokenize

# Opening questions ("who is he?", "what does he do?") contain no content words after stop-word removal.
# They are expanded to the profile/summary passages instead of being refused.
INTRO_EXPANSION = "summary senior full-stack developer experience present"


# Small domain thesaurus: a question word on the left also pulls in these corpus words, at half weight.
# Résumé wording ("Sr. Software Development Engineer ... Present", "Education > Master's Degree") rarely matches the way
# people ask ("current role", "where did he study"), and plain BM25 then prefers short skills lists that repeat one
# keyword. Entries are generic career-Q&A vocabulary, not per-question hacks; extend the table, not the code.
EXPANSION_WEIGHT = 0.5
_ROLE = ["engineer", "experience"]
_STUDY = ["education", "degree", "university"]
_SKILLS = ["professional", "skills"]
_LEAD = ["mentor", "technical", "anchor", "review"]
QUERY_EXPANSIONS: dict[str, list[str]] = {
    **{w: _ROLE for w in ("role", "title", "position", "job", "work", "employer", "company", "career", "employment",
                          "occupation", "profession", "responsibility")},
    **{w: ["present"] for w in ("current", "currently", "now", "today", "latest", "recent", "recently", "last")},
    **{w: ["experience", "engineer"] for w in ("previous", "before", "prior", "earlier", "past", "history")},
    **{w: _STUDY for w in ("study", "school", "college", "graduate", "graduated", "education", "academic", "alma",
                           "diploma", "major", "studied")},
    **{w: _SKILLS for w in ("skill", "stack", "technology", "tool", "proficient", "proficiency", "competency",
                            "familiar", "expertise", "expert")},
    **{w: ["based", "summary"] for w in ("live", "located", "location", "city", "reside", "residence", "home", "where")},
    **{w: ["angular", "react", "typescript"] for w in ("frontend", "front-end", "front", "ui", "client")},
    **{w: ["node.js", "nestjs", "python", "fastapi", "microservice"] for w in ("backend", "back-end", "back", "server", "api")},
    **{w: ["llm", "langgraph", "bedrock", "bert", "sagemaker"] for w in ("ai", "ml", "machine", "learning", "genai")},
    **{w: ["summary", "senior", "full-stack"] for w in ("good", "strength", "strong", "best", "overview", "background",
                                                          "profile", "introduce", "introduction")},
    **{w: _LEAD for w in ("lead", "leader", "leadership", "manage", "management", "collaborate", "teamwork")},
    "senior": ["sr", "summary"], "seniority": ["sr", "summary"], "level": ["sr", "summary"],
    **{w: ["auth", "oauth", "jwt", "saml", "secured"] for w in ("authentication", "authorization", "authn", "login", "security", "secure", "sso")},
    **{w: ["engineer", "experience", "present"] for w in ("date", "start", "end", "join", "joined", "duration", "tenure", "long")},
    **{w: ["working", "style", "synthetic"] for w in ("preference", "style", "habit", "approach", "philosophy")},
    **{w: ["defect", "investigated", "profiling"] for w in ("debug", "debugging", "troubleshoot", "diagnose", "bug")},
    **{w: ["cloud", "platform"] for w in ("service",)},
    "cloud": ["aws", "platform"], "database": ["postgresql", "databases"], "test": ["testing", "quality"],
}
HEADING_BOOST = 1.0     # BM25F-style field weight: a query term that appears in a chunk's heading counts extra
CURATION_WEIGHT = 0.5   # curation notes describe the sources; they should outrank career facts only on meta questions
META_QUERY = re.compile(r"redact|synthetic|verified|curation|placeholder|conflict|overlap|\bgap\b|not stated|explain|"
                        r"account(ed)? for|real or|deliberately|left out|removed|omitted|unknown|missing|knowledge base", re.I)


# "What does X do at Y?" / "What did X do with Z?" ask about activity, which lives in the experience bullets, not in
# the skills lists that merely repeat the keyword.
ACTIVITY_QUERY = re.compile(r"\bwhat\s+(do|does|did)\b(?:\s+[\w']+){0,3}?\s+(do|doing|work(ed)?\s+on|build|built)\b", re.I)


@dataclass(frozen=True)
class Passage:
    chunk: Chunk
    score: float


@dataclass
class RetrievalResult:
    query_terms: list[str]
    passages: list[Passage] = field(default_factory=list)
    top_score: float = 0.0
    confident: bool = False
    expanded: bool = False

    @property
    def chunk_ids(self) -> list[str]:
        return [p.chunk.chunk_id for p in self.passages]


class Retriever:
    def __init__(self, kb: KnowledgeBase, top_k: int = 4, min_score: float = 2.0, relative_cutoff: float = 0.3,
                 ignore_terms: str = ""):
        self.kb, self.top_k, self.min_score, self.relative_cutoff = kb, top_k, min_score, relative_cutoff
        self.ignore = set(tokenize(ignore_terms))

    def search(self, question: str, k: int | None = None) -> RetrievalResult:
        terms = [t for t in tokenize(question) if t not in self.ignore]
        expanded = False
        if not terms:
            terms, expanded = tokenize(INTRO_EXPANSION), True
        weights = {t: 1.0 for t in terms}
        for t in terms:
            for extra in QUERY_EXPANSIONS.get(t, ()):
                for tok in tokenize(extra):
                    weights.setdefault(tok, EXPANSION_WEIGHT)
        if ACTIVITY_QUERY.search(question) and not expanded:
            for tok in _ROLE:
                weights.setdefault(tok, EXPANSION_WEIGHT)
        scores = self.kb.index.scores(list(weights), weights)
        for i, c in enumerate(self.kb.chunks):   # "job title at Amazon" must not prefer the AWS role that merely mentions Amazon
            heading = set(tokenize(c.section))
            scores[i] += HEADING_BOOST * sum(w * self.idf(t) for t, w in weights.items() if t in heading)
        meta = bool(META_QUERY.search(question))
        scores = [s * (CURATION_WEIGHT if c.source_type == "curation_note" and not meta else 1.0)
                  for c, s in zip(self.kb.chunks, scores)]
        ranked = sorted(zip(self.kb.chunks, scores), key=lambda x: (-x[1], x[0].chunk_id))
        top = ranked[0][1] if ranked else 0.0
        keep = [Passage(c, round(s, 3)) for c, s in ranked[: k or self.top_k]
                if s > 0 and s >= self.relative_cutoff * top]
        return RetrievalResult(list(weights), keep, round(top, 3), top >= self.min_score, expanded)

    def idf(self, term: str) -> float:
        return self.kb.index.idf.get(term, 0.0)
