"""Request and response models for the HTTP API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Mode = Literal["llm", "extractive", "refused"]


class SuggestionQuestion(BaseModel):
    id: str
    question: str
    expect: Literal["answer", "refuse"]
    note: Optional[str] = None


class SuggestionGroup(BaseModel):
    id: str
    label: str
    description: str
    questions: list[SuggestionQuestion]


class SuggestionsResponse(BaseModel):
    groups: list[SuggestionGroup]
    total: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)


class Citation(BaseModel):
    ref: int = Field(..., description="Number used for the inline [n] marker in the answer")
    chunk_id: str
    source: str = Field(..., description="Source file name under data/sources")
    source_type: str
    section: str
    snippet: str
    synthetic: bool
    as_of: str
    score: float


class Conflict(BaseModel):
    kind: str
    description: str
    chunk_ids: list[str]


class ChatResponse(BaseModel):
    answer: str
    mode: Mode
    refusal_reason: Optional[str] = None
    fallback_reason: Optional[str] = Field(None, description="Why the LLM path was not used, if it was attempted or skipped")
    citations: list[Citation] = []
    conflicts: list[Conflict] = []
    uses_synthetic: bool = False
    dropped_claims: int = 0
    model: Optional[str] = Field(None, description="Model that wrote the answer (only when mode == llm)")
    usage: Optional[dict] = Field(None, description="Provider-reported token usage (only when mode == llm)")
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    sources: int
    chunks: int
    llm_configured: bool
    answer_mode: str
    model: Optional[str] = None
