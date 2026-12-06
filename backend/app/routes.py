"""Chat endpoint."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from .schemas import ChatRequest, ChatResponse, SuggestionsResponse

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    try:
        return request.app.state.agent.answer(question)
    except Exception:  # never leak a stack trace to the browser
        log.exception("chat failed")
        raise HTTPException(status_code=500, detail="The assistant hit an internal error. Please try again.")


@router.get("/suggestions", response_model=SuggestionsResponse)
def suggestions(request: Request) -> SuggestionsResponse:
    """Clickable test questions grouped by case type (same rows the evaluation scores)."""
    return request.app.state.suggestions
