"""API entry point and health check.

Run from the repo root:  uvicorn app.main:app --app-dir backend --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agent import Agent
from .config import Settings, get_settings
from .knowledge import build_knowledge_base
from .retrieval import Retriever
from .routes import router
from .suggestions import load_suggestions
from .schemas import HealthResponse


def build_agent(settings: Settings) -> Agent:
    kb = build_knowledge_base(settings.data_dir)
    retriever = Retriever(kb, top_k=settings.retrieval_top_k, min_score=settings.retrieval_min_score,
                          ignore_terms=settings.subject_name)
    return Agent(kb, retriever, settings)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.agent = build_agent(settings)  # index is built once, in memory, at start-up
        app.state.suggestions = load_suggestions(settings.eval_path)
        yield

    app = FastAPI(title="Grounded career assistant", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    app.include_router(router)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        agent: Agent = app.state.agent
        return HealthResponse(
            status="ok", sources=agent.kb.source_count, chunks=len(agent.kb.chunks),
            llm_configured=settings.llm_enabled, answer_mode=settings.answer_mode,
            model=settings.openai_model if settings.llm_enabled else None,
        )

    return app


app = create_app()
