---
source_type: project_note
title: Project note - grounded career assistant (this repository)
as_of: 2026-12-05
synthetic: false
---

# Project note: grounded career assistant

## Summary

A grounded career assistant built for the BJAK lead engineer take-home exercise: it answers interview questions about Zhuo Huang's background only from committed source files and cites every answer.
The front end is a React chat app built with Vite; the back end is a Python FastAPI service.

## Design

Source files are Markdown with front matter, chunked by heading and indexed with an in-memory BM25 index at start-up.
Deterministic guardrails refuse prompt injection, out-of-scope requests and questions whose premise is not in the sources.
An optional OpenAI-compatible model writes answers whose claims must cite retrieved chunks; otherwise an extractive fallback quotes the sources verbatim.
The project ships an evaluation set with five question categories and a scoring script.
