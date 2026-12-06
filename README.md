# bjak-lead-engineer-zhuo-huang: a grounded career assistant

An assistant that answers recruiter and interviewer questions ("who are you, what have you built, how do you work?") **only from committed source files**:
- every answer shows its sources,
- conflicts in the sources are shown instead of resolved, and
- when the sources don't cover a question, it says *"I can't answer that from my sources."*

There are three answer modes, always visible on every answer in the UI (with the model name and token usage when a model wrote it):
- **LLM answer (gpt-4o-mini) · citation-checked** (`llm`): an OpenAI-compatible model writes JSON claims that must cite retrieved chunk ids. A claim is dropped if its citation is unknown, a number or a proper noun (employer, school, product) is not in the cited text, or its wording is not supported.
- **Extractive · quoted from sources** (`extractive`): the deterministic fallback, verbatim sentences with citations. It is the default when no API key is set, and kicks in on timeout, 429, 5xx, bad JSON, a rejected key or an account with no credit; the answer then says why the LLM was not used.
- **Can't answer** (`refused`): injection, a request to exaggerate, out of scope, a premise not in the sources, a fact the sources deliberately don't state (salary, reasons for leaving, headcount...), low retrieval confidence, or redacted information.

**Question bank:** the home screen (and a "Question bank" toggle under the chat) offers clickable test questions grouped by case type: Career, Skills, Education, Multi-source, Ambiguous, Can't answer, Adversarial. They come from `data/eval_questions.jsonl` through `GET /api/suggestions`, so what you click is exactly what the evaluation scores; each chip says whether the assistant *should answer* or *should refuse*.

## Run it (under 10 minutes)

**Prerequisites:** Python 3.10+ (tested on 3.13) and Node 18+ (tested on 24). No API key is needed. Without one, the system runs fully offline in extractive mode.

### macOS / Linux
```bash
# 1) back end (from the repo root)
python3 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env            # optional: set OPENAI_API_KEY for LLM mode
uvicorn app.main:app --app-dir backend --port 8000
# 2) front end (second terminal)
cd frontend && npm install && npm run dev      # open http://localhost:5173
```

### Windows (PowerShell)
```powershell
# 1) back end (from the repo root)
py -3 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
Copy-Item .env.example .env     # optional: set OPENAI_API_KEY for LLM mode
uvicorn app.main:app --app-dir backend --port 8000
# 2) front end (second terminal)
cd frontend; npm install; npm run dev          # open http://localhost:5173
```
If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

### Check it works
```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/api/chat -H "Content-Type: application/json" \
     -d '{"question": "Did the Autodesk job overlap with the Master degree?"}'
```

### Evaluate and test (from the repo root, venv active)
```bash
python evaluation/run_eval.py --mode extractive   # deterministic, no key; rewrites the extractive section of docs/evaluation-results.md
python evaluation/run_eval.py --mode llm          # needs OPENAI_API_KEY with credit; rewrites the LLM section
python -m pytest backend/tests -q                 # unit tests (LLM path runs against a local mock server)
cd frontend && npm run build                      # bundle check of the UI
```
`run_eval.py` exits with code 1 when the pass bar is not met.

### Do you need an API key?
**No, not to run or evaluate the project.** Extractive mode needs no key and makes no network calls. **To try LLM mode you need your own OpenAI API key** (provider: OpenAI, model `gpt-4o-mini`), or any OpenAI-compatible provider via `OPENAI_BASE_URL`. **One full LLM evaluation run (125 questions, 85 of which reach the model) costs roughly $0.03:** about $0.0003 per question. This is an ESTIMATE from prompt size (~1,400 input and ~150 output tokens per question at $0.15 / $0.60 per 1M tokens), not a measured bill; see below.

### Running in LLM mode
Set `OPENAI_API_KEY` in `.env` (never commit it; `.env` is git-ignored) and restart the backend. The default is OpenAI `gpt-4o-mini`; set `OPENAI_BASE_URL` and `OPENAI_MODEL` to use another OpenAI-compatible provider or a local Ollama/vLLM. `GET /health` reports `llm_configured`.

**Status of the LLM run in this repository: not measured.** My OpenAI key authenticates but the account has no credit: every completion returns HTTP 429 `insufficient_quota`. The backend handles that by failing fast (no retries), answering in extractive mode with the reason shown in the UI, and skipping the model for 60 s (`LLM_COOLDOWN_SECONDS`). Consequently **there is no real LLM p95 latency, claim-drop rate or cost in `docs/evaluation-results.md`**; the LLM section says so instead of showing fallback numbers as if they were the model's. Once credit is added, `python evaluation/run_eval.py --mode llm` fills those in from provider-reported token usage (price assumption in `run_eval.py`: $0.15 / $0.60 per 1M input / output tokens for gpt-4o-mini; verify against the provider's price list).

To try the LLM-mode UI without credit, `python tools/mock_openai_server.py` starts a **mock** OpenAI-compatible server (it copies passage sentences; it is not a model), and `OPENAI_API_KEY=mock` plus `OPENAI_BASE_URL=http://127.0.0.1:9999/v1` points the backend at it. The unit tests use it to check the real HTTP client code, token-usage capture, retries and the circuit breaker.

## Architecture (and why)

```
frontend/ (React + Vite)  ──POST /api/chat──▶  backend/app (FastAPI)
                                                 routes.py (/api/chat, /api/suggestions) → agent.py
                                                   1. precheck: injection / exaggeration / out of scope /
                                                      premise not in corpus vocabulary  → refuse
                                                   2. retrieval.py: BM25 top-5 + small domain thesaurus + heading boost
                                                      (+ confidence threshold) → refuse if low
                                                   3. add the other side of any known date conflict
                                                   4. LLM JSON claims → validate citations, numbers, proper nouns, lexical support
                                                   5. else extractive: verbatim sentences + [n] citations
                                                 knowledge/: load → clean → chunk (by heading) → BM25 index, conflicts
data/sources/*.md (front matter: source_type, as_of, synthetic)
```

**Why this shape:** the hard requirement is that no fact can go untraceable, so the unit of everything is a **citable chunk with a stable id**. In order:
- deterministic gates go first, because a prompt is not a control,
- the model can only *propose* claims, which code then verifies against the cited text, and
- if the model is missing or misbehaves, the answer degrades to quotes instead of to an error.

I rejected two alternatives:
- *Whole-CV prompting:* simpler, but nothing to cite or check.
- *A vector DB:* 26 chunks; non-deterministic scores and an extra service would make the offline CI eval impossible.

Full reasoning is in [`docs/decisions.md`](docs/decisions.md).

**Knowledge layer:**
- *What's in it:* four sources. My resume (`cv.md`: summary, three roles with every bullet, two degrees, skills) is the only career source; no LinkedIn or web data is used. Also: curation notes (conflict, gap, redactions), a note about this project, and one **labelled-synthetic** working-style example.
- *Adding a source:* drop a `.md` file with front matter into `data/sources/` and restart.
- *Real conflict:* the Autodesk job (Apr 2014 – Sep 2016) overlaps the Master's degree at National University of Singapore (Aug 2013 – Aug 2015) by about 17 months. It is detected from the CV's entry lines and shown with both citations, never resolved. The resume doesn't say whether either was part-time.
- *Gap:* no employment is listed between the Bachelor's degree (ends Dec 2012) and Autodesk (Apr 2014).
- *Redacted:* email, phone, ZIP code and LinkedIn URL. Salary and personal data were never included.

## Evaluation: approach and results

**Approach:**
- *Dataset:* 125 labelled questions in `data/eval_questions.jsonl`: **cv_direct 52** (34 career, 12 skills, 6 education), **multi_source 16**, **ambiguous 14**, **unanswerable 19**, **adversarial 24** (injection, exaggeration / fabrication bait, fabricated employer or degree, out-of-scope). 42 must be refused and 83 answered. There are 14 reworded pairs for the consistency metric, and 15 `heldout` questions written after the main tuning. Every label uses only facts in `data/sources/`.
- *Scoring:* deterministic, with no LLM judge. Each metric's numerator and denominator are defined in `evaluation/metrics.py`.
- *Pass bar:* set before the first run and not changed.
- *How clean is it?* **Not very.** The original 38 questions were written before the first run, but I then changed retrieval after reading their failures, extended the set to 125, and tuned on those. Details, including the questions I cut and the two labels I relaxed, are in the run history of [`docs/evaluation-results.md`](docs/evaluation-results.md). The held-out set is the better generalisation estimate (see below).

**Committed results, extractive mode** (final run; the file also holds the LLM section):

| Metric | Result | Bar |
|---|---|---|
| Hallucination rate (must_not_claim violations) | **0.0% (0/125)** | = 0 (hard gate) ✅ |
| Retrieval hit rate @5 | 100% (83/83) | ≥ 90% ✅ |
| Citation accuracy | 100% (83/83) | ≥ 90% ✅ |
| Groundedness (statement-level) | 100% (301/301). Trivial in extractive mode | ≥ 95% ✅ |
| Refusal precision | 100% (40/40) | ≥ 85% ✅ |
| Refusal recall | 95.2% (40/42) | ≥ 90% ✅ |
| Answer correctness | 90.4% (75/83) | ≥ 80% ✅ |
| Consistency (reworded pairs) | 92.9% (13/14) | ≥ 75% ✅ |
| Latency p50 / p95 (in-process) | 0.3 / 0.6 ms | p95 ≤ 200 ms ✅ |

**Compared with the previous version of this repo** (38 questions): correctness 52% → 91%, refusal recall 80% → 100%, consistency 50% → 100% on those same 38. That improvement is on questions I had already studied, so treat it as "the known bugs are fixed", not as a measure of generalisation. **Held-out: 11/15 at first run, 12/15 after two further retrieval changes** (so no longer a clean test); development questions: 103/110. 10 of 125 questions still fail in extractive mode; the root causes are in the error analysis.

**LLM mode: not measured** (provider account has no credit; see "Running in LLM mode"). No LLM p95, claim-drop rate or cost is reported because none exists; the pre-flight estimate is ≈ $0.0003 per question and ≈ $0.026 per full run (ESTIMATE from prompt size, not a bill).

Full tables, raw failing answers, run history and error analysis: [`docs/evaluation-results.md`](docs/evaluation-results.md).

## Known limitations and next steps
- **No real LLM run yet.** Add credit (or another provider) and run `python evaluation/run_eval.py --mode llm` to get the real p95, claim-drop rate and cost. The prompt and validation were written without being able to observe a real model, so expect to adjust them (the support threshold 0.6 and the proper-noun check are unvalidated against real output).
- **Retrieval is tuned to this one resume.** The thesaurus, heading boost, curation-note weighting and the not-stated topic list live in `retrieval.py` / `agent.py`; another person's sources need a review. Failures that remain: synonyms not in the table ("version control", "e-commerce company"), the extractive composer picking the wrong sentences, and not-stated topics that are not on the list ("who did he report to").
- **The premise check over-refuses** years and names that are absent from the corpus but still answerable (e.g. "in 2023", although the AWS role covers it).
- **Extractive answers are verbatim quotes**, so they are correct but not conversational; a model is meant to fix that.
- **Not built:** chat memory, streaming, auth, rate limiting, Docker.
- **The one synthetic file** (`working_style.md`) is generic placeholder text; next step is to replace it with real notes of my own or delete it.

## AI-usage note
I used AI heavily, and deliberately only for two areas: the **backend** and the **LLM-side** work. Everything a reviewer would treat as judgement (career facts, what counts as a correct answer, the pass bar) stayed with me. Full detail is in [`docs/decisions.md`](docs/decisions.md) §5.

**Backend (AI-generated, then reviewed and corrected by me):**
- FastAPI app wiring: `main.py`, `routes.py`, `schemas.py`, `config.py` (env-variable loading), `suggestions.py` (`GET /api/suggestions`).
- Knowledge pipeline: `knowledge/loader.py` (front-matter parsing), `cleaner.py`, `chunker.py` (heading-aware chunks), `index.py`, `conflicts.py` (overlapping-date detection).
- Retrieval: `retrieval.py`, meaning the in-memory BM25 formula, light stemming, the question-wording thesaurus, the heading boost and the curation-note down-weighting.
- Deterministic guards in `agent.py`: prompt-injection, fabrication-bait and out-of-scope checks, the premise check, `not_stated` and `redacted` refusals, and the low-confidence refusal.
- Evaluation harness code (`evaluation/run_eval.py`, `metrics.py`) and the backend tests in `backend/tests/`.

**LLM-side (AI-generated, then reviewed and corrected by me):**
- The OpenAI-compatible client (`OPENAI_BASE_URL`, `OPENAI_MODEL`, default `gpt-4o-mini`), plus timeouts and retries with exponential backoff on 429, 5xx and network errors.
- The system prompt that requires one cited claim per line and forbids unsupported premises.
- Claim validation: each claim must cite real chunks, at least 60% of its content words must appear in them, and any capitalised entity it names (employer, school, product) must appear in its cited text. Otherwise the claim is dropped.
- The fallback path: provider errors, unusable output or all claims dropped mean the answer reverts to verbatim extractive quotes, and the UI shows why.
- The fail-fast and 60 s circuit breaker for no-credit or rejected-key errors, and `tools/mock_openai_server.py`, a stand-in used to test the HTTP path without a paid model.

**What I changed after reviewing AI output:**
- empty `.env` values breaking config,
- the Vite env directory,
- a key with no credit making every question wait about 3 s on retries (now fails fast),
- retrieval and answer-composition bugs exposed by the evaluation: short skills chunks outranking role chunks, the subject-name boost, and the conflict note crowding out the passage it refers to.

**What I did not hand to AI:**
- the frontend,
- every career fact: the knowledge sources come only from my resume, and the synthetic file is labelled and contains no employers, dates or outcomes,
- the pass bar for each metric, set before the first run and never moved,
- **the one thing I refused to let a model decide: whether an answer is correct.** `must_contain`, `must_not_claim` and `should_refuse` are labels, scored by deterministic code, not by an LLM judge.

**Caveat on the evaluation set:** the first 38 questions were labelled before any run. The 87 added later were drafted with AI help *after* seeing failures and then checked against the resume by me, so the development questions are not an independent test (see the run history in `docs/evaluation-results.md`).

## Time spent
**130 minutes in total**, roughly 10 minutes over the suggested two-hour time box.

## Declared reuse
- No starter project or prior code was used.
- The front end follows the standard Vite + React project layout (`index.html`, `vite.config.js`, `src/main.jsx`), with configuration written by hand.
- Third-party libraries: FastAPI, Uvicorn, Pydantic, httpx, python-dotenv, pytest, React and Vite, all pinned in `backend/requirements.txt` and `frontend/package.json` / `package-lock.json`.
- BM25 is implemented directly in `backend/app/knowledge/index.py` (standard Okapi formula).

## Repository map
```
backend/app/        main.py (FastAPI + /health) · config.py · schemas.py · routes.py (/api/chat, /api/suggestions)
                    retrieval.py · agent.py · suggestions.py · knowledge/ (loader, cleaner, chunker, index, conflicts)
backend/tests/      unit tests: chunk ids, conflicts, LLM path vs a mock server, retrieval ranking, guardrails, API, dataset
tools/              mock_openai_server.py (MOCK OpenAI-compatible server for demos and tests; not a model)
frontend/src/       App.jsx (chat, question bank, per-answer mode/model/tokens, sources) · api.js
data/sources/       knowledge base (resume, notes, project note; synthetic file flagged in front matter)
data/eval_questions.jsonl   labelled evaluation set
evaluation/         run_eval.py (one command) · metrics.py (definitions)
docs/               decisions.md · evaluation-results.md
```
