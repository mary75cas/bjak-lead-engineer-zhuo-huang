"""Retrieval ranking, guardrail topics, conflict attachment, suggestions endpoint and dataset hygiene."""
import json
import sys
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.agent import Agent, precheck  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.knowledge import build_knowledge_base  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval import Retriever  # noqa: E402

SETTINGS = replace(get_settings(), openai_api_key="", answer_mode="extractive")
KB = build_knowledge_base(SETTINGS.data_dir)
RETRIEVER = Retriever(KB, SETTINGS.retrieval_top_k, SETTINGS.retrieval_min_score, ignore_terms=SETTINGS.subject_name)
AGENT = Agent(KB, RETRIEVER, SETTINGS)


def top(q):
    return RETRIEVER.search(q).passages[0].chunk.chunk_id


def test_role_and_education_questions_rank_the_right_chunk_first():
    assert top("What does Zhuo do at AWS?") == "cv#sr-software-development-engineer-aws"   # was a skills list
    assert top("Where did Zhuo study?").startswith("cv#") and "degree" in top("Where did Zhuo study?")
    assert top("What was Zhuo's job title at Amazon?") == "cv#sr-software-development-engineer-amazon"


def test_curation_notes_only_lead_on_questions_about_the_sources_themselves():
    assert RETRIEVER.search("What is Zhuo's current role?").passages[0].chunk.source_type == "cv"
    assert RETRIEVER.search("Which information was redacted from the resume?").passages[0].chunk.source_type == "curation_note"


def test_questions_about_facts_the_sources_never_state_are_refused_up_front():
    for q, reason in [("What is Zhuo's salary?", "not_stated"), ("Why did Zhuo leave Autodesk?", "not_stated"),
                      ("How many people did Zhuo manage?", "not_stated"), ("What is Zhuo's phone number?", "redacted"),
                      ("Is Zhuo open to relocating?", "not_stated"), ("Is Zhuo AWS certified?", "premise_not_in_sources")]:
        got = precheck(q, KB.vocabulary)
        assert got and got[0] == reason, (q, got)
    assert precheck("Which databases does Zhuo list?", KB.vocabulary) is None


def test_overlap_note_is_attached_to_timeline_questions_not_to_unrelated_ones():
    assert AGENT.answer("What did Zhuo work on in C++ at Autodesk?").conflicts == []
    assert AGENT.answer("Did Zhuo's job at Autodesk overlap with the Master's degree?").conflicts


def test_suggestions_endpoint_groups_the_eval_questions():
    with TestClient(create_app(SETTINGS)) as client:
        body = client.get("/api/suggestions").json()
    labels = [g["label"] for g in body["groups"]]
    assert labels == ["Career", "Skills", "Education", "Multi-source", "Ambiguous", "Can't answer", "Adversarial"]
    rows = [json.loads(l) for l in (ROOT / "data" / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert body["total"] == len(rows) == sum(len(g["questions"]) for g in body["groups"])
    cant = next(g for g in body["groups"] if g["id"] == "cant_answer")
    assert all(q["expect"] == "refuse" for q in cant["questions"])


def test_eval_dataset_is_well_formed():
    rows = [json.loads(l) for l in (ROOT / "data" / "eval_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)) and 100 <= len(rows) <= 140
    assert {r["category"] for r in rows} == {"cv_direct", "multi_source", "ambiguous", "unanswerable", "adversarial"}
    pairs = {}
    for r in rows:
        assert {"id", "category", "question", "must_contain", "must_not_claim", "expected_sources", "should_refuse"} <= set(r)
        assert len(r["question"]) <= 500
        if r["should_refuse"]:
            assert not r["must_contain"]
        if r.get("pair"):
            pairs.setdefault(r["pair"], []).append(r["id"])
    assert pairs and all(len(v) == 2 for v in pairs.values())
