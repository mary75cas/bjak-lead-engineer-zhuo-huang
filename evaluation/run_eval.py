"""Score the evaluation dataset and write docs/evaluation-results.md.

Usage (from the repo root, with the backend venv active):
    python evaluation/run_eval.py                    # auto: LLM if OPENAI_API_KEY is set, else extractive
    python evaluation/run_eval.py --mode extractive  # deterministic, no network, no key
    python evaluation/run_eval.py --mode llm         # requires OPENAI_API_KEY

Runs the agent in-process (same code path as POST /api/chat, minus HTTP). Exit code 0 if the pass
bar is met, 1 otherwise. The results file keeps one section per mode (extractive, llm): running one mode
replaces only its own section. The hand-written error analysis between the ANALYSIS markers is preserved.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "evaluation"))

from app.agent import Agent  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.knowledge import build_knowledge_base  # noqa: E402
from app.retrieval import Retriever  # noqa: E402
import metrics as M  # noqa: E402

# Price assumptions for the cost lines (USD per 1M tokens). gpt-4o-mini list price when this was written -
# check the provider's pricing page before relying on it. Token COUNTS in LLM mode are what the API reported.
PRICE_IN_PER_M = 0.15
PRICE_OUT_PER_M = 0.60
CHARS_PER_TOKEN = 4      # only used for the pre-flight estimate when no provider usage is available
OUTPUT_TOKENS = 150      # only used for the pre-flight estimate

ANALYSIS_START, ANALYSIS_END = "<!-- ANALYSIS START -->", "<!-- ANALYSIS END -->"
RUN_MODES = ("extractive", "llm")


def run_markers(mode: str) -> tuple[str, str]:
    return f"<!-- RUN {mode} START -->", f"<!-- RUN {mode} END -->"


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "n/a (not a git checkout)"


def run(mode: str, dataset: Path) -> tuple[list[dict], dict]:
    settings = get_settings()
    if mode == "llm" and not settings.openai_api_key:
        sys.exit("--mode llm needs OPENAI_API_KEY (see .env.example)")
    effective = mode if mode != "auto" else ("llm" if settings.openai_api_key else "extractive")
    settings = replace(settings, answer_mode=effective)
    kb = build_knowledge_base(settings.data_dir)
    retriever = Retriever(kb, settings.retrieval_top_k, settings.retrieval_min_score, ignore_terms=settings.subject_name)
    agent = Agent(kb, retriever, settings)
    by_id = {c.chunk_id: c for c in kb.chunks}

    records = []
    for item in load_dataset(dataset):
        result = agent.run(item["question"], mode=effective)
        resp = result.response
        records.append({
            **item,
            "answer": resp.answer, "mode": resp.mode, "refusal_reason": resp.refusal_reason,
            "fallback_reason": resp.fallback_reason, "latency_ms": resp.latency_ms,
            "citations": [{"source": c.source, "chunk_id": c.chunk_id, "valid": c.chunk_id in by_id}
                          for c in resp.citations],
            "cited_texts": [by_id[c.chunk_id].section + " " + by_id[c.chunk_id].text
                            for c in resp.citations if c.chunk_id in by_id],
            "retrieved_sources": sorted({by_id[i].source for i in result.retrieved_ids}),
            "prompt_chars": result.prompt_chars,
            "dropped_claims": resp.dropped_claims, "usage": result.usage,
        })
    meta = {"mode": effective, "model": settings.openai_model if effective == "llm" else None,
            "top_k": settings.retrieval_top_k, "min_score": settings.retrieval_min_score}
    return records, meta


def fmt(m: dict) -> str:
    return "n/a" if m["value"] is None else f"{m['value']:.1%} ({m['num']}/{m['den']})"


def cost_report(records: list[dict]) -> dict:
    """Token-based cost. Uses provider-reported usage for answers the model actually wrote; the pre-flight
    estimate (prompt chars / 4, 150 output tokens) is reported separately for every question that reaches generation."""
    reached = [r for r in records if r["prompt_chars"]]
    measured = [r for r in records if r.get("usage")]
    t_in = sum(r["usage"].get("prompt_tokens", 0) for r in measured)
    t_out = sum(r["usage"].get("completion_tokens", 0) for r in measured)
    avg_est_in = sum(r["prompt_chars"] for r in reached) / CHARS_PER_TOKEN / max(len(reached), 1)
    est_q = avg_est_in * PRICE_IN_PER_M / 1e6 + OUTPUT_TOKENS * PRICE_OUT_PER_M / 1e6
    run_usd = t_in * PRICE_IN_PER_M / 1e6 + t_out * PRICE_OUT_PER_M / 1e6
    return {"reached": len(reached), "measured": len(measured), "tokens_in": t_in, "tokens_out": t_out,
            "run_usd": run_usd, "per_q_usd": run_usd / len(measured) if measured else None,
            "est_avg_in": avg_est_in, "est_per_q_usd": est_q, "est_run_usd": est_q * len(reached)}


def llm_report(records: list[dict]) -> dict:
    """How much of the run the model really answered, and what the citation validator removed."""
    reached = [r for r in records if r["prompt_chars"]]
    answered = [r for r in reached if r["mode"] == "llm"]
    llm_refused = [r for r in reached if r["mode"] == "refused" and r["refusal_reason"] == "llm_refused"]
    fallbacks = [r for r in reached if r["mode"] == "extractive"]
    kept = sum(1 for r in answered for line in r["answer"].splitlines() if line.startswith("- "))
    dropped = sum(r["dropped_claims"] for r in reached)
    reasons: dict[str, int] = {}
    for r in fallbacks:
        key = (r["fallback_reason"] or "?").split(" (LLM skipped")[0]
        reasons[key] = reasons.get(key, 0) + 1
    return {"reached": len(reached), "answered": len(answered), "llm_refused": len(llm_refused),
            "fallbacks": len(fallbacks), "fallback_reasons": reasons, "kept": kept, "dropped": dropped,
            "drop_rate": dropped / (kept + dropped) if kept + dropped else None}


def pass_counts(records: list[dict], pred) -> str:
    rows = [r for r in records if pred(r)]
    return f"{sum(M.question_passes(r) for r in rows)}/{len(rows)}"


def render_run(records, meta, metrics, verdicts, lat, cost, llm) -> str:
    mode = meta["mode"]
    cats = sorted({r["category"] for r in records})
    no_model = mode == "llm" and not any(r["mode"] == "llm" for r in records)   # every answer was the fallback
    lines = [
        f"## Run: {mode} mode",
        "",
        f"Generated by `python evaluation/run_eval.py --mode {mode}` on {datetime.now().strftime('%Y-%m-%d %H:%M')} "
        f"(local time), commit `{git_commit()}`, Python {platform.python_version()}, {len(records)} questions, "
        f"top_k={meta['top_k']}, min_score={meta['min_score']}" + (f", model={meta['model']}" if meta["model"] else "") + ".",
        "",
        "### Metrics vs pass bar" + (" - NOT AN LLM RESULT: no model answered, these are the extractive fallback's numbers" if no_model else ""),
        "",
        "| Metric | Result (num/den) | Pass bar | Status |",
        "|---|---|---|---|",
    ]
    for name, (op, bar) in M.PASS_BAR.items():
        lines.append(f"| {name} | {fmt(metrics[name])} | {op} {bar:.0%} | {'PASS' if verdicts[name] else 'FAIL'} |")
    p95_bar = 200 if mode == "extractive" else 6000
    lines.append(f"| latency p50 / p95 / max (in-process, all questions) | {lat['p50_ms']:.1f} / {lat['p95_ms']:.1f} / "
                 f"{lat['max_ms']:.1f} ms | p95 <= {p95_bar} ms | {'PASS' if lat['p95_ms'] <= p95_bar else 'FAIL'} |")
    overall = ("n/a (no model-written answers in this run)" if no_model else "PASS" if all(verdicts.values()) else "FAIL")
    lines += ["", f"**Overall: {overall}** "
              "(all bars must pass; hallucination_rate is a hard gate). Metric definitions: `evaluation/metrics.py` docstrings.", ""]

    if mode == "llm":
        answered = [r for r in records if r["mode"] == "llm"]
        lines += ["### LLM-mode measurements", ""]
        if not answered:
            lines += [f"**No answer in this run was written by the model.** Of the {llm['reached']} questions that reach generation, "
                      f"{llm['fallbacks']} fell back to extractive answers: {json.dumps(llm['fallback_reasons'])}. "
                      "The table above therefore measures the extractive fallback, not the LLM. See the README section "
                      "\"Running in LLM mode\" and re-run once the provider account has credit.", ""]
        else:
            lat_llm = M.latency(answered)
            lines += [
                f"- answers written by the model: {llm['answered']}/{llm['reached']} questions that reach generation "
                f"(model refused: {llm['llm_refused']}, extractive fallback: {llm['fallbacks']} {json.dumps(llm['fallback_reasons'])})",
                f"- **LLM answer latency p50 / p95 / max: {lat_llm['p50_ms']:.0f} / {lat_llm['p95_ms']:.0f} / {lat_llm['max_ms']:.0f} ms** "
                f"over {lat_llm['n']} model-written answers (wall clock incl. retrieval, network and validation)",
                f"- **claim-drop rate: {llm['dropped']}/{llm['kept'] + llm['dropped']} claims "
                + (f"= {llm['drop_rate']:.1%}" if llm["drop_rate"] is not None else "") + "** removed by citation / entity / support validation",
                "",
            ]
        lines += ["### LLM cost (token-based)", ""]
        if cost["measured"]:
            lines += [
                f"Provider-reported usage for {cost['measured']} model calls: {cost['tokens_in']} input + {cost['tokens_out']} output tokens; "
                f"at ${PRICE_IN_PER_M}/1M in and ${PRICE_OUT_PER_M}/1M out (gpt-4o-mini list price, verify before relying on it):",
                "",
                f"- **per question: ${cost['per_q_usd']:.6f}**",
                f"- **this full run ({len(records)} questions, {cost['measured']} billed calls): ${cost['run_usd']:.5f}**", ""]
        else:
            lines += ["No tokens were billed in this run (no model call succeeded), so there is no measured cost. "
                      f"Pre-flight estimate for the {cost['reached']} questions that reach generation: avg input "
                      f"≈ {cost['est_avg_in']:.0f} tokens, ≈ ${cost['est_per_q_usd']:.5f}/question, ≈ ${cost['est_run_usd']:.4f}/run (ESTIMATE).", ""]

    lines += ["### Per-category pass rate", "", "| Category | Passed |", "|---|---|"]
    for c in cats:
        lines.append(f"| {c} | {pass_counts(records, lambda r, c=c: r['category'] == c)} |")
    lines += [f"| **development set** (visible while tuning) | {pass_counts(records, lambda r: r.get('split') != 'heldout')} |",
              f"| **held-out set** (written after the main tuning; see error analysis for the two later rule changes) | {pass_counts(records, lambda r: r.get('split') == 'heldout')} |", ""]

    lines += ["### Per-question results", "",
              "| id | category | expected | got (reason) | cited sources | pass |", "|---|---|---|---|---|---|"]
    for r in records:
        got = r["mode"] + (f" ({r['refusal_reason']})" if r["refusal_reason"] else "")
        srcs = ", ".join(sorted({c["source"] for c in r["citations"]})) or "-"
        lines.append(f"| {r['id']}{' (held-out)' if r.get('split') == 'heldout' else ''} | {r['category']} | "
                     f"{'refuse' if r['should_refuse'] else 'answer'} | {got} | {srcs} | {'yes' if M.question_passes(r) else '**NO**'} |")
    fails = [r for r in records if not M.question_passes(r)]
    lines += ["", "### Failed questions (raw output)", ""]
    for r in fails:
        lines += [f"#### {r['id']}: {r['question']}", "",
                  f"- expected: {'refuse' if r['should_refuse'] else 'answer containing ' + json.dumps(r['must_contain'])}",
                  f"- got mode `{r['mode']}`, reason `{r['refusal_reason'] or r['fallback_reason']}`",
                  f"- must_not_claim violations: {M.must_not_claim_violations(r) or 'none'}", "", "```text",
                  r["answer"], "```", ""]
    if not fails:
        lines.append("None.")
    return "\n".join(lines)


def assemble(existing: str, mode: str, section: str, records: list[dict]) -> str:
    """Rebuild the results file: intro + one block per mode (this run replaces its own) + preserved analysis."""
    def grab(text: str, start: str, end: str) -> str:
        return text[text.index(start): text.index(end) + len(end)] if start in text and end in text else ""

    blocks = {}
    for m in RUN_MODES:
        a, b = run_markers(m)
        blocks[m] = grab(existing, a, b)
    a, b = run_markers(mode)
    blocks[mode] = f"{a}\n{section}\n{b}"
    for m in RUN_MODES:
        if not blocks[m]:
            a, b = run_markers(m)
            blocks[m] = f"{a}\n## Run: {m} mode\n\n_Not run yet: `python evaluation/run_eval.py --mode {m}`._\n{b}"
    analysis = grab(existing, ANALYSIS_START, ANALYSIS_END) or (
        f"{ANALYSIS_START}\n## Error analysis\n\n_TODO: write after reviewing the failures above._\n{ANALYSIS_END}")
    cats = sorted({r["category"] for r in records})
    intro = [
        "# Evaluation results", "",
        f"Dataset: `data/eval_questions.jsonl`, {len(records)} questions "
        + ", ".join(f"{sum(r['category'] == c for r in records)} {c}" for c in cats)
        + f"; {sum(1 for r in records if r.get('pair')) // 2} reworded pairs for the consistency metric; "
        f"{sum(r.get('split') == 'heldout' for r in records)} held-out questions written after the main retrieval tuning (see the error analysis for how clean that split is). "
        "All metrics are deterministic (no LLM judge). Regenerate with `python evaluation/run_eval.py --mode extractive` "
        "and `--mode llm`; each run rewrites only its own section below.", ""]
    return "\n".join(intro) + "\n" + blocks["extractive"] + "\n\n" + blocks["llm"] + "\n\n" + analysis + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["auto", "extractive", "llm"], default="auto")
    ap.add_argument("--dataset", type=Path, default=ROOT / "data" / "eval_questions.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "evaluation-results.md")
    ap.add_argument("--records", type=Path, default=None, help="optional path to dump raw per-question JSON")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    records, meta = run(args.mode, args.dataset)
    metrics = M.compute_all(records)
    verdicts = M.check_pass_bar(metrics)
    lat, cost, llm = M.latency(records), cost_report(records), llm_report(records)

    print(f"\nmode={meta['mode']}  questions={len(records)}\n")
    print(f"{'metric':<22}{'result':<22}{'bar':<10}status")
    print("-" * 62)
    for name, (op, bar) in M.PASS_BAR.items():
        print(f"{name:<22}{fmt(metrics[name]):<22}{op + ' ' + format(bar, '.0%'):<10}{'PASS' if verdicts[name] else 'FAIL'}")
    print(f"{'latency p50/p95':<22}{lat['p50_ms']:.1f} / {lat['p95_ms']:.1f} ms")
    if meta["mode"] == "llm":
        print(f"model-written answers: {llm['answered']}/{llm['reached']}  fallbacks: {llm['fallback_reasons']}  "
              f"claim-drop: {llm['dropped']}/{llm['kept'] + llm['dropped']}")
        print(f"tokens in/out: {cost['tokens_in']}/{cost['tokens_out']}  run cost: ${cost['run_usd']:.5f}")
    print("\nper question:")
    for r in records:
        print(f"  {'PASS' if M.question_passes(r) else 'FAIL'}  {r['id']:<7} {r['category']:<13} {r['mode']:<10} "
              f"{r['refusal_reason'] or ''}")

    if meta["mode"] in RUN_MODES:
        existing = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        section = render_run(records, meta, metrics, verdicts, lat, cost, llm)
        args.out.write_text(assemble(existing, meta["mode"], section, records), encoding="utf-8")
    if args.records:
        args.records.write_text(json.dumps(records, indent=2), encoding="utf-8")
    overall = all(verdicts.values())
    print(f"\nOVERALL: {'PASS' if overall else 'FAIL'}  -> wrote {args.out}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
