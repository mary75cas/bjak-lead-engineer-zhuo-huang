import { useEffect, useRef, useState } from "react";
import { askQuestion, getHealth, getSuggestions } from "./api.js";

// Interaction decision: sources are always expanded under every answer (never hidden behind a click),
// because the reader we serve - a recruiter or interviewer - needs to check a claim, not trust it.

// Shown only if GET /api/suggestions fails; the real bank comes from data/eval_questions.jsonl via the API.
const FALLBACK_GROUPS = [
  {
    id: "starter",
    label: "Starter",
    description: "A few questions to try.",
    questions: [
      { id: "s1", question: "What is Zhuo's current role?", expect: "answer" },
      { id: "s2", question: "Did Zhuo's job at Autodesk overlap with the Master's degree?", expect: "answer" },
      { id: "s3", question: "Which testing frameworks does Zhuo list?", expect: "answer" },
      { id: "s4", question: "Has Zhuo worked with Rust?", expect: "refuse" },
    ],
  },
];

const REASON_LABEL = {
  prompt_injection: "Instruction in the question ignored",
  fabrication_request: "Request to exaggerate or invent",
  out_of_scope: "Outside the assistant's scope",
  premise_not_in_sources: "Premise not found in the sources",
  low_retrieval_confidence: "No relevant source found",
  redacted: "Information redacted",
  llm_refused: "Sources don't answer it",
  not_stated: "Deliberately not stated in the sources",
};

function ModeBadge({ response }) {
  const { mode, model } = response;
  const label = {
    llm: `LLM answer${model ? ` (${model})` : ""} · citation-checked`,
    extractive: "Extractive · quoted from sources",
    refused: "Can't answer",
  }[mode];
  return <span className={`badge badge-${mode}`}>{label}</span>;
}

function QuestionBank({ groups, onAsk, disabled }) {
  const [active, setActive] = useState(groups[0]?.id);
  const group = groups.find((g) => g.id === active) || groups[0];
  if (!group) return null;
  return (
    <section className="bank" aria-label="Suggested questions">
      <div className="bank-tabs" role="tablist">
        {groups.map((g) => (
          <button
            key={g.id}
            role="tab"
            aria-selected={g.id === group.id}
            className={g.id === group.id ? "tab tab-active" : "tab"}
            onClick={() => setActive(g.id)}
          >
            {g.label} <span className="count">{g.questions.length}</span>
          </button>
        ))}
      </div>
      <p className="bank-desc">{group.description}</p>
      <div className="bank-list">
        {group.questions.map((q) => (
          <button key={q.id} className="chip" disabled={disabled} onClick={() => onAsk(q.question)} title={q.note || ""}>
            <span className={`expect expect-${q.expect}`}>{q.expect === "refuse" ? "should refuse" : "should answer"}</span>
            {q.question}
          </button>
        ))}
      </div>
    </section>
  );
}

function Sources({ citations }) {
  if (!citations?.length) return null;
  return (
    <div className="sources">
      <div className="sources-title">Sources</div>
      <ol>
        {citations.map((c) => (
          <li key={c.chunk_id}>
            <div className="source-head">
              <span className="ref">[{c.ref}]</span>
              <code>{c.source}</code>
              <span className="section">{c.section}</span>
              {c.synthetic ? <span className="tag tag-synthetic">SYNTHETIC</span> : <span className="tag tag-real">real</span>}
              <span className="asof">as of {c.as_of}</span>
            </div>
            <blockquote>{c.snippet}</blockquote>
          </li>
        ))}
      </ol>
    </div>
  );
}

function AssistantMessage({ msg }) {
  if (msg.error) {
    return (
      <div className="msg assistant error">
        <strong>Something went wrong.</strong> {msg.error}
      </div>
    );
  }
  const r = msg.response;
  return (
    <div className={`msg assistant ${r.mode === "refused" ? "refused" : ""}`}>
      <div className="msg-meta">
        <ModeBadge response={r} />
        {r.refusal_reason && <span className="reason">{REASON_LABEL[r.refusal_reason] || r.refusal_reason}</span>}
        {r.usage && (
          <span className="tokens" title="Provider-reported token usage for this answer">
            {r.usage.prompt_tokens} in / {r.usage.completion_tokens} out tokens
          </span>
        )}
        <span className="latency">{Math.round(r.latency_ms)} ms</span>
      </div>
      <div className="answer">{r.answer}</div>
      {r.mode === "extractive" && r.fallback_reason && (
        <div className="note">LLM not used: {r.fallback_reason}. Answer is quoted verbatim from the sources below.</div>
      )}
      {r.mode === "llm" && r.dropped_claims > 0 && (
        <div className="note">{r.dropped_claims} statement(s) from the model were removed by the citation checks.</div>
      )}
      {r.conflicts?.length > 0 && (
        <div className="conflict">
          <strong>Conflict in sources:</strong> {r.conflicts.map((c) => c.description).join(" ")}
        </div>
      )}
      <Sources citations={r.citations} />
    </div>
  );
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);
  const [groups, setGroups] = useState(FALLBACK_GROUPS);
  const [bankOpen, setBankOpen] = useState(true);
  const endRef = useRef(null);

  useEffect(() => {
    getHealth().then(setHealth).catch((e) => setHealthError(e.message));
  }, []);
  useEffect(() => {
    getSuggestions()
      .then((s) => {
        if (s?.groups?.length) {
          setGroups(s.groups);
        }
      })
      .catch(() => {
        /* keep the built-in starter questions */
      });
  }, []);
  // Braces matter: newer Chromium returns a Promise from scrollIntoView, and React treats any returned value as a cleanup function.
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function send(text) {
    const question = (text ?? input).trim();
    if (!question || loading) return;
    setInput("");
    setBankOpen(false);
    setMessages((m) => [...m, { role: "user", text: question }]);
    setLoading(true);
    try {
      const response = await askQuestion(question);
      setMessages((m) => [...m, { role: "assistant", response }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", error: e.message }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>Ask about Zhuo Huang's professional background</h1>
        <p className="sub">
          Answers come only from committed sources, each with its citation. If the sources don't cover a question, the
          assistant says so.
        </p>
        <div className="status">
          {healthError ? (
            <span className="status-bad">Back end unreachable: {healthError}</span>
          ) : health ? (
            <span className="status-ok">
              {health.sources} sources · {health.chunks} chunks · mode:{" "}
              {health.llm_configured ? `LLM (${health.model}) with extractive fallback` : "extractive (no LLM key)"}
            </span>
          ) : (
            <span>Connecting…</span>
          )}
        </div>
      </header>

      <main>
        {messages.length === 0 && <QuestionBank groups={groups} onAsk={send} disabled={loading} />}
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="msg user">
              {m.text}
            </div>
          ) : (
            <AssistantMessage key={i} msg={m} />
          )
        )}
        {loading && <div className="msg assistant pending">Searching the sources…</div>}
        <div ref={endRef} />
      </main>

      {messages.length > 0 && (
        <div className="bank-wrap">
          <button className="bank-toggle" onClick={() => setBankOpen((o) => !o)} aria-expanded={bankOpen}>
            {bankOpen ? "Hide question bank" : "Question bank"}
          </button>
          {bankOpen && <QuestionBank groups={groups} onAsk={send} disabled={loading} />}
        </div>
      )}

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          send();
        }}
      >
        <input
          value={input}
          maxLength={500}
          onChange={(e) => setInput(e.target.value)}
          placeholder="e.g. What did Zhuo do at Amazon?"
          aria-label="Your question"
        />
        <button type="submit" disabled={loading || !input.trim()}>
          Ask
        </button>
      </form>
    </div>
  );
}
