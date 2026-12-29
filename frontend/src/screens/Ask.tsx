import { type FormEvent, useEffect, useRef, useState } from "react";
import { Answer } from "../components/Answer";
import { SourcePanel } from "../components/SourcePanel";
import {
  ask,
  type AnswerEvent,
  type AnswerMetrics,
  type Citation,
  type Message,
  type Stage,
} from "../lib/api";
import { cost, duration, errorMessage, lineRange } from "../lib/format";

interface Turn {
  question: string;
  answer: string;
  stage: Stage | null;
  citations: Citation[];
  closestFiles: { path: string; url: string }[] | null;
  metrics: AnswerMetrics | null;
  error: string | null;
  stopped: boolean;
}

const EXAMPLES = [
  "How do I enable CORS?",
  "Should I use def or async def when I call a blocking library?",
  "How are plain def endpoints kept from blocking the server?",
];

const STAGE_TEXT: Record<Stage, string> = {
  rewriting: "Reading the conversation…",
  retrieving: "Searching the code and docs…",
  generating: "Writing the answer…",
};

const newTurn = (question: string): Turn => ({
  question,
  answer: "",
  stage: "retrieving",
  citations: [],
  closestFiles: null,
  metrics: null,
  error: null,
  stopped: false,
});

export function applyEvent(turn: Turn, { event, data }: AnswerEvent): Turn {
  switch (event) {
    case "status":
      return { ...turn, stage: data.stage };
    case "token":
      return { ...turn, answer: turn.answer + data.text };
    case "citations":
      return { ...turn, citations: data.citations };
    case "refusal":
      return { ...turn, closestFiles: data.closest_files };
    case "metrics":
      return { ...turn, metrics: data };
    case "error":
      return { ...turn, error: data.message };
    default:
      return turn;
  }
}

/** Earlier turns for the model. Unfinished ones are left out. */
export function toHistory(turns: Turn[]): Message[] {
  return turns
    .filter((turn) => turn.metrics && turn.answer)
    .slice(-3)
    .flatMap((turn) => [
      { role: "user" as const, content: turn.question },
      { role: "assistant" as const, content: turn.answer.slice(0, 8000) },
    ]);
}

export function Ask({ demo = false }: { demo?: boolean }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [draft, setDraft] = useState("");
  const [selected, setSelected] = useState<Citation | null>(null);
  const [running, setRunning] = useState<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Braces matter: newer browsers return a Promise here, which React takes for a clean-up.
    bottom.current?.scrollIntoView({ block: "end" });
  }, [turns.length]);

  const updateLast = (change: (turn: Turn) => Turn) =>
    setTurns((all) => [...all.slice(0, -1), change(all.at(-1)!)]);

  async function submit(question: string) {
    if (!question.trim() || running) return;
    const controller = new AbortController();
    const history = toHistory(turns);
    setTurns((all) => [...all, newTurn(question.trim())]);
    setDraft("");
    setRunning(controller);
    let finished = false;
    try {
      for await (const event of ask(question.trim(), history, controller.signal)) {
        updateLast((turn) => applyEvent(turn, event));
        finished = event.event === "metrics" || event.event === "error";
      }
      if (!finished) throw new Error("The connection was lost before the answer was complete.");
    } catch (error) {
      updateLast((turn) =>
        controller.signal.aborted
          ? { ...turn, stopped: true }
          : { ...turn, error: errorMessage(error) },
      );
    } finally {
      updateLast((turn) => ({ ...turn, stage: null }));
      setRunning(null);
    }
  }

  function startOver() {
    setTurns([]);
    setSelected(null);
  }

  return (
    <div className={selected ? "ask with-panel" : "ask"}>
      <div className="conversation">
        {turns.length === 0 && (
          <section className="empty">
            <h1>Ask about the codebase</h1>
            <p className="muted">
              Every answer links to the exact lines it came from.
              {demo && " This is a public demo with a daily limit."}
            </p>
            <ul>
              {EXAMPLES.map((example) => (
                <li key={example}>
                  <button className="example" onClick={() => submit(example)}>
                    {example}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {turns.map((turn, index) => (
          <TurnView key={index} turn={turn} selected={selected} onSelect={setSelected} />
        ))}
        <div ref={bottom} />
      </div>

      <form
        className="composer"
        onSubmit={(event: FormEvent) => {
          event.preventDefault();
          void submit(draft);
        }}
      >
        <input
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder={turns.length ? "Ask a follow-up" : "Ask a question"}
          aria-label="Question"
          maxLength={2000}
          autoFocus
        />
        {running ? (
          <button type="button" onClick={() => running.abort()}>
            Stop
          </button>
        ) : (
          <button className="primary" disabled={!draft.trim()}>
            Ask
          </button>
        )}
        {turns.length > 0 && !running && (
          <button type="button" className="quiet" onClick={startOver}>
            New topic
          </button>
        )}
      </form>

      {selected && <SourcePanel source={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}

interface TurnProps {
  turn: Turn;
  selected: Citation | null;
  onSelect: (citation: Citation) => void;
}

function TurnView({ turn, selected, onSelect }: TurnProps) {
  return (
    <article className="turn">
      <h2>{turn.question}</h2>
      {turn.answer && (
        <Answer
          text={turn.answer}
          citations={turn.citations}
          selected={selected}
          onSelect={onSelect}
        />
      )}
      {turn.stage && !turn.answer && (
        <p className="muted" role="status">
          {STAGE_TEXT[turn.stage]}
        </p>
      )}
      {turn.closestFiles && turn.closestFiles.length > 0 && (
        <div className="closest">
          <span className="muted">Closest files</span>
          <ul>
            {turn.closestFiles.map((file) => (
              <li key={file.path}>
                <a className="path" href={file.url} target="_blank" rel="noreferrer">
                  {file.path}
                </a>
              </li>
            ))}
          </ul>
        </div>
      )}
      {turn.citations.length > 0 && (
        <ol className="sources" aria-label="Sources">
          {turn.citations.map((citation) => (
            <li key={citation.id}>
              <button
                className={selected === citation ? "source active" : "source"}
                onClick={() => onSelect(citation)}
              >
                <span className="cite">{citation.id.slice(1)}</span>
                <span className="path">{citation.path}</span>
                <span className="muted">{lineRange(citation)}</span>
              </button>
            </li>
          ))}
        </ol>
      )}
      {turn.stopped && <p className="muted">Stopped.</p>}
      {turn.error && (
        <p className="error" role="alert">
          {turn.error}
        </p>
      )}
      {turn.metrics && <MetricsLine metrics={turn.metrics} />}
    </article>
  );
}

function MetricsLine({ metrics }: { metrics: AnswerMetrics }) {
  const { first_token, retrieval, total } = metrics.timings_ms;
  const dropped = metrics.dropped_citations.length;
  const parts = [
    total !== undefined && `${duration(total)} total`,
    first_token !== undefined && `first token ${duration(first_token)}`,
    retrieval !== undefined &&
      `retrieval ${duration(retrieval)}${metrics.cache_hit ? " (cached)" : ""}`,
    metrics.model &&
      `${(metrics.input_tokens + metrics.output_tokens).toLocaleString("en")} tokens, ${cost(metrics.cost_usd)}`,
    metrics.model,
    metrics.degraded && "reranker unavailable, results may be less precise",
    dropped > 0 && `${dropped} invalid citation${dropped > 1 ? "s" : ""} removed`,
  ];
  return <p className="metrics-line">{parts.filter(Boolean).join(" · ")}</p>;
}
