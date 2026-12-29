import { type FormEvent, useState } from "react";
import { SourcePanel } from "../components/SourcePanel";
import { type Hit, inspect, type Inspection, type StageName } from "../lib/api";
import { duration, errorMessage, lineRange, placeName } from "../lib/format";

const COLUMNS: { stage: StageName; title: string; score: string; digits: number }[] = [
  { stage: "dense", title: "Dense", score: "cosine", digits: 3 },
  { stage: "bm25", title: "BM25", score: "BM25", digits: 1 },
  { stage: "fused", title: "Fused", score: "RRF", digits: 4 },
  { stage: "reranked", title: "Reranked", score: "cross-encoder", digits: 2 },
];
const TIMINGS = ["embed", "dense", "bm25", "fusion", "rerank", "retrieval"];

export function Inspector() {
  const [question, setQuestion] = useState("");
  const [result, setResult] = useState<Inspection | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [selected, setSelected] = useState<Hit | null>(null);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!question.trim() || loading) return;
    setLoading(true);
    setError(null);
    try {
      setResult(await inspect(question.trim()));
      setSelected(null);
    } catch (problem) {
      setError(errorMessage(problem));
    } finally {
      setLoading(false);
    }
  }

  const active = hovered ?? selected?.id ?? null;

  return (
    <div className="page">
      <h1>Retrieval inspector</h1>
      <p className="muted">
        See what each search stage returns and in which order. This doesn't call the language model.
      </p>
      <form className="search" onSubmit={submit}>
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Search the code and docs"
          aria-label="Question"
          maxLength={2000}
          autoFocus
        />
        <button className="primary" disabled={!question.trim() || loading}>
          {loading ? "Searching…" : "Inspect"}
        </button>
      </form>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {result && (
        <>
          <p className="metrics-line">
            {TIMINGS.filter((stage) => result.timings_ms[stage] !== undefined)
              .map((stage) => `${stage} ${duration(result.timings_ms[stage]!)}`)
              .join(" · ")}
            {result.cache_hit && " (cached)"}
          </p>
          {result.degraded && (
            <p className="warning">
              The reranker is unavailable, so the model gets the first fused results instead.
            </p>
          )}
          <div className="columns">
            {COLUMNS.map((column) => (
              <Column
                key={column.stage}
                {...column}
                hits={result.stages[column.stage]}
                // The model only sees the first few results of the last stage.
                used={column.stage === (result.degraded ? "fused" : "reranked") ? result.top_k : 0}
                previous={column.stage === "reranked" ? result.stages.fused : null}
                active={active}
                onHover={setHovered}
                onSelect={setSelected}
              />
            ))}
          </div>
        </>
      )}
      {selected && (
        <div className="overlay">
          <SourcePanel source={selected} onClose={() => setSelected(null)} />
        </div>
      )}
    </div>
  );
}

interface ColumnProps {
  title: string;
  score: string;
  digits: number;
  hits: Hit[];
  used: number;
  previous: Hit[] | null;
  active: string | null;
  onHover: (id: string | null) => void;
  onSelect: (hit: Hit) => void;
}

function Column(props: ColumnProps) {
  const { title, score, digits, hits, used, previous, active, onHover, onSelect } = props;
  return (
    <section className="column" aria-label={title}>
      <header>
        <h2>{title}</h2>
        <span className="muted">{score}</span>
      </header>
      {hits.length === 0 && <p className="muted pad">No results</p>}
      <ol>
        {hits.map((hit, index) => {
          const classes = ["hit"];
          if (hit.id === active) classes.push("active");
          if (index === used - 1) classes.push("cutoff");
          return (
            <li key={hit.id} className={classes.join(" ")}>
              <button
                onMouseEnter={() => onHover(hit.id)}
                onMouseLeave={() => onHover(null)}
                onFocus={() => onHover(hit.id)}
                onBlur={() => onHover(null)}
                onClick={() => onSelect(hit)}
              >
                <span className="rank">{index + 1}</span>
                <span className="where">
                  <span className="name">{placeName(hit)}</span>
                  <span className="path muted" title={hit.path}>
                    {hit.path.split("/").slice(-2).join("/")}:{lineRange(hit)}
                  </span>
                </span>
                <span className="score">
                  {hit.score.toFixed(digits)}
                  {previous && <Move from={rankOf(previous, hit.id)} to={index + 1} />}
                </span>
              </button>
              {index === used - 1 && <p className="cutoff-label">↑ Given to the model</p>}
            </li>
          );
        })}
      </ol>
    </section>
  );
}

const rankOf = (hits: Hit[], id: string) => hits.findIndex((hit) => hit.id === id) + 1;

/** How far reranking moved a result from its fused position. */
export function Move({ from, to }: { from: number; to: number }) {
  if (from === 0 || from === to) return <small className="muted">=</small>;
  const places = Math.abs(from - to);
  const up = from > to;
  return (
    <small className="muted" aria-label={`${up ? "up" : "down"} ${places}`}>
      {up ? "▲" : "▼"}
      {places}
    </small>
  );
}
