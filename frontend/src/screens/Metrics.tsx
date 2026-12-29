import { type ReactNode, useCallback, useEffect, useState } from "react";
import { LatencyChart } from "../components/LatencyChart";
import { type EvalReport, getLatestEvals, getStats, type Stats } from "../lib/api";
import { cost, errorMessage, percent } from "../lib/format";

const FILTERS: [label: string, cacheHit: boolean | null][] = [
  ["All requests", null],
  ["Not cached", false],
  ["Cached", true],
];

export function Metrics() {
  const [cacheHit, setCacheHit] = useState<boolean | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [evals, setEvals] = useState<EvalReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    try {
      const [newStats, newEvals] = await Promise.all([getStats(cacheHit), getLatestEvals()]);
      setStats(newStats);
      setEvals(newEvals);
      setError(null);
    } catch (problem) {
      setError(errorMessage(problem));
    }
  }, [cacheHit]);

  useEffect(() => void load(), [load]);

  return (
    <div className="page">
      <div className="heading">
        <h1>Metrics</h1>
        <div className="filters" role="group" aria-label="Filter requests">
          {FILTERS.map(([label, value]) => (
            <button key={label} aria-pressed={cacheHit === value} onClick={() => setCacheHit(value)}>
              {label}
            </button>
          ))}
        </div>
        <button className="quiet" onClick={() => void load()}>
          Refresh
        </button>
      </div>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {stats && <Requests stats={stats} />}
      {stats && <Evals report={evals} />}
    </div>
  );
}

function Requests({ stats }: { stats: Stats }) {
  const unknown = stats.cost_usd.requests_with_unknown_cost;
  const { answered = 0, refused = 0, error = 0, cancelled = 0 } = stats.statuses;
  return (
    <>
      <div className="tiles">
        <Tile label="Requests" value={stats.requests.toLocaleString("en")}>
          {answered} answered, {refused} refused
          {error > 0 && `, ${error} failed`}
          {cancelled > 0 && `, ${cancelled} cancelled`}
        </Tile>
        <Tile
          label="Cost per query"
          value={
            stats.cost_usd.mean_per_model_call_request === null
              ? "–"
              : cost(stats.cost_usd.mean_per_model_call_request)
          }
        >
          Average of queries that used the model, at list price
        </Tile>
        <Tile label="Total cost" value={cost(stats.cost_usd.total)}>
          {unknown > 0 ? `Without ${unknown} of unknown cost` : "At list price"}
        </Tile>
        <Tile label="Cache hit rate" value={percent(stats.cache_hit_rate)}>
          Searches answered from the cache
        </Tile>
      </div>
      <section>
        <h2>Latency by stage</h2>
        {Object.keys(stats.stages_ms).length > 0 ? (
          <>
            <LatencyChart stages={stats.stages_ms} />
            {stats.requests < 100 && (
              <p className="muted note">
                Based on {stats.requests} requests. With fewer than 100, p99 is simply the slowest
                one.
              </p>
            )}
          </>
        ) : (
          <p className="muted">No requests yet. Ask a question first.</p>
        )}
      </section>
    </>
  );
}

function Tile({ label, value, children }: { label: string; value: string; children: ReactNode }) {
  return (
    <div className="tile">
      <span className="label">{label}</span>
      <strong>{value}</strong>
      <span className="muted">{children}</span>
    </div>
  );
}

function Evals({ report }: { report: EvalReport | null }) {
  if (!report) {
    return (
      <section>
        <h2>Latest evaluation</h2>
        <p className="muted">No results yet. Run `make eval`.</p>
      </section>
    );
  }
  const decimal = (value: number | undefined) => value?.toFixed(3) ?? "n/a";
  return (
    <section>
      <h2>Latest evaluation</h2>
      {report.unreviewed > 0 && (
        <p className="warning">
          <strong>⚠ Draft.</strong> {report.unreviewed} of {report.questions.total} questions
          haven't been checked by a person, so these numbers aren't final.
        </p>
      )}
      <div className="scroll">
        <table className="data">
          <thead>
            <tr>
              <th>Retrieval mode</th>
              <th className="figure">Recall@5</th>
              <th className="figure">Recall@10</th>
              <th className="figure">MRR</th>
              <th className="figure">nDCG@10</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(report.retrieval).map(([mode, { average }]) => (
              <tr key={mode}>
                <th scope="row">{mode}</th>
                <td className="figure">{percent(average["recall@5"])}</td>
                <td className="figure">{percent(average["recall@10"])}</td>
                <td className="figure">{decimal(average.mrr)}</td>
                <td className="figure">{decimal(average["ndcg@10"])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {Object.keys(report.answers).length > 0 && (
        <div className="scroll">
          <table className="data">
            <thead>
              <tr>
                <th>Answers</th>
                <th className="figure">Faithfulness</th>
                <th className="figure">Correctness</th>
                <th className="figure">Citation precision</th>
                <th className="figure">Refusal accuracy</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(report.answers).map(([mode, scores]) => (
                <tr key={mode}>
                  <th scope="row">{mode}</th>
                  <td className="figure">{percent(scores.faithfulness)}</td>
                  <td className="figure">{percent(scores.correctness)}</td>
                  <td className="figure">{percent(scores.citation_precision)}</td>
                  <td className="figure">{percent(scores.refusal_accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="muted note">
        {report.split} split, {report.questions.total} questions,{" "}
        {new Date(report.created_at).toLocaleDateString("en", { dateStyle: "medium" })}.
        {Object.keys(report.answers).length > 0 &&
          ` Answered by ${report.models.answer}, judged by ${report.models.judge}.`}
      </p>
    </section>
  );
}
