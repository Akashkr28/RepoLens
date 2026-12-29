import { useState } from "react";
import type { Percentiles } from "../lib/api";
import { duration } from "../lib/format";

const STAGES: [key: string, label: string][] = [
  ["rewrite", "Rewrite"],
  ["embed", "Embed"],
  ["dense", "Dense search"],
  ["bm25", "BM25 search"],
  ["fusion", "Fusion"],
  ["rerank", "Rerank"],
  ["retrieval", "Retrieval, all steps"],
  ["first_token", "First token"],
  ["generation", "Generation"],
  ["total", "Total"],
];
const POINTS = ["p50", "p95", "p99"] as const;
const TARGETS: Record<string, number> = { retrieval: 500, first_token: 2500 };

const WIDTH = 520;
const PADDING = 10;

/** Powers of ten that enclose all values, so stages from 1 ms to 1 minute fit on one axis. */
export function axisTicks(values: number[]): number[] {
  const low = Math.floor(Math.log10(Math.max(1, Math.min(...values))));
  const high = Math.ceil(Math.log10(Math.max(10, ...values)));
  return Array.from({ length: Math.max(high, low + 1) - low + 1 }, (_, i) => 10 ** (low + i));
}

export function position(ms: number, ticks: number[]): number {
  const low = Math.log10(ticks[0]!);
  const high = Math.log10(ticks.at(-1)!);
  const share = (Math.log10(Math.max(ms, ticks[0]!)) - low) / (high - low);
  return PADDING + share * (WIDTH - 2 * PADDING);
}

export function LatencyChart({ stages }: { stages: Record<string, Percentiles> }) {
  const [hovered, setHovered] = useState<string | null>(null);
  const rows = STAGES.filter(([key]) => stages[key]);
  const ticks = axisTicks(
    rows.flatMap(([key]) => [...POINTS.map((p) => stages[key]![p]), TARGETS[key] ?? 10]),
  );

  return (
    <div className="chart">
      <div className="legend">
        {POINTS.map((point) => (
          <span key={point}>
            <i className={`dot ${point}`} /> {point}
          </span>
        ))}
        <span>
          <i className="target" /> p95 target
        </span>
        <span className="muted">Log scale</span>
      </div>
      <table className="latency">
        <thead>
          <tr>
            <th>Stage</th>
            <th className="plot" aria-hidden="true">
              <svg viewBox={`0 0 ${WIDTH} 16`}>
                {ticks.map((tick) => (
                  <text key={tick} x={position(tick, ticks)} y={12} textAnchor="middle">
                    {tick < 1000 ? `${tick} ms` : `${tick / 1000} s`}
                  </text>
                ))}
              </svg>
            </th>
            {POINTS.map((point) => (
              <th key={point} className="figure">
                {point}
              </th>
            ))}
            <th className="figure">Requests</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([key, label]) => {
            const values = stages[key]!;
            const target = TARGETS[key];
            const x = (ms: number) => position(ms, ticks);
            return (
              <tr
                key={key}
                className={hovered === key ? "hovered" : undefined}
                onMouseEnter={() => setHovered(key)}
                onMouseLeave={() => setHovered(null)}
              >
                <th scope="row">{label}</th>
                <td className="plot" aria-hidden="true">
                  <svg viewBox={`0 0 ${WIDTH} 28`}>
                    {ticks.map((tick) => (
                      <line key={tick} className="grid" x1={x(tick)} x2={x(tick)} y1={0} y2={28} />
                    ))}
                    {target && (
                      <line className="target" x1={x(target)} x2={x(target)} y1={3} y2={25} />
                    )}
                    <line className="span" x1={x(values.p50)} x2={x(values.p99)} y1={14} y2={14} />
                    {/* Drawn from p99 to p50, so p50 stays visible where they overlap. */}
                    {[...POINTS].reverse().map((point) => (
                      <circle key={point} className={point} cx={x(values[point])} cy={14} r={5}>
                        <title>{`${label} ${point}: ${duration(values[point])}`}</title>
                      </circle>
                    ))}
                  </svg>
                </td>
                {POINTS.map((point) => (
                  <td key={point} className="figure">
                    {duration(values[point])}
                    {point === "p95" && target && (
                      <Verdict met={values.p95 < target} target={target} />
                    )}
                  </td>
                ))}
                <td className="figure muted">{values.count}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Verdict({ met, target }: { met: boolean; target: number }) {
  return (
    <small className={met ? "verdict met" : "verdict missed"}>
      {met ? "✓" : "✕"} target {duration(target)}
    </small>
  );
}
