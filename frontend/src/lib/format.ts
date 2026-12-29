import type { SourceRef } from "./api";

export function duration(ms: number): string {
  if (ms < 1) return "<1 ms";
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 10_000 ? 2 : 1)} s`;
}

export function cost(usd: number | null): string {
  if (usd === null) return "unknown";
  if (usd === 0) return "$0";
  return usd < 0.01 ? `$${usd.toFixed(5)}` : `$${usd.toFixed(3)}`;
}

export const percent = (share: number | null | undefined) =>
  share == null ? "n/a" : `${(share * 100).toFixed(1)}%`;

export const lineRange = (ref: SourceRef) =>
  ref.start_line === ref.end_line ? `${ref.start_line}` : `${ref.start_line}–${ref.end_line}`;

/** The function, class or heading that a chunk belongs to. */
export const placeName = (ref: SourceRef) =>
  ref.symbol ?? ref.heading_path.at(-1) ?? "module level";

export const errorMessage = (error: unknown) =>
  error instanceof Error ? error.message : String(error);
