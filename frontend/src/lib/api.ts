import { SseParser } from "./sse";

export interface SourceRef {
  path: string;
  start_line: number;
  end_line: number;
  symbol: string | null;
  heading_path: string[];
  url: string;
}

export interface Citation extends SourceRef {
  id: string;
  text: string;
}

export interface AnswerMetrics {
  model: string | null;
  cache_hit: boolean;
  degraded: boolean;
  timings_ms: Record<string, number>;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null;
  dropped_citations: string[];
}

export type Stage = "rewriting" | "retrieving" | "generating";

export type AnswerEvent =
  | { event: "status"; data: { stage: Stage } }
  | { event: "token"; data: { text: string } }
  | { event: "citations"; data: { citations: Citation[] } }
  | { event: "refusal"; data: { reason: string; closest_files: { path: string; url: string }[] } }
  | { event: "metrics"; data: AnswerMetrics }
  | { event: "error"; data: { message: string } };

export interface Message {
  role: "user" | "assistant";
  content: string;
}

export interface Info {
  repo: string;
  commit_sha: string;
  mode: string;
  answer_model: string;
  demo: boolean;
}

export interface Hit extends SourceRef {
  id: string;
  score: number;
}

export type StageName = "dense" | "bm25" | "fused" | "reranked";

export interface Inspection {
  mode: string;
  top_k: number;
  cache_hit: boolean;
  degraded: boolean;
  timings_ms: Record<string, number>;
  stages: Record<StageName, Hit[]>;
}

export interface SourceLines {
  first_line: number;
  lines: string[];
}

export interface Percentiles {
  count: number;
  p50: number;
  p95: number;
  p99: number;
}

export interface Stats {
  requests: number;
  statuses: Record<string, number>;
  cache_hit_rate: number | null;
  stages_ms: Record<string, Percentiles>;
  cost_usd: {
    total: number;
    mean_per_model_call_request: number | null;
    requests_with_unknown_cost: number;
  };
}

export interface EvalReport {
  created_at: string;
  split: string;
  unreviewed: number;
  questions: { total: number; answerable: number };
  models: { answer: string; judge: string };
  retrieval: Record<string, { average: Record<string, number> }>;
  answers: Record<string, Record<string, number | null>>;
}

export const getInfo = () => get<Info>("/info");
export const getLatestEvals = () => get<EvalReport | null>("/evals/latest");

export const getStats = (cacheHit: boolean | null) =>
  get<Stats>(cacheHit === null ? "/stats" : `/stats?cache_hit=${cacheHit}`);

export function getSource(ref: SourceRef): Promise<SourceLines> {
  const query = new URLSearchParams({
    path: ref.path,
    start: String(ref.start_line),
    end: String(ref.end_line),
  });
  return get<SourceLines>(`/source?${query}`);
}

export async function inspect(question: string): Promise<Inspection> {
  return (await post("/inspect", { question })).json();
}

export async function* ask(
  question: string,
  history: Message[],
  signal: AbortSignal,
): AsyncGenerator<AnswerEvent> {
  const response = await post("/ask", { question, history }, signal);
  const parser = new SseParser();
  const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader();
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return;
      for (const { event, data } of parser.feed(value)) {
        yield { event, data: JSON.parse(data) } as AnswerEvent;
      }
    }
  } finally {
    // Also runs when the caller stops early, and tells the server to stop generating.
    await reader.cancel().catch(() => {});
  }
}

async function get<T>(path: string): Promise<T> {
  return (await check(fetch(`/api${path}`))).json();
}

function post(path: string, body: unknown, signal?: AbortSignal): Promise<Response> {
  return check(
    fetch(`/api${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
  );
}

async function check(request: Promise<Response>): Promise<Response> {
  const response = await request;
  if (response.ok) return response;
  const body = await response.json().catch(() => null);
  if (typeof body?.detail === "string") throw new Error(body.detail);
  // The development proxy answers 500 or 502 when the API isn't running.
  if (response.status >= 500) throw new Error("The server isn't responding. Is `make serve` running?");
  throw new Error(`The request failed (${response.status}).`);
}
