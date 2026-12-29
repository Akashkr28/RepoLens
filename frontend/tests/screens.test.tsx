import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { App } from "../src/App";
import { axisTicks, position } from "../src/components/LatencyChart";

const REF = {
  path: "docs/cors.md",
  start_line: 3,
  end_line: 4,
  symbol: null,
  heading_path: ["CORS"],
  url: "https://github.com/o/r/blob/x/docs/cors.md#L3-L4",
};
const METRICS = {
  model: "test-model",
  cache_hit: false,
  degraded: true,
  timings_ms: { retrieval: 400, first_token: 900, total: 1500 },
  input_tokens: 1000,
  output_tokens: 50,
  cost_usd: 0.0009,
  dropped_citations: ["c9"],
};
const STATS = {
  requests: 12,
  statuses: { answered: 10, refused: 2 },
  cache_hit_rate: 0.25,
  stages_ms: {
    fusion: { count: 9, p50: 0.4, p95: 1, p99: 1 },
    retrieval: { count: 12, p50: 380, p95: 502, p99: 546 },
    first_token: { count: 10, p50: 1400, p95: 2100, p99: 9000 },
  },
  cost_usd: { total: 0.01, mean_per_model_call_request: 0.0009, requests_with_unknown_cost: 1 },
};
const EVALS = {
  created_at: "2026-12-28T18:05:31+00:00",
  split: "dev",
  unreviewed: 20,
  questions: { total: 20, answerable: 17 },
  models: { answer: "a", judge: "j" },
  retrieval: { dense: { average: { "recall@5": 0.794, "recall@10": 0.853, mrr: 0.5, "ndcg@10": 0.6 } } },
  answers: {},
};

const sse = (events: [string, unknown][]) =>
  events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join("");

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

let answers: (() => Response)[];
let requests: { path: string; body: any }[];
let sourceResponse: () => Response;

beforeEach(() => {
  // As in current browsers. Returning this from an effect would crash React.
  Element.prototype.scrollIntoView = (() => Promise.resolve()) as any;
  window.location.hash = "";
  requests = [];
  answers = [];
  sourceResponse = () => json({ first_line: 1, lines: ["one", "two", "three", "four", "five"] });
  vi.stubGlobal("fetch", async (url: string, options?: RequestInit) => {
    const path = url.replace("/api", "");
    requests.push({ path, body: options?.body ? JSON.parse(options.body as string) : null });
    if (path === "/ask") return answers.shift()!();
    if (path.startsWith("/source")) return sourceResponse();
    if (path.startsWith("/stats")) return json(STATS);
    if (path === "/evals/latest") return json(EVALS);
    if (path === "/info") return json({ repo: "o/r", commit_sha: "abcdef123", mode: "hybrid" });
    if (path === "/inspect") {
      const hit = (id: string, score: number) => ({ ...REF, id, score, symbol: `name_${id}` });
      const [a, b, c] = [hit("a", 0.9), hit("b", 0.8), hit("c", 0.7)];
      return json({
        mode: "hybrid_rerank",
        top_k: 2,
        cache_hit: false,
        timings_ms: { embed: 12, rerank: 380 },
        stages: { dense: [a], bm25: [b], fused: [a, b, c], reranked: [c, a, b] },
      });
    }
    return json(null, 404);
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

const ANSWER: [string, unknown][] = [
  ["status", { stage: "retrieving" }],
  ["token", { text: "Use CORS" }],
  ["token", { text: "Middleware [c2]." }],
  ["citations", { citations: [{ ...REF, id: "c2", text: "cited a\ncited b" }] }],
  ["metrics", METRICS],
];

async function askQuestion(text: string) {
  await userEvent.type(screen.getByLabelText("Question"), `${text}{Enter}`);
}

test("streams an answer and opens the cited lines", async () => {
  answers = [() => new Response(sse(ANSWER))];
  render(<App />);
  await askQuestion("How?");
  await screen.findByText(/1,050 tokens, \$0.00090/);
  expect(screen.getByText(/1 invalid citation removed/)).toBeTruthy();
  expect(screen.getByText(/reranker unavailable/)).toBeTruthy();

  await userEvent.click(screen.getByRole("button", { name: "Source 2: docs/cors.md" }));
  const panel = await screen.findByRole("complementary", { name: "Source" });
  await within(panel).findByText("three");
  const cited = [...panel.querySelectorAll(".cited code")].map((line) => line.textContent);
  expect(cited).toEqual(["three", "four"]);

  await userEvent.keyboard("{Escape}");
  expect(screen.queryByRole("complementary")).toBeNull();
});

test("shows the cited text when the file can't be loaded", async () => {
  sourceResponse = () => json({ detail: "gone" }, 404);
  answers = [() => new Response(sse(ANSWER))];
  render(<App />);
  await askQuestion("How?");
  await userEvent.click(await screen.findByRole("button", { name: "Source 2: docs/cors.md" }));
  expect(await screen.findByText("cited b")).toBeTruthy();
});

test("a follow-up sends the conversation so far", async () => {
  answers = [() => new Response(sse(ANSWER)), () => new Response(sse(ANSWER))];
  render(<App />);
  await askQuestion("First?");
  await screen.findByText(/tokens/);
  await askQuestion("And then?");
  await waitFor(() => expect(screen.getAllByText(/tokens/)).toHaveLength(2));
  const [first, second] = requests.filter((request) => request.path === "/ask");
  expect(first!.body.history).toEqual([]);
  expect(second!.body.history).toEqual([
    { role: "user", content: "First?" },
    { role: "assistant", content: "Use CORSMiddleware [c2]." },
  ]);
});

test("a refusal lists the closest files", async () => {
  const files = [{ path: "docs/a.md", url: "https://github.com/a" }];
  answers = [
    () =>
      new Response(
        sse([
          ["token", { text: "I couldn't find this in the indexed sources." }],
          ["refusal", { reason: "weak_evidence", closest_files: files }],
          ["metrics", { ...METRICS, model: null }],
        ]),
      ),
  ];
  render(<App />);
  await askQuestion("Bread?");
  expect((await screen.findByRole("link", { name: "docs/a.md" })).getAttribute("href")).toBe(
    "https://github.com/a",
  );
});

test.each([
  ["an error event", () => new Response(sse([["error", { message: "No API key." }]])), "No API key."],
  ["a dropped connection", () => new Response(sse(ANSWER.slice(0, 2))), /connection was lost/],
  ["a server that is down", () => new Response("", { status: 502 }), /isn't responding/],
])("explains %s", async (_, response, message) => {
  answers = [response];
  render(<App />);
  await askQuestion("How?");
  expect((await screen.findByRole("alert")).textContent).toMatch(message);
  expect(screen.getByRole("button", { name: "Ask" })).toBeTruthy();
});

test("stopping keeps the text and isn't an error", async () => {
  const text = new TextEncoder().encode(sse(ANSWER.slice(0, 2)));
  answers = [
    // Never closes, like a model that is still writing.
    () => new Response(new ReadableStream({ start: (controller) => controller.enqueue(text) })),
  ];
  vi.stubGlobal(
    "fetch",
    ((original) => async (url: string, options?: RequestInit) => {
      const response = await original(url, options);
      if (!options?.signal) return response;
      const source = response.body!.getReader();
      const body = new ReadableStream({
        start: (c) => options.signal!.addEventListener("abort", () => c.error(new Error("aborted"))),
        pull: async (c) => {
          const { value } = await source.read();
          if (value) c.enqueue(value);
        },
      });
      return new Response(body);
    })(globalThis.fetch as any),
  );
  render(<App />);
  await askQuestion("How?");
  await screen.findByText("Use CORS");
  await userEvent.click(screen.getByRole("button", { name: "Stop" }));
  expect(await screen.findByText("Stopped.")).toBeTruthy();
  expect(screen.getByText("Use CORS")).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
});

test("the inspector shows all stages, movement and the cut-off", async () => {
  window.location.hash = "#/inspector";
  render(<App />);
  const page = (await screen.findByText("Retrieval inspector")).parentElement!;
  await userEvent.type(within(page).getByLabelText("Question"), "cors{Enter}");
  const reranked = await screen.findByRole("region", { name: "Reranked" });
  const rows = within(reranked).getAllByRole("listitem");
  expect(rows.map((row) => row.querySelector(".name")!.textContent)).toEqual([
    "name_c", "name_a", "name_b",
  ]);
  expect(within(rows[0]!).getByLabelText("up 2")).toBeTruthy();
  expect(within(rows[1]!).getByText(/Given to the model/)).toBeTruthy();

  await userEvent.hover(within(rows[1]!).getByRole("button"));
  expect(document.querySelectorAll(".hit.active")).toHaveLength(3);
});

test("the metrics screen shows latency, cost and a draft warning", async () => {
  window.location.hash = "#/metrics";
  render(<App />);
  expect(await screen.findByText("$0.00090")).toBeTruthy();
  const row = (await screen.findByRole("rowheader", { name: "Retrieval, all steps" })).parentElement!;
  expect(row.textContent).toContain("502 ms✕ target 500 ms");
  expect(screen.getByRole("rowheader", { name: "First token" }).parentElement!.textContent).toContain(
    "✓ target 2.50 s",
  );
  expect(screen.getByText(/20 of 20 questions/)).toBeTruthy();
  expect(screen.getByText("79.4%")).toBeTruthy();

  await userEvent.click(screen.getByRole("button", { name: "Not cached" }));
  await waitFor(() => expect(requests.at(-2)!.path).toBe("/stats?cache_hit=false"));
});

test("the time axis covers all values", () => {
  expect(axisTicks([0.4, 380, 9000])).toEqual([1, 10, 100, 1000, 10_000]);
  expect(axisTicks([5])).toEqual([1, 10]);
  const ticks = [1, 10, 100];
  expect(position(10, ticks)).toBeCloseTo((position(1, ticks) + position(100, ticks)) / 2);
  expect(position(0.01, ticks)).toBe(position(1, ticks));
});
