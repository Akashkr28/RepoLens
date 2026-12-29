import { expect, test } from "vitest";
import { SseParser } from "../src/lib/sse";

const STREAM =
  'event: status\ndata: {"stage": "retrieving"}\n\n: ping\n\nevent: token\r\ndata: {"text": "é"}\r\n\r\ndata: a\ndata: b\n\n';
const EVENTS = [
  { event: "status", data: '{"stage": "retrieving"}' },
  { event: "token", data: '{"text": "é"}' },
  { event: "message", data: "a\nb" },
];

test("gives the same events however the text is split", () => {
  expect(new SseParser().feed(STREAM)).toEqual(EVENTS);
  const single = new SseParser();
  expect([...STREAM].flatMap((character) => single.feed(character))).toEqual(EVENTS);
  for (let cut = 0; cut <= STREAM.length; cut++) {
    const parser = new SseParser();
    const events = [...parser.feed(STREAM.slice(0, cut)), ...parser.feed(STREAM.slice(cut))];
    expect(events).toEqual(EVENTS);
  }
});

test("holds back an unfinished event", () => {
  const parser = new SseParser();
  expect(parser.feed("event: token\ndata: 1\n")).toEqual([]);
  expect(parser.feed("\n")).toEqual([{ event: "token", data: "1" }]);
});
