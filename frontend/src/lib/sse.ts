// The browser's EventSource only supports GET, and /ask is a POST, so the stream is read by hand.

export interface SseEvent {
  event: string;
  data: string;
}

/** Splits text that arrives in arbitrary pieces into complete server-sent events. */
export class SseParser {
  private buffer = "";

  feed(text: string): SseEvent[] {
    this.buffer += text;
    // A trailing "\r" may be the first half of "\r\n", so it waits for the next piece.
    const end = this.buffer.endsWith("\r") ? this.buffer.length - 1 : this.buffer.length;
    const blocks = this.buffer.slice(0, end).replace(/\r\n?/g, "\n").split("\n\n");
    this.buffer = blocks.pop()! + this.buffer.slice(end);
    return blocks.map(parseBlock).filter((event) => event !== null);
  }
}

function parseBlock(block: string): SseEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    // Lines that start with ":" are keep-alive comments.
    const match = /^(event|data):\s?(.*)$/.exec(line);
    if (match?.[1] === "event") event = match[2]!;
    if (match?.[1] === "data") data.push(match[2]!);
  }
  return data.length > 0 ? { event, data: data.join("\n") } : null;
}
