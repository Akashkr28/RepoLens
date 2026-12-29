import { useEffect, useRef, useState } from "react";
import { getSource, type SourceLines, type SourceRef } from "../lib/api";
import { lineRange, placeName } from "../lib/format";

interface Props {
  source: SourceRef & { text?: string };
  onClose: () => void;
}

export function SourcePanel({ source, onClose }: Props) {
  const [loaded, setLoaded] = useState<SourceLines | null>(null);
  const [failed, setFailed] = useState(false);
  const firstCited = useRef<HTMLDivElement>(null);
  const { path, start_line, end_line } = source;

  useEffect(() => {
    let current = true;
    setLoaded(null);
    setFailed(false);
    getSource(source).then(
      (lines) => current && setLoaded(lines),
      () => current && setFailed(true),
    );
    return () => {
      current = false;
    };
    // The lines identify the source; the object itself is new on every render.
  }, [path, start_line, end_line]);

  useEffect(() => {
    firstCited.current?.scrollIntoView({ block: "center" });
  }, [loaded]);

  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => event.key === "Escape" && onClose();
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  // Without the file, the cited text itself is still there to show.
  const shown =
    loaded ??
    (failed && source.text ? { first_line: start_line, lines: source.text.split("\n") } : null);

  return (
    <aside className="panel" aria-label="Source">
      <header>
        <div>
          <strong className="path">{path}</strong>
          <span className="muted">
            Lines {lineRange(source)} · {placeName(source)}
          </span>
        </div>
        <button className="quiet" onClick={onClose} aria-label="Close source">
          ✕
        </button>
      </header>
      {shown ? (
        <div className="code" tabIndex={0}>
          {shown.lines.map((line, index) => {
            const number = shown.first_line + index;
            const cited = number >= start_line && number <= end_line;
            return (
              <div
                key={number}
                ref={number === start_line ? firstCited : undefined}
                className={cited ? "line cited" : "line"}
              >
                <span className="number">{number}</span>
                <code>{line || " "}</code>
              </div>
            );
          })}
        </div>
      ) : (
        <p className="muted pad">{failed ? "The file couldn't be loaded." : "Loading…"}</p>
      )}
      <footer>
        <a href={source.url} target="_blank" rel="noreferrer">
          Open on GitHub ↗
        </a>
      </footer>
    </aside>
  );
}
