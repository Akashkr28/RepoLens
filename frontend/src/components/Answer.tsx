import Markdown from "react-markdown";
import type { Citation } from "../lib/api";
import { CITATION_LINK, citationLinks, separateFences } from "../lib/markdown";

interface Props {
  text: string;
  citations: Citation[];
  selected: Citation | null;
  onSelect: (citation: Citation) => void;
}

export function Answer({ text, citations, selected, onSelect }: Props) {
  return (
    <div className="answer">
      <Markdown
        remarkPlugins={[citationLinks]}
        // An injected document could make the model write an image whose address leaks data, since
        // browsers load images by themselves. Links are shown as text for a similar reason: only
        // checked citations are clickable.
        disallowedElements={["img"]}
        components={{
          a: ({ href, children }) => {
            if (!href?.startsWith(CITATION_LINK)) return <span>{children}</span>;
            const id = href.slice(CITATION_LINK.length);
            const citation = citations.find((c) => c.id === id);
            const number = id.slice(1);
            // While the answer is streaming, the citations haven't arrived yet.
            if (!citation) return <span className="cite pending">{number}</span>;
            return (
              <button
                className={selected === citation ? "cite active" : "cite"}
                onClick={() => onSelect(citation)}
                title={`${citation.path}, line ${citation.start_line}`}
                aria-label={`Source ${number}: ${citation.path}`}
              >
                {number}
              </button>
            );
          },
        }}
      >
        {separateFences(text)}
      </Markdown>
    </div>
  );
}
