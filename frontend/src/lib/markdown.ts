import type { Parents, PhrasingContent, Root, RootContent } from "mdast";

const CITATION = /\[(c\d+)\]/g;
export const CITATION_LINK = "#cite-";

/**
 * Models often write "```[c1]" at the end of a code block. That isn't a valid closing fence, so the
 * rest of the answer would be shown as code. Moving the citation to the next line fixes it.
 */
export function separateFences(markdown: string): string {
  return markdown.replace(/^([ \t]*(?:`{3,}|~{3,}))[ \t]*((?:\[c\d+\])+)/gm, "$1\n$2");
}

/** A remark plugin that turns [c1] into a link, except inside code. */
export function citationLinks() {
  return (tree: Root) => replaceIn(tree);
}

function replaceIn(parent: Parents): void {
  const children: RootContent[] = parent.children;
  parent.children = children.flatMap((child): RootContent[] => {
    if (child.type === "text") return splitText(child.value);
    if ("children" in child) replaceIn(child);
    return [child];
  }) as typeof parent.children;
}

function splitText(text: string): PhrasingContent[] {
  // split() with a group puts the captured IDs at the odd positions.
  return text.split(CITATION).flatMap((part, index): PhrasingContent[] => {
    if (index % 2 === 1) {
      const label: PhrasingContent = { type: "text", value: part };
      return [{ type: "link", url: CITATION_LINK + part, children: [label] }];
    }
    return part ? [{ type: "text", value: part }] : [];
  });
}
