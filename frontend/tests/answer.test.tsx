import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { Answer } from "../src/components/Answer";
import type { Citation } from "../src/lib/api";

afterEach(cleanup);

const citation = (id: string): Citation => ({
  id,
  path: `${id}.py`,
  start_line: 3,
  end_line: 9,
  symbol: null,
  heading_path: [],
  url: "https://github.com/x",
  text: "code",
});

function show(text: string, citations: Citation[] = [citation("c1"), citation("c3")]) {
  const onSelect = vi.fn();
  const view = render(
    <Answer text={text} citations={citations} selected={null} onSelect={onSelect} />,
  );
  return { onSelect, container: view.container };
}

test("citations become buttons that select their source", async () => {
  const { onSelect } = show("Use it [c1][c3], also in **bold [c3]**.");
  expect(screen.getAllByRole("button")).toHaveLength(3);
  await userEvent.click(screen.getAllByRole("button", { name: "Source 3: c3.py" })[0]!);
  expect(onSelect).toHaveBeenCalledWith(citation("c3"));
});

test("citations aren't clickable until they have been checked", () => {
  const { container } = show("Use it [c1].", []);
  expect(screen.queryByRole("button")).toBeNull();
  expect(container.querySelector(".cite.pending")?.textContent).toBe("1");
});

test("text like [c1] inside code is left alone", () => {
  const { container } = show("`items[c1]`\n\n```python\nx = items[c1]\n```");
  expect(screen.queryByRole("button")).toBeNull();
  expect(container.textContent).toContain("x = items[c1]");
});

test("a citation right after a code block doesn't swallow the rest of the answer", () => {
  const { container } = show("```python\nx = 1\n```[c1]\n\nThe rest.");
  expect(container.querySelector("pre")?.textContent).toBe("x = 1\n");
  expect(screen.getByText("The rest.").tagName).toBe("P");
  expect(screen.getByRole("button", { name: "Source 1: c1.py" })).toBeTruthy();
});

test("images, links and HTML from the model are never active", () => {
  const { container } = show(
    "![x](https://evil.test/?data=secret) [click](https://evil.test) <img src=https://evil.test>",
  );
  expect(container.querySelector("img")).toBeNull();
  expect(container.querySelector("a")).toBeNull();
  expect(container.textContent).toContain("click");
});
