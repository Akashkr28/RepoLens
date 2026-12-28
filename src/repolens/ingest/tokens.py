"""Count tokens with the embedding model's own tokenizer.

BERT tokenizers split on whitespace first, so the count for several lines joined by newlines
is exactly the sum of the counts for each line. That lets us count each line only once.
"""

from collections.abc import Callable

# For each input text, the (start, end) character offsets of its tokens.
Tokenize = Callable[[list[str]], list[list[tuple[int, int]]]]

# [CLS] and [SEP], added by the model to every input.
SPECIAL_TOKENS = 2


class TokenCounter:
    def __init__(self, tokenize: Tokenize):
        self._tokenize = tokenize

    def count(self, text: str) -> int:
        return self.count_each([text])[0]

    def count_each(self, texts: list[str]) -> list[int]:
        return [len(offsets) for offsets in self._tokenize(texts)] if texts else []

    def split(self, text: str, max_tokens: int) -> list[str]:
        """Cut one long string into parts of at most max_tokens each."""
        offsets = self._tokenize([text])[0]
        cuts = [offsets[i][0] for i in range(max_tokens, len(offsets), max_tokens)]
        bounds = [0, *cuts, len(text)]
        return [text[a:b] for a, b in zip(bounds, bounds[1:], strict=False)]
