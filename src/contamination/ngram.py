"""N-gram overlap between evaluation samples and training data."""

from __future__ import annotations

from collections.abc import Iterable

from src.text import ngrams, tokenize


class NgramIndex:
    """Set of hashed n-grams from a training corpus."""

    def __init__(self, n: int = 8):
        self.n = n
        self._grams: set[int] = set()
        self.documents = 0

    def add(self, text: str) -> None:
        self._grams.update(hash(g) for g in ngrams(tokenize(text), self.n))
        self.documents += 1

    def add_all(self, texts: Iterable[str]) -> NgramIndex:
        for t in texts:
            self.add(t)
        return self

    def __len__(self) -> int:
        return len(self._grams)

    def overlap(self, text: str) -> float:
        """Fraction of ``text``'s n-grams present in the index (0 for texts shorter than n)."""
        tokens = tokenize(text)
        if len(tokens) < self.n:
            return 0.0
        grams = [hash(g) for g in ngrams(tokens, self.n)]
        return sum(g in self._grams for g in grams) / len(grams)


def ngram_overlap(train_texts: Iterable[str], eval_texts: Iterable[str], n: int = 8
                  ) -> list[float]:
    index = NgramIndex(n).add_all(train_texts)
    return [index.overlap(t) for t in eval_texts]
