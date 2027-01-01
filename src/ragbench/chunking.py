"""Retrieve over sentence windows instead of whole paragraphs, then score each paragraph by its best window.

A SQuAD question is usually answered by one sentence. Scoring a whole paragraph lets the other
sentences dilute it (BM25 length normalisation, an embedding that averages every sentence); scoring
windows of a few sentences and keeping each paragraph's best window tests whether finer chunks rank
the right paragraph higher. Results are still reported per paragraph, so they compare directly with
the paragraph-level retrievers.
"""

from __future__ import annotations

import re

import numpy as np

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Split on ., ! or ? followed by space and a capital letter or digit. Rough, but deterministic."""
    sentences = [s.strip() for s in _SENTENCE_END.split(text.strip())]
    return [s for s in sentences if s] or [text]


def sentence_windows(text: str, size: int, stride: int = 1) -> list[str]:
    """Overlapping windows of `size` consecutive sentences, `stride` apart; at least one window."""
    if size < 1 or stride < 1:
        raise ValueError("size and stride must be at least 1")
    sentences = split_sentences(text)
    if len(sentences) <= size:
        return [" ".join(sentences)]
    starts = list(range(0, len(sentences) - size + 1, stride))
    if starts[-1] != len(sentences) - size:
        starts.append(len(sentences) - size)  # the last sentences are always covered
    return [" ".join(sentences[s : s + size]) for s in starts]


class ChunkedRetriever:
    """Runs `base` over sentence windows; a paragraph's score is its best window's score."""

    def __init__(self, base, size: int, stride: int = 1, name: str | None = None):
        self.base = base
        self.size = size
        self.stride = stride
        self.name = name or f"{base.name}, {size}-sentence windows"

    def fit(self, docs: list[str]) -> None:
        chunks, starts = [], []
        for doc in docs:
            starts.append(len(chunks))
            chunks.extend(sentence_windows(doc, self.size, self.stride))
        self._starts = np.asarray(starts)
        self.n_chunks = len(chunks)
        self.base.fit(chunks)

    def score(self, queries: list[str]) -> np.ndarray:
        chunk_scores = self.base.score(queries)
        return np.maximum.reduceat(chunk_scores, self._starts, axis=1)
