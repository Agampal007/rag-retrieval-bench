"""Second-stage reranking: re-score a first-stage retriever's top documents with a slower model.

A cross-encoder reads the question and a paragraph together, so it can weigh which paragraph
actually answers the question rather than which shares the most words or the nearest embedding.
That is too slow to run over a whole corpus, so it re-orders only the first stage's top `depth`.
Documents below that depth keep their first-stage order, so a reranker can never lose a document
the first stage had, and can never find one it missed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from .retrievers import ordinal_ranks

PairScorer = Callable[[list[tuple[str, str]]], np.ndarray]


class Reranker:
    """Wraps a first-stage retriever; `score` puts the re-scored top `depth` above everything else."""

    def __init__(self, first, score_pairs: PairScorer, depth: int = 20, name: str | None = None):
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.first = first
        self.score_pairs = score_pairs
        self.depth = depth
        self.name = name or f"{first.name} -> reranked top {depth}"

    def fit(self, docs: list[str]) -> None:
        self.first.fit(docs)
        self._docs = list(docs)

    def score(self, queries: list[str]) -> np.ndarray:
        first = self.first.score(queries)
        n_queries, n_docs = first.shape
        depth = min(self.depth, n_docs)
        top = np.argsort(-first, axis=1, kind="stable")[:, :depth]
        # Below the reranked block, keep the first stage's order: score = -(first-stage rank).
        out = -ordinal_ranks(first).astype(np.float64)
        pairs = [(queries[q], self._docs[d]) for q in range(n_queries) for d in top[q]]
        rescored = np.asarray(self.score_pairs(pairs), dtype=np.float64).reshape(n_queries, depth)
        # Shift so the reranked block sits above every other document (whose scores are <= -1).
        rescored = rescored - rescored.min(axis=1, keepdims=True) + 1.0
        np.put_along_axis(out, top, rescored, axis=1)
        return out


def cross_encoder(model_name: str, batch_size: int = 64) -> PairScorer:
    """A pair scorer backed by a sentence-transformers CrossEncoder (pip install sentence-transformers)."""
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as error:
        raise ImportError("cross_encoder needs the optional dependency: pip install sentence-transformers") from error
    model = CrossEncoder(model_name)

    def score(pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.asarray(model.predict(list(pairs), batch_size=batch_size, show_progress_bar=False))

    return score


def fixed_misses(before: np.ndarray, after: np.ndarray, same_article: np.ndarray) -> dict[str, float]:
    """How reranking changes the first stage's Recall@1 misses, split by whether the wrong top-1
    paragraph came from the gold article.

    `before` and `after` are gold ranks; `same_article` says, per query, whether the first stage's
    top-1 paragraph is from the gold paragraph's article.
    """
    missed = before > 1
    out = {}
    for label, mask in (("same article", missed & same_article), ("other article", missed & ~same_article)):
        n = int(mask.sum())
        out[f"misses, {label}"] = n
        out[f"fixed, {label}"] = float((after[mask] == 1).mean()) if n else 0.0
    out["new misses"] = int(((before == 1) & (after > 1)).sum())
    return out
