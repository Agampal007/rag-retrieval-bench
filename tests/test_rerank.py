import sys
import types

import numpy as np
import pytest

from ragbench.metrics import gold_ranks
from ragbench.rerank import Reranker, cross_encoder, fixed_misses
from ragbench.retrievers import SentenceTransformerRetriever

DOCS = ["d0", "d1", "d2", "d3", "d4"]


class FixedFirstStage:
    """Scores every query the same way: d0 best, then d1, d2, d3, d4."""

    name = "first"

    def fit(self, docs):
        self.docs = docs

    def score(self, queries):
        return np.tile(np.array([5.0, 4.0, 3.0, 2.0, 1.0]), (len(queries), 1))


class PrefersLastDoc:
    """Pair scorer that likes higher-numbered documents; records what it was asked about."""

    def __init__(self):
        self.seen = []

    def __call__(self, pairs):
        self.seen.extend(pairs)
        return np.array([float(doc[1:]) for _, doc in pairs])


def test_reranker_reorders_only_the_top_depth():
    scorer = PrefersLastDoc()
    reranker = Reranker(FixedFirstStage(), scorer, depth=3)
    reranker.fit(DOCS)
    scores = reranker.score(["q"])
    order = np.argsort(-scores[0], kind="stable").tolist()
    # The top 3 (d0, d1, d2) are re-ordered by the scorer; d3 and d4 keep their place below.
    assert order == [2, 1, 0, 3, 4]
    assert {doc for _, doc in scorer.seen} == {"d0", "d1", "d2"}


def test_a_document_below_the_depth_is_never_promoted():
    reranker = Reranker(FixedFirstStage(), PrefersLastDoc(), depth=2)
    reranker.fit(DOCS)
    ranks = gold_ranks(reranker.score(["q"]), np.array([4]))
    assert ranks.tolist() == [5]


def test_depth_beyond_the_corpus_reranks_everything():
    reranker = Reranker(FixedFirstStage(), PrefersLastDoc(), depth=50)
    reranker.fit(DOCS)
    assert np.argsort(-reranker.score(["q", "r"]), axis=1)[:, 0].tolist() == [4, 4]


def test_negative_pair_scores_still_sit_above_the_rest():
    reranker = Reranker(FixedFirstStage(), lambda pairs: np.full(len(pairs), -50.0), depth=2)
    reranker.fit(DOCS)
    scores = reranker.score(["q"])[0]
    assert scores[:2].min() > scores[2:].max()


def test_depth_must_be_positive():
    with pytest.raises(ValueError):
        Reranker(FixedFirstStage(), PrefersLastDoc(), depth=0)


def test_fixed_misses():
    before = np.array([1, 2, 3, 5, 1])
    after = np.array([1, 1, 3, 1, 2])
    same_article = np.array([True, True, True, False, False])
    out = fixed_misses(before, after, same_article)
    assert out["misses, same article"] == 2 and out["fixed, same article"] == 0.5
    assert out["misses, other article"] == 1 and out["fixed, other article"] == 1.0
    assert out["new misses"] == 1


class FakeSentenceTransformer:
    seen: list[str] = []

    def __init__(self, name):
        self.name = name

    def encode(self, texts, **kwargs):
        FakeSentenceTransformer.seen.extend(texts)
        return np.ones((len(texts), 3))


def test_retrieval_prefixes_are_applied(monkeypatch):
    fake = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    FakeSentenceTransformer.seen = []
    e5 = SentenceTransformerRetriever("intfloat/e5-base-v2")
    e5.fit(["a paragraph"])
    e5.score(["a question"])
    assert FakeSentenceTransformer.seen == ["passage: a paragraph", "query: a question"]
    FakeSentenceTransformer.seen = []
    plain = SentenceTransformerRetriever("sentence-transformers/all-MiniLM-L6-v2")
    plain.fit(["a paragraph"])
    plain.score(["a question"])
    assert FakeSentenceTransformer.seen == ["a paragraph", "a question"]


def test_cross_encoder_explains_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match="pip install sentence-transformers"):
        cross_encoder("cross-encoder/ms-marco-MiniLM-L6-v2")
