import numpy as np
import pytest

from ragbench.chunking import ChunkedRetriever, sentence_windows, split_sentences
from ragbench.retrievers import BM25Retriever

PARAGRAPH = "The engine was built in 1712. It pumped water from mines. Later designs added a condenser."


def test_split_sentences():
    assert split_sentences(PARAGRAPH) == [
        "The engine was built in 1712.",
        "It pumped water from mines.",
        "Later designs added a condenser.",
    ]
    # No split inside "U.S." or before a lower-case word.
    assert split_sentences("Made in the U.S. by Ford. it ran.") == ["Made in the U.S. by Ford. it ran."]
    assert split_sentences("It opened in 1712. 1713 was quieter.") == ["It opened in 1712.", "1713 was quieter."]


def test_windows_overlap_and_cover_the_end():
    assert sentence_windows(PARAGRAPH, 1) == split_sentences(PARAGRAPH)
    two = sentence_windows(PARAGRAPH, 2)
    assert two == [
        "The engine was built in 1712. It pumped water from mines.",
        "It pumped water from mines. Later designs added a condenser.",
    ]
    assert sentence_windows(PARAGRAPH, 5) == [PARAGRAPH]
    # A stride that would skip the last sentence still ends with a window that covers it.
    four = "A one. B two. C three. D four."
    assert sentence_windows(four, 2, stride=3)[-1] == "C three. D four."
    with pytest.raises(ValueError):
        sentence_windows(PARAGRAPH, 0)


def test_paragraph_score_is_its_best_window():
    docs = [PARAGRAPH, "Paris is the capital of France. It sits on the Seine."]
    chunked = ChunkedRetriever(BM25Retriever(), size=1)
    chunked.fit(docs)
    assert chunked.n_chunks == 5
    scores = chunked.score(["Which river is Paris on?", "When was the engine built?"])
    assert scores.shape == (2, 2)
    assert scores.argmax(axis=1).tolist() == [1, 0]
    base = BM25Retriever()
    base.fit(split_sentences(docs[0]) + split_sentences(docs[1]))
    window_scores = base.score(["When was the engine built?"])[0]
    assert scores[1, 0] == pytest.approx(window_scores[:3].max())
    assert np.isclose(scores[1, 1], window_scores[3:].max())
