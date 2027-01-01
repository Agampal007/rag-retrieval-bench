import json

import numpy as np
import pytest

from ragbench.beir import load_beir, ndcg_per_query, paired_bootstrap, rank_all, relevant_ranks, summarize_multi
from ragbench.retrievers import BM25Retriever


@pytest.fixture
def beir_dir(tmp_path):
    corpus = [
        {"_id": "d1", "title": "Engines", "text": "The atmospheric engine was built in 1712."},
        {"_id": "d2", "title": "Rivers", "text": "Paris sits on the Seine."},
        {"_id": "d3", "title": "Engines", "text": "Watt added a separate condenser to the engine."},
    ]
    queries = [{"_id": "q1", "text": "engine history"}, {"_id": "q2", "text": "Seine"}, {"_id": "q9", "text": "x"}]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus) + "\n", encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text("\n".join(json.dumps(r) for r in queries) + "\n", encoding="utf-8")
    (tmp_path / "qrels-test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t1\nq1\td3\t1\nq2\td2\t1\nq2\tmissing\t1\n", encoding="utf-8"
    )
    return tmp_path


def test_load_keeps_only_queries_with_relevant_documents(beir_dir):
    data = load_beir(beir_dir)
    assert data.query_ids == ["q1", "q2"]
    assert [r.tolist() for r in data.relevant] == [[0, 2], [1]]
    assert data.docs[0] == "Engines The atmospheric engine was built in 1712."


def test_relevant_ranks_are_pessimistic_on_ties():
    scores = np.array([[0.9, 0.5, 0.5, 0.1]])
    assert relevant_ranks(scores, [np.array([2, 0])])[0].tolist() == [1, 3]


def test_metrics_for_several_relevant_documents():
    ranks = [np.array([1, 3]), np.array([12])]
    m = summarize_multi(ranks)
    assert m["Success@1"] == 0.5 and m["Success@10"] == 0.5
    assert m["Recall@10"] == pytest.approx((1.0 + 0.0) / 2)
    assert m["MRR@10"] == pytest.approx(0.5)
    ideal = 1 + 1 / np.log2(3)
    assert m["nDCG@10"] == pytest.approx(((1 + 1 / np.log2(4)) / ideal + 0.0) / 2)


def test_rank_all_with_bm25(beir_dir):
    data = load_beir(beir_dir)
    bm25 = BM25Retriever()
    bm25.fit(data.docs)
    ranks = rank_all(bm25, data)
    assert ranks[1].tolist() == [1]
    assert summarize_multi(ranks)["Success@1"] == 1.0


def test_ndcg_per_query_averages_to_the_summary():
    ranks = [np.array([1]), np.array([2, 11]), np.array([30])]
    per_query = ndcg_per_query(ranks)
    assert per_query[0] == 1.0 and per_query[2] == 0.0
    assert per_query.mean() == pytest.approx(summarize_multi(ranks)["nDCG@10"])


def test_paired_bootstrap_uses_the_pairing():
    hard_and_easy = np.tile([0.0, 1.0], 100)
    mean, low, high = paired_bootstrap(hard_and_easy + 0.1, hard_and_easy)
    assert (mean, low, high) == pytest.approx((0.1, 0.1, 0.1))  # every query improved by the same amount
    mean, low, high = paired_bootstrap(hard_and_easy, hard_and_easy[::-1])
    assert mean == 0 and low < 0 < high
