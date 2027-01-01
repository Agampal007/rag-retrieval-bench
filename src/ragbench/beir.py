"""A BEIR dataset as a second benchmark, with metrics for queries that have several relevant documents.

SQuAD has exactly one relevant paragraph per question, which `ragbench.metrics` relies on. BEIR
datasets can have several, so this module ranks every relevant document and reports BEIR's own headline
metric, nDCG@10 with binary relevance, next to success@k (at least one relevant document in the top k),
recall@k and MRR@10 (first relevant document). Documents are embedded as "title text", as in BEIR.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BeirData:
    doc_ids: list[str]
    docs: list[str]
    query_ids: list[str]
    queries: list[str]
    relevant: list[np.ndarray]  # per query, indices of its relevant documents


def load_beir(directory: str | Path, split: str = "test") -> BeirData:
    directory = Path(directory)
    doc_ids, docs = [], []
    with (directory / "corpus.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            doc_ids.append(row["_id"])
            docs.append(f"{row['title']} {row['text']}".strip())
    index = {d: i for i, d in enumerate(doc_ids)}
    qrels: dict[str, list[int]] = {}
    with (directory / f"qrels-{split}.tsv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if int(row["score"]) > 0 and row["corpus-id"] in index:
                qrels.setdefault(row["query-id"], []).append(index[row["corpus-id"]])
    texts = {}
    with (directory / "queries.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            texts[row["_id"]] = row["text"]
    query_ids = [q for q in texts if q in qrels]
    return BeirData(
        doc_ids=doc_ids,
        docs=docs,
        query_ids=query_ids,
        queries=[texts[q] for q in query_ids],
        relevant=[np.asarray(sorted(set(qrels[q]))) for q in query_ids],
    )


def relevant_ranks(scores: np.ndarray, relevant: list[np.ndarray]) -> list[np.ndarray]:
    """1-based rank of every relevant document, ties broken pessimistically as in `gold_ranks`."""
    out = []
    for row, rel in zip(scores, relevant, strict=True):
        out.append(np.sort((row[None, :] >= row[rel][:, None]).sum(axis=1)))
    return out


def ndcg_per_query(ranks: list[np.ndarray], k: int = 10) -> np.ndarray:
    """nDCG@k of each query with binary relevance, from the ranks of its relevant documents."""
    out = []
    for r in ranks:
        dcg = float(np.sum(1.0 / np.log2(r[r <= k] + 1.0)))
        ideal = float(np.sum(1.0 / np.log2(np.arange(1, min(len(r), k) + 1) + 1.0)))
        out.append(dcg / ideal)
    return np.asarray(out)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of a - b over the same queries, with a 95% percentile-bootstrap interval."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    picks = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def summarize_multi(ranks: list[np.ndarray], ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    out = {}
    for k in ks:
        out[f"Success@{k}"] = float(np.mean([r[0] <= k for r in ranks]))
    out["Recall@10"] = float(np.mean([(r <= 10).mean() for r in ranks]))
    out["MRR@10"] = float(np.mean([1.0 / r[0] if r[0] <= 10 else 0.0 for r in ranks]))
    out["nDCG@10"] = float(ndcg_per_query(ranks).mean())
    return out


def rank_all(retriever, data: BeirData, batch_size: int = 100) -> list[np.ndarray]:
    """Relevant-document ranks for every query; `retriever` must already be fitted on `data.docs`."""
    ranks: list[np.ndarray] = []
    for start in range(0, len(data.queries), batch_size):
        scores = retriever.score(data.queries[start : start + batch_size])
        ranks.extend(relevant_ranks(scores, data.relevant[start : start + batch_size]))
    return ranks
