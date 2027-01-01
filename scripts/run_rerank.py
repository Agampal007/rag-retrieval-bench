"""Stronger embedding models, then a cross-encoder reranker over the top 20.

    pip install -e ".[dense]"      # plus a CUDA build of torch for reasonable speed
    python scripts/run_rerank.py

Uses the held-out protocol of scripts/run_heldout_fusion.py: questions are split by article, every
choice (fusion weights, which embedding model to rerank on) is made on the tune split, and the
tables report the test split. Writes results/embeddings_heldout.md and results/rerank.md (and .csv).
Downloads each model from Hugging Face on first use.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ragbench.data import load_squad
from ragbench.evaluate import rank_gold
from ragbench.heldout import choose_weight, fusion_ranks, split_by_article
from ragbench.metrics import summarize
from ragbench.rerank import Reranker, cross_encoder, fixed_misses
from ragbench.retrievers import BM25Retriever, ScoreFusion, SentenceTransformerRetriever
from ragbench.run import df_to_markdown

EMBEDDERS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "intfloat/e5-base-v2",
    "BAAI/bge-base-en-v1.5",
)
CROSS_ENCODERS = ("cross-encoder/ms-marco-MiniLM-L6-v2", "BAAI/bge-reranker-base")
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0)
METRIC = "MRR@10"
DEPTH = 20
COLUMNS = ("Recall@1", "Recall@3", "Recall@10", "MRR@10")


def row(name: str, ranks: np.ndarray, indices: np.ndarray, **extra) -> dict:
    metrics = summarize(ranks[indices])
    return {"Retriever": name, **{k: metrics[k] for k in COLUMNS}, **extra}


def top1_titles(retriever, corpus, queries, batch_size: int = 500) -> np.ndarray:
    titles = np.asarray(corpus.titles)
    out = []
    for start in range(0, len(queries), batch_size):
        out.append(titles[retriever.score(queries.texts[start : start + batch_size]).argmax(axis=1)])
    return np.concatenate(out)


def to_markdown(table: pd.DataFrame) -> str:
    return df_to_markdown(table.astype(object).where(table.notna(), ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dev-v1.1.json", type=Path)
    parser.add_argument("--out", default="results", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    corpus, queries = load_squad(args.data)
    tune, test = split_by_article(corpus, queries, seed=args.seed)
    gold_titles = np.asarray(corpus.titles)[queries.gold]

    # Part 1: embedding models alone and fused with BM25, weight chosen on the tune split.
    embed_rows, chosen = [], {}
    bm25_ranks = None
    for model_name in EMBEDDERS:
        dense = SentenceTransformerRetriever(model_name)
        started = time.perf_counter()
        ranks = fusion_ranks(BM25Retriever(), dense, corpus.texts, queries, WEIGHTS)
        seconds = time.perf_counter() - started
        dense_ranks, _ = rank_gold(dense, queries.texts, queries.gold)
        bm25_ranks = ranks[0.0]
        weight = choose_weight(ranks, tune, METRIC)
        chosen[model_name] = (weight, summarize(ranks[weight][tune])[METRIC], dense)
        embed_rows.append(row(f"{dense.name} alone", dense_ranks, test, **{"Encode + score (s)": seconds}))
        embed_rows.append(row(f"BM25 + {dense.name}, fusion x{weight:g}", ranks[weight], test))
    embed_rows.insert(0, row("BM25 alone", bm25_ranks, test))
    embed_table = pd.DataFrame(embed_rows)

    # Part 2: rerank the top 20 of three first stages with two cross-encoders.
    best_model = max(EMBEDDERS[1:], key=lambda m: chosen[m][1])  # by tune-split MRR@10 only
    minilm_weight, _, minilm = chosen[EMBEDDERS[0]]
    best_weight, _, best_dense = chosen[best_model]
    first_stages = [
        BM25Retriever(),
        ScoreFusion([BM25Retriever(), minilm], [1.0, minilm_weight], name=f"BM25 + {minilm.name} x{minilm_weight:g}"),
        ScoreFusion(
            [BM25Retriever(), best_dense], [1.0, best_weight], name=f"BM25 + {best_dense.name} x{best_weight:g}"
        ),
    ]
    scorers = {name: cross_encoder(name) for name in CROSS_ENCODERS}
    rerank_rows, miss_rows = [], []
    for first in first_stages:
        first.fit(corpus.texts)
        before, _ = rank_gold(first, queries.texts, queries.gold)
        same_article = top1_titles(first, corpus, queries) == gold_titles
        ceiling = float((before[test] <= DEPTH).mean())
        rerank_rows.append(row(first.name, before, test, **{f"Recall@{DEPTH}": ceiling}))
        for ce_name, scorer in scorers.items():
            reranker = Reranker(first, scorer, DEPTH, name=f"  + {ce_name.split('/')[-1]}")
            reranker.fit(corpus.texts)
            started = time.perf_counter()
            after, _ = rank_gold(reranker, queries.texts, queries.gold)
            ms = (time.perf_counter() - started) * 1000 / len(queries)
            rerank_rows.append(row(reranker.name, after, test, **{f"Recall@{DEPTH}": ceiling, "ms/query": ms}))
            miss_rows.append(
                {
                    "First stage": first.name,
                    "Reranker": ce_name.split("/")[-1],
                    **fixed_misses(before[test], after[test], same_article[test]),
                }
            )
    rerank_table = pd.DataFrame(rerank_rows)
    miss_table = pd.DataFrame(miss_rows)

    n_tune_articles = len(set(gold_titles[tune].tolist()))
    n_test_articles = len(set(gold_titles[test].tolist()))
    header = (
        f"Tune split: {len(tune)} questions from {n_tune_articles} articles. "
        f"Test split: {len(test)} questions from {n_test_articles} articles. "
        f"Fusion weights and the model reranked in the third first stage ({best_model}) were chosen "
        f"by {METRIC} on the tune split; every number below is the test split."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    # The choices made on the SQuAD tune split, for scripts/run_beir.py to reuse unchanged.
    (args.out / "chosen_weights.json").write_text(
        json.dumps({"weights": {m: chosen[m][0] for m in EMBEDDERS}, "best_model": best_model}, indent=2) + "\n",
        encoding="utf-8",
    )
    embed_table.to_csv(args.out / "embeddings_heldout.csv", index=False)
    rerank_table.to_csv(args.out / "rerank.csv", index=False)
    miss_table.to_csv(args.out / "rerank_misses.csv", index=False)
    (args.out / "embeddings_heldout.md").write_text(
        header + "\n\n" + to_markdown(embed_table) + "\n", encoding="utf-8"
    )
    report = "\n".join(
        [
            header,
            "",
            f"## Reranking the top {DEPTH}",
            "",
            to_markdown(rerank_table),
            "",
            "## What reranking does to the first stage's Recall@1 misses",
            "",
            df_to_markdown(miss_table),
        ]
    )
    (args.out / "rerank.md").write_text(report + "\n", encoding="utf-8")
    print(to_markdown(embed_table))
    print()
    print(report)


if __name__ == "__main__":
    main()
