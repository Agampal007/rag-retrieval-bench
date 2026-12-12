"""Chunk-size ablation: whole paragraphs against windows of 1, 2 and 3 sentences.

    pip install -e ".[dense]"
    python scripts/run_chunking.py

Each paragraph is scored by its best window (see ragbench.chunking), for BM25 and for
all-MiniLM-L6-v2. Nothing is tuned, but the numbers are reported on the same held-out test split as
the other tables so they compare directly. Writes results/chunking.md and .csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ragbench.chunking import ChunkedRetriever
from ragbench.data import load_squad
from ragbench.evaluate import rank_gold
from ragbench.heldout import split_by_article
from ragbench.metrics import summarize
from ragbench.retrievers import BM25Retriever, SentenceTransformerRetriever
from ragbench.run import df_to_markdown

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SIZES = (1, 2, 3)
COLUMNS = ("Recall@1", "Recall@3", "Recall@10", "MRR@10")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/dev-v1.1.json", type=Path)
    parser.add_argument("--out", default="results", type=Path)
    args = parser.parse_args()

    corpus, queries = load_squad(args.data)
    _, test = split_by_article(corpus, queries, seed=0)
    dense = SentenceTransformerRetriever(MODEL)
    tokenizer, limit = dense_model_limits(MODEL)
    lengths = np.array([len(tokenizer(t)["input_ids"]) for t in corpus.texts])
    truncated = float((lengths > limit).mean())

    rows = []
    for make, label in ((BM25Retriever, "BM25"), (lambda: dense, dense.name)):
        candidates = [(make(), "whole paragraph", len(corpus))]
        for size in SIZES:
            chunked = ChunkedRetriever(make(), size)
            candidates.append((chunked, f"{size}-sentence windows", None))
        for retriever, unit, n_units in candidates:
            retriever.fit(corpus.texts)
            ranks, _ = rank_gold(retriever, queries.texts, queries.gold)
            metrics = summarize(ranks[test])
            rows.append(
                {
                    "Retriever": label,
                    "Unit scored": unit,
                    "Units": n_units or retriever.n_chunks,
                    **{k: metrics[k] for k in COLUMNS},
                }
            )
    table = pd.DataFrame(rows)
    note = (
        f"Test split, {len(test)} questions. {truncated:.1%} of the {len(corpus)} paragraphs are longer "
        f"than {MODEL.split('/')[-1]}'s {limit}-token input limit and are cut off when embedded whole."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "chunking.csv", index=False)
    (args.out / "chunking.md").write_text(note + "\n\n" + df_to_markdown(table) + "\n", encoding="utf-8")
    print(note)
    print()
    print(df_to_markdown(table))


def dense_model_limits(model_name: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.tokenizer, model.max_seq_length


if __name__ == "__main__":
    main()
