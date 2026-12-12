"""Do the SQuAD results hold on another corpus? The same retrievers on BEIR SciFact.

    python scripts/download_beir.py
    python scripts/run_rerank.py          # first: it writes results/chosen_weights.json
    python scripts/run_beir.py

SciFact pairs 300 scientific claims with the abstracts (of 5,183) that support or refute them.
Nothing is tuned on SciFact: the fusion weights and the embedding model reranked here are the ones
chosen on the SQuAD tune split, so this also tests whether those choices carry over. Writes
results/beir_scifact.md and .csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ragbench.beir import load_beir, rank_all, summarize_multi
from ragbench.rerank import Reranker, cross_encoder
from ragbench.retrievers import BM25Retriever, ScoreFusion, SentenceTransformerRetriever
from ragbench.run import df_to_markdown

CROSS_ENCODERS = ("cross-encoder/ms-marco-MiniLM-L6-v2", "BAAI/bge-reranker-base")
DEPTH = 20


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/beir/scifact", type=Path)
    parser.add_argument("--choices", default="results/chosen_weights.json", type=Path)
    parser.add_argument("--out", default="results", type=Path)
    args = parser.parse_args()

    data = load_beir(args.data)
    choices = json.loads(args.choices.read_text(encoding="utf-8"))
    rows = []

    def measure(retriever, label=None):
        retriever.fit(data.docs)
        ranks = rank_all(retriever, data)
        rows.append({"Retriever": label or retriever.name, **summarize_multi(ranks)})
        return ranks

    measure(BM25Retriever())
    dense = {}
    for model_name, weight in choices["weights"].items():
        dense[model_name] = SentenceTransformerRetriever(model_name)
        measure(dense[model_name])
        fused = ScoreFusion([BM25Retriever(), dense[model_name]], [1.0, weight])
        measure(fused, f"BM25 + {dense[model_name].name}, fusion x{weight:g} (weight from SQuAD)")

    best = choices["best_model"]
    first_stages = [
        BM25Retriever(),
        ScoreFusion(
            [BM25Retriever(), dense[best]],
            [1.0, choices["weights"][best]],
            name=f"BM25 + {dense[best].name} x{choices['weights'][best]:g}",
        ),
    ]
    for first in first_stages:
        for ce_name in CROSS_ENCODERS:
            reranker = Reranker(first, cross_encoder(ce_name), DEPTH)
            measure(reranker, f"{first.name} -> {ce_name.split('/')[-1]}, top {DEPTH}")

    table = pd.DataFrame(rows)
    note = (
        f"BEIR SciFact test split: {len(data.queries)} queries over {len(data.docs):,} abstracts, "
        f"{sum(len(r) for r in data.relevant) / len(data.relevant):.2f} relevant abstracts per query on "
        "average. nDCG@10 is BEIR's headline metric; Success@k means at least one relevant abstract in the "
        "top k."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "beir_scifact.csv", index=False)
    (args.out / "beir_scifact.md").write_text(note + "\n\n" + df_to_markdown(table) + "\n", encoding="utf-8")
    print(note)
    print()
    print(df_to_markdown(table))


if __name__ == "__main__":
    main()
