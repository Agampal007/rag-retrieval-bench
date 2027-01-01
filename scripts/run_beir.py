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

from ragbench.beir import load_beir, ndcg_per_query, paired_bootstrap, rank_all, summarize_multi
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

    def measure(retriever, label=None, against=None):
        """Adds a row; `against` is the per-query nDCG@10 this retriever is compared with."""
        retriever.fit(data.docs)
        ranks = rank_all(retriever, data)
        ndcg = ndcg_per_query(ranks)
        change = "{:+.3f} ({:+.3f} to {:+.3f})".format(*paired_bootstrap(ndcg, against)) if against is not None else ""
        rows.append({"Retriever": label or retriever.name, **summarize_multi(ranks), "Change in nDCG@10": change})
        return ndcg

    bm25 = measure(BM25Retriever())
    fused_ndcg = {}
    dense = {}
    for model_name, weight in choices["weights"].items():
        dense[model_name] = SentenceTransformerRetriever(model_name)
        measure(dense[model_name], against=bm25)
        fused = ScoreFusion([BM25Retriever(), dense[model_name]], [1.0, weight])
        label = f"BM25 + {dense[model_name].name}, fusion x{weight:g} (weight from SQuAD)"
        fused_ndcg[model_name] = measure(fused, label, against=bm25)

    best = choices["best_model"]
    fused_best = ScoreFusion(
        [BM25Retriever(), dense[best]],
        [1.0, choices["weights"][best]],
        name=f"BM25 + {dense[best].name} x{choices['weights'][best]:g}",
    )
    for first, first_ndcg in ((BM25Retriever(), bm25), (fused_best, fused_ndcg[best])):
        for ce_name in CROSS_ENCODERS:
            reranker = Reranker(first, cross_encoder(ce_name), DEPTH)
            measure(reranker, f"{first.name} -> {ce_name.split('/')[-1]}, top {DEPTH}", against=first_ndcg)

    table = pd.DataFrame(rows)
    note = (
        f"BEIR SciFact test split: {len(data.queries)} queries over {len(data.docs):,} abstracts, "
        f"{sum(len(r) for r in data.relevant) / len(data.relevant):.2f} relevant abstracts per query on "
        "average. nDCG@10 is BEIR's headline metric; Success@k means at least one relevant abstract in the "
        "top k. The last column is the paired difference from BM25, or for a reranker from its first stage, "
        "with a 95% bootstrap interval over queries."
    )
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "beir_scifact.csv", index=False)
    (args.out / "beir_scifact.md").write_text(note + "\n\n" + df_to_markdown(table) + "\n", encoding="utf-8")
    print(note)
    print()
    print(df_to_markdown(table))


if __name__ == "__main__":
    main()
