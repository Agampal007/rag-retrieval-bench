# rag-retrieval-bench

[![CI](https://github.com/Agampal007/rag-retrieval-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Agampal007/rag-retrieval-bench/actions/workflows/ci.yml)

A small, reproducible benchmark for the **retrieval step of a RAG pipeline**. It measures how often a retriever puts the paragraph containing the answer in the top-k results, using the 10,570 questions and 2,067 paragraphs of the SQuAD v1.1 dev set.

It compares five retrievers behind one two-method interface (`fit`, `score`), all implemented from scratch on NumPy/SciPy/scikit-learn, with no model downloads and no API keys:

| Retriever | What it is |
| --- | --- |
| TF-IDF | Cosine similarity over sublinear TF-IDF vectors |
| TF-IDF + bigrams | Same, with unigrams and bigrams |
| BM25 | Okapi BM25 (Lucene-style IDF), written with sparse matrix algebra |
| LSA | TF-IDF, then 256-dimensional truncated SVD: a model-free stand-in for dense retrieval |
| BM25 + LSA (RRF) | Reciprocal Rank Fusion of BM25 and LSA |

Later experiments add neural models, run locally: [embedding models and fusion](#dense-retrieval-and-fusion), [cross-encoder reranking](#reranking-the-top-20), [sentence windows instead of paragraphs](#sentence-windows-instead-of-paragraphs), and [the same retrievers on a second dataset](#does-it-hold-on-another-dataset-beir-scifact).

**Best result:** BM25 fused with `e5-base-v2`, then a small cross-encoder over the top 20, puts the right paragraph first for 86.9% of held-out questions, against 74.0% for BM25.

## Results

Single relevant paragraph per question, 10,570 questions, ranking over all 2,067 paragraphs.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF | 0.707 | 0.854 | 0.891 | 0.931 | 0.788 | 0.823 |
| TF-IDF + bigrams | 0.725 | 0.859 | 0.893 | 0.932 | 0.798 | 0.831 |
| **BM25** | **0.748** | **0.874** | **0.906** | **0.938** | **0.817** | **0.847** |
| LSA | 0.507 | 0.695 | 0.766 | 0.851 | 0.617 | 0.673 |
| BM25 + LSA (RRF) | 0.574 | 0.792 | 0.847 | 0.914 | 0.695 | 0.748 |

![Recall@k curves for the five retrievers](results/recall_at_k.png)

### What the numbers say

- **BM25 is the strongest retriever here**, ahead of TF-IDF by 4.1 points of Recall@1 and 2.9 points of MRR@10. Bigrams help TF-IDF a little (+1.8 points Recall@1) but do not close the gap.
- **Fusion with a weaker retriever hurt, and how you fuse matters.** Adding LSA to BM25 through RRF lowered Recall@1 from 0.748 to 0.574, and every non-zero LSA weight I tried scored below BM25 alone. Fusing z-scored scores instead degrades much more gently (0.746 at LSA weight 0.1, 0.718 at equal weights) but still never beats BM25 alone (`results/fusion_sweep.md`). Rank-based fusion throws away how far apart documents are in each retriever's scores, so a clearly weaker ranker mostly adds noise. A neural embedding model behaved very differently from LSA; see [Dense retrieval and fusion](#dense-retrieval-and-fusion).
- **Most misses are the right article, wrong paragraph.** Of BM25's 2,665 Recall@1 misses, 75.8% have a top-1 paragraph from the correct article, and only 3.6% have a gold paragraph with no indexed term in common with the question (`results/bm25_miss_analysis.md`). The hard part of this task is choosing between neighbouring paragraphs on the same topic, not finding the topic.
- **Question type barely matters for lexical retrieval.** BM25 Recall@1 stays between 0.709 (`where`) and 0.753 (`when`, `how`) across question types with 400+ examples (`results/recall1_by_question_type.md`).
- **BM25 parameters matter less than the choice of BM25.** Across a 5x5 grid, MRR@10 ranges from 0.779 to 0.829 (default k1=1.5, b=0.75 gives 0.817). Switching length normalisation off (b=0) is consistently the worst setting.

![BM25 MRR@10 across k1 and b](results/bm25_grid.png)

## Dense retrieval and fusion

I added a neural embedding model, `all-MiniLM-L6-v2` (sentence-transformers, run locally), and fused it with BM25 in two ways: by ranks (RRF) and by z-scored scores at several dense weights. Same 10,570 questions and 2,067 paragraphs. Full output, including timings, is in `results/dense_all-MiniLM-L6-v2.md`.

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.748 | 0.874 | 0.906 | 0.938 | 0.817 | 0.847 |
| all-MiniLM-L6-v2 | 0.625 | 0.808 | 0.864 | 0.917 | 0.727 | 0.773 |
| BM25 + MiniLM, RRF (ranks) | 0.699 | 0.885 | 0.926 | 0.960 | 0.798 | 0.838 |
| BM25 + MiniLM, score fusion (dense x0.25) | 0.763 | 0.888 | 0.917 | 0.949 | 0.831 | 0.860 |
| BM25 + MiniLM, score fusion (dense x0.5) | 0.771 | 0.897 | 0.926 | 0.955 | 0.840 | 0.868 |
| BM25 + MiniLM, score fusion (dense x1, equal weights) | 0.784 | 0.908 | 0.938 | 0.963 | 0.852 | 0.879 |
| BM25 + MiniLM, score fusion (dense x2) | 0.794 | 0.920 | 0.948 | 0.971 | 0.861 | 0.888 |

- **On its own, MiniLM is weaker than BM25 here** (Recall@1 0.625 against 0.748). SQuAD questions share many words with their paragraph, which favours lexical matching.
- **Score fusion beat BM25 at every weight I tried**, and kept improving as the dense weight grew. With equal weights and no tuning, Recall@1 rose from 0.748 to 0.784, MRR@10 from 0.817 to 0.852 and Recall@10 from 0.938 to 0.963. At dense x2, MRR@10 reached 0.861 and Recall@10 0.971.
- **Rank fusion (RRF) was mixed.** It raised deeper recall (Recall@5 0.926 against 0.906, Recall@10 0.960 against 0.938) but lowered Recall@1 (0.699 against 0.748) and MRR@10 (0.798 against 0.817). RRF with LSA lowered every metric, including deeper recall, so the neural model is a better partner even under rank fusion.
- **LSA did not help in fusion at any weight; the neural model helped at every weight.** Both are weaker than BM25 alone, so being weaker is not what decides it. This experiment does not show what does; how different the two retrievers' mistakes are is a plausible cause I did not test.

To reproduce:

```bash
pip install -e ".[dense]"
python scripts/download_data.py  # once, if data/ is missing
python scripts/run_dense.py     # downloads all-MiniLM-L6-v2 (about 90 MB)
python scripts/run_heldout_fusion.py  # fusion weight chosen on held-out articles
```

### Choosing the weight on held-out questions

The sweep above reports its best weight on the same questions it was chosen on. To check that the
gain is real, `scripts/run_heldout_fusion.py` splits the questions by Wikipedia article: the weight
is chosen by MRR@10 on 24 articles (5,364 questions) and everything below is measured on the other
24 (5,206 questions). Full output: `results/heldout_fusion.md`.

| Retriever (test split) | Recall@1 | Recall@3 | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| BM25 alone | 0.740 | 0.876 | 0.939 | 0.815 | 0.845 |
| all-MiniLM-L6-v2 alone | 0.618 | 0.805 | 0.918 | 0.723 | 0.770 |
| Fusion, equal weights (x1) | 0.775 | 0.910 | 0.963 | 0.847 | 0.876 |
| **Fusion, weight chosen on the tune split (x2)** | **0.785** | **0.920** | **0.971** | **0.857** | **0.885** |
| Fusion, best weight on the test split (x3, optimistic) | 0.784 | 0.921 | 0.973 | 0.857 | 0.886 |

- **The fusion gain holds on unseen articles.** With the weight chosen on other articles, fusion
  lifts MRR@10 from 0.815 to 0.857 and Recall@1 from 0.740 to 0.785 over BM25.
- **Tuning the weight cost almost nothing in optimism.** The weight picked on the tune split (x2)
  scores within 0.001 of the best weight picked on the test split itself.
- **The best weight is found.** MRR@10 on both splits peaks at a dense weight of 2-3 and falls
  after that: 0.857 at x2, 0.847 at x6 and 0.804 at x16 on the test split. The original sweep
  stopped at x2 while still improving, so it had not yet reached that peak.

### Stronger embedding models

`scripts/run_rerank.py` repeats the held-out protocol with three more embedding models. Each fusion
weight is chosen on the tune articles; the table is the test articles
(`results/embeddings_heldout.md`).

| Retriever (test split) | Recall@1 | Recall@10 | MRR@10 | Fused with BM25: Recall@1 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.740 | 0.939 | 0.815 | | | |
| all-MiniLM-L6-v2 | 0.618 | 0.918 | 0.723 | 0.785 | 0.971 | 0.857 |
| bge-small-en-v1.5 | 0.672 | 0.930 | 0.765 | 0.803 | 0.974 | 0.868 |
| bge-base-en-v1.5 | 0.700 | 0.951 | 0.790 | 0.806 | 0.977 | 0.872 |
| **e5-base-v2** | **0.749** | **0.972** | **0.834** | **0.824** | **0.984** | **0.887** |

- **Only e5-base-v2 beats BM25 on its own**, by 0.8 points of Recall@1 and 2.0 of MRR@10.
- **Fusion helps every model, and a better model makes a better partner.** Even e5, already ahead
  of BM25, gains 7.5 points of Recall@1 from being fused with it.
- bge and e5 were trained with a short instruction in front of each query (and, for e5, each
  passage). The benchmark adds them; `RETRIEVAL_PREFIXES` in `retrievers.py` has the exact strings.

## Reranking the top 20

Most BM25 misses are the right article but the wrong paragraph. A cross-encoder reads the question
and a paragraph together, so it can judge which paragraph answers the question. It is too slow for
the whole corpus, so it re-orders only the first stage's top 20 (`results/rerank.md`).

| First stage (test split) | Reranker | Recall@1 | Recall@10 | MRR@10 | ms per query |
| --- | --- | --- | --- | --- | --- |
| BM25 | none | 0.740 | 0.939 | 0.815 | |
| | ms-marco-MiniLM-L6-v2 | 0.857 | 0.960 | 0.900 | 8 |
| | bge-reranker-base | 0.600 | 0.944 | 0.718 | 51 |
| BM25 + all-MiniLM-L6-v2 | none | 0.785 | 0.971 | 0.857 | |
| | ms-marco-MiniLM-L6-v2 | 0.868 | 0.982 | 0.914 | 8 |
| | bge-reranker-base | 0.528 | 0.940 | 0.659 | 52 |
| BM25 + e5-base-v2 | none | 0.824 | 0.984 | 0.887 | |
| | **ms-marco-MiniLM-L6-v2** | **0.869** | **0.989** | **0.917** | 9 |
| | bge-reranker-base | 0.516 | 0.934 | 0.645 | 53 |

- **The small reranker fixes over half of the misses it was added for.** On BM25 it moves the gold
  paragraph to the top for 57% of the 1,026 right-article misses and 56% of the 325 others, and
  breaks 163 questions BM25 had right.
- **With a reranker, the first stage matters much less.** BM25 alone trails the best fusion by 8.3
  points of Recall@1 before reranking and by 1.2 after it.
- **The larger reranker made things worse**, and by more the better its input was. That looked like
  a bug, so I checked: the weights match their published checksum, the token ids are right,
  batched and one-at-a-time scores agree, sampled questions have no tied top scores, and on SciFact (below) the same code
  makes it the better of the two. In the five wrong rankings I read, it preferred a paragraph broadly
  about the topic to the one holding the detail asked for. Why it does so was not tested.

The times are batched throughput on a laptop RTX 5090, not the latency of a single query.

## Sentence windows instead of paragraphs

A question is usually answered by one sentence, which a whole paragraph can dilute.
`scripts/run_chunking.py` scores overlapping windows of 1, 2 or 3 sentences and gives each
paragraph the score of its best window (`results/chunking.md`).

| Unit scored (test split) | Units | BM25 Recall@1 | BM25 MRR@10 | MiniLM Recall@1 | MiniLM MRR@10 |
| --- | --- | --- | --- | --- | --- |
| Whole paragraph | 2,067 | **0.740** | **0.815** | 0.618 | 0.723 |
| 3-sentence windows | 6,540 | 0.736 | 0.808 | 0.661 | 0.757 |
| 2-sentence windows | 8,398 | 0.728 | 0.801 | 0.687 | 0.779 |
| 1-sentence windows | 10,413 | 0.697 | 0.774 | **0.703** | **0.794** |

- **Smaller chunks help the embedding model and hurt BM25.** MiniLM gains 8.5 points of Recall@1
  from single sentences. BM25 loses 4.3, probably because a question's words are spread over several
  sentences and a window sees only some of them.
- **Truncation can explain only part of MiniLM's gain.** It reads at most 256 tokens, and only 8.1%
  of the paragraphs are longer than that.
- **There is no one best chunk size**, so tune it per retriever. Fusing BM25 on paragraphs with
  MiniLM on sentences is the obvious next step and was not tried.

## Does it hold on another dataset? BEIR SciFact

SciFact pairs 300 scientific claims with the abstracts, out of 5,183, that support or refute them.
Nothing was tuned on it: the fusion weights and the embedding model to rerank are the ones chosen on
SQuAD. As a check on the code, BM25 scores 0.669 nDCG@10 against a published 0.665, and the three bge
and e5 models match the SciFact scores on their model cards to three decimals
(`results/beir_scifact.md`).

| Retriever | nDCG@10 | Change (95% interval) |
| --- | --- | --- |
| BM25 | 0.669 | |
| all-MiniLM-L6-v2 | 0.645 | -0.024 (-0.063 to +0.015) |
| bge-small-en-v1.5 | 0.713 | +0.044 (+0.007 to +0.081) |
| e5-base-v2 | 0.719 | +0.050 (+0.015 to +0.087) |
| bge-base-en-v1.5 | 0.740 | +0.071 (+0.036 to +0.108) |
| BM25 + all-MiniLM-L6-v2, x2 | 0.716 | +0.047 (+0.028 to +0.067) |
| BM25 + bge-small-en-v1.5, x4 | 0.739 | +0.070 (+0.044 to +0.097) |
| BM25 + bge-base-en-v1.5, x3 | 0.745 | +0.076 (+0.052 to +0.101) |
| **BM25 + e5-base-v2, x6** | **0.751** | +0.082 (+0.057 to +0.107) |
| BM25, then ms-marco-MiniLM-L6-v2 | 0.681 | +0.012 (-0.016 to +0.039) |
| BM25, then bge-reranker-base | 0.698 | +0.029 (+0.006 to +0.052) |
| BM25 + e5, then ms-marco-MiniLM-L6-v2 | 0.708 | -0.043 (-0.066 to -0.020) |
| BM25 + e5, then bge-reranker-base | 0.738 | -0.013 (-0.035 to +0.009) |

The change is from BM25 or, for a reranker, from its own first stage, paired by query.

- **Fusion carries over.** With weights chosen on Wikipedia questions, all four fusions beat BM25 on
  scientific claims, and BM25 + e5-base-v2 is the best of them on both datasets.
- **Reranking does not.** The reranker that added 4.5 points of Recall@1 to the best fusion on SQuAD
  costs it 0.043 nDCG@10 here, and the one that failed on SQuAD is the better of the two. A reranker
  has to be tested on your own data before it goes into a pipeline.
- **Which embedding model is best alone also changes**: e5-base-v2 on SQuAD, bge-base-en-v1.5 here.
  With 300 queries the intervals are wide, and that particular gap was not tested.

## Read this before quoting the numbers

- **The corpus is small and the questions are easy for lexical search.** SQuAD annotators wrote each question while looking at its paragraph, so questions share many words with their answer paragraph. The SQuAD scores are not comparable to BEIR or MS MARCO, and they say little about how BM25 would do on a large, noisy corpus. SciFact is a second domain, but it is small too.
- **LSA is not a neural dense retriever.** It is a cheap latent-semantic baseline. The neural models are evaluated separately.
- **The first dense table was not held out.** Its weight sweep stopped at 2 and was scored on the questions it was chosen on. The held-out tables after it fix both. The `ms/query` column in `results/dense_all-MiniLM-L6-v2.md` (measured on my own PC) is not comparable across rows: after the dense row, query embeddings are cached, so the fusion rows leave out encoding time.
- **The k1/b grid and the fusion-weight sweeps are evaluated on the same questions as the headline table.** Treat the best cells as optimistic. The headline BM25 row uses the default parameters, not the tuned ones.
- **Ties are scored pessimistically.** If the gold paragraph ties with other paragraphs (for example, all-zero scores), it is ranked below all of them.
- **Training overlap was not checked.** The neural models were trained on public question-answering data. None of it was checked for overlap with the SQuAD dev set or SciFact.
- **One gold paragraph per question on SQuAD.** A different paragraph that also answers the question is counted as a miss.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python scripts/download_data.py      # SQuAD v1.1 dev, checksum-verified
python -m ragbench.run               # tables, CSVs and ranks in ./results
python -m ragbench.plots             # figures in ./results
python scripts/miss_analysis.py      # BM25 failure breakdown
pytest                               # 42 unit tests
```

The embedding, reranking, chunking and SciFact experiments need models from Hugging Face, and a GPU
to finish in reasonable time:

```bash
pip install -e ".[dense,beir]"
python scripts/run_rerank.py         # stronger embedders, then cross-encoders over the top 20
python scripts/run_chunking.py       # paragraphs against 1-, 2- and 3-sentence windows
python scripts/download_beir.py      # BEIR SciFact, pinned revisions
python scripts/run_beir.py           # the same retrievers on SciFact; run run_rerank.py first
```

`python -m ragbench.run --limit 500 --skip-grid` gives a quick sanity run. All numbers are deterministic (fixed seeds, fixed dataset checksum).

## Method

- **Documents**: every SQuAD paragraph (2,067). **Queries**: every question (10,570). **Gold**: the paragraph the question was written about.
- **Tokenisation**: lowercase, `\b\w+\b`, English stop words removed.
- **BM25**: `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`, term weight `tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avglen))`. Verified against a hand-computed score in `tests/test_retrievers.py`.
- **RRF**: `score(d) = sum_r w_r / (60 + rank_r(d))`.
- **Score fusion**: `score(d) = sum_r w_r * z_r(d)`, where `z_r` standardises retriever r's scores across documents for each query.
- **Dense retriever**: cosine similarity between embeddings from any `encode(list[str]) -> array` function. Embeddings are cached by text, so sweeps do not re-encode.
- **Metrics**: with one relevant document per query, everything is a function of its 1-based rank: Recall@k = share of queries with rank <= k, MRR@10 = mean of 1/rank (0 beyond 10), nDCG@10 = mean of 1/log2(rank + 1) (0 beyond 10).

## Layout

```
src/ragbench/
  data.py        SQuAD loader, question-type tagging
  retrievers.py  TF-IDF, BM25, LSA, dense, RRF and score fusion behind fit()/score()
  dense_experiment.py  BM25 vs dense vs fusion for any embedding function
  heldout.py     split by article, fusion ranks per weight, weight selection
  rerank.py      cross-encoder over a first stage's top documents, and which misses it fixes
  chunking.py    sentence windows, each paragraph scored by its best window
  beir.py        BEIR loader, and metrics for questions with several relevant documents
  metrics.py     rank-based Recall@k, MRR@k, nDCG@k
  evaluate.py    benchmark loop, per-question-type breakdown
  run.py         CLI: all tables and CSVs
  plots.py       figures
scripts/         dataset downloads, BM25 miss analysis, and one script per experiment
tests/           42 unit tests (metrics, retrievers, fusion, dense, held-out split, reranking,
                 chunking, BEIR metrics, data loader)
results/         committed outputs from the run described above
```

## Roadmap

- Fuse BM25 on paragraphs with an embedding model on sentence windows, since each does best on a different unit.
- A larger BEIR corpus: SciFact has 5,183 documents, so it says nothing about scale.
- Use [vectordb](https://github.com/Agampal007/vectordb) as an approximate-search backend and measure what it costs in recall.

## License

MIT
