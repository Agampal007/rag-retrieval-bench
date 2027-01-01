BEIR SciFact test split: 300 queries over 5,183 abstracts, 1.13 relevant abstracts per query on average. nDCG@10 is BEIR's headline metric; Success@k means at least one relevant abstract in the top k. The last column is the paired difference from BM25, or for a reranker from its first stage, with a 95% bootstrap interval over queries.

| Retriever | Success@1 | Success@10 | Recall@10 | MRR@10 | nDCG@10 | Change in nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.547 | 0.807 | 0.787 | 0.639 | 0.669 |  |
| all-MiniLM-L6-v2 | 0.503 | 0.793 | 0.783 | 0.605 | 0.645 | -0.024 (-0.063 to +0.015) |
| BM25 + all-MiniLM-L6-v2, fusion x2 (weight from SQuAD) | 0.580 | 0.860 | 0.846 | 0.680 | 0.716 | +0.047 (+0.028 to +0.067) |
| bge-small-en-v1.5 | 0.607 | 0.847 | 0.836 | 0.682 | 0.713 | +0.044 (+0.007 to +0.081) |
| BM25 + bge-small-en-v1.5, fusion x4 (weight from SQuAD) | 0.610 | 0.887 | 0.873 | 0.702 | 0.739 | +0.070 (+0.044 to +0.097) |
| e5-base-v2 | 0.587 | 0.860 | 0.846 | 0.684 | 0.719 | +0.050 (+0.015 to +0.087) |
| BM25 + e5-base-v2, fusion x6 (weight from SQuAD) | 0.627 | 0.883 | 0.875 | 0.715 | 0.751 | +0.082 (+0.057 to +0.107) |
| bge-base-en-v1.5 | 0.617 | 0.883 | 0.874 | 0.703 | 0.740 | +0.071 (+0.036 to +0.108) |
| BM25 + bge-base-en-v1.5, fusion x3 (weight from SQuAD) | 0.613 | 0.893 | 0.882 | 0.708 | 0.745 | +0.076 (+0.052 to +0.101) |
| BM25 -> ms-marco-MiniLM-L6-v2, top 20 | 0.580 | 0.810 | 0.793 | 0.657 | 0.681 | +0.012 (-0.016 to +0.039) |
| BM25 -> bge-reranker-base, top 20 | 0.603 | 0.817 | 0.798 | 0.675 | 0.698 | +0.029 (+0.006 to +0.052) |
| BM25 + e5-base-v2 x6 -> ms-marco-MiniLM-L6-v2, top 20 | 0.587 | 0.860 | 0.848 | 0.672 | 0.708 | -0.043 (-0.066 to -0.020) |
| BM25 + e5-base-v2 x6 -> bge-reranker-base, top 20 | 0.613 | 0.890 | 0.877 | 0.701 | 0.738 | -0.013 (-0.035 to +0.009) |
