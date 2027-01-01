Tune split: 5364 questions from 24 articles. Test split: 5206 questions from 24 articles. Fusion weights and the model reranked in the third first stage (intfloat/e5-base-v2) were chosen by MRR@10 on the tune split; every number below is the test split.

## Reranking the top 20

| Retriever | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Recall@20 | ms/query |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | 0.740 | 0.876 | 0.939 | 0.815 | 0.961 |  |
|   + ms-marco-MiniLM-L6-v2 | 0.857 | 0.943 | 0.960 | 0.900 | 0.961 | 8.093 |
|   + bge-reranker-base | 0.600 | 0.805 | 0.944 | 0.718 | 0.961 | 51.145 |
| BM25 + all-MiniLM-L6-v2 x2 | 0.785 | 0.920 | 0.971 | 0.857 | 0.984 |  |
|   + ms-marco-MiniLM-L6-v2 | 0.868 | 0.958 | 0.982 | 0.914 | 0.984 | 8.431 |
|   + bge-reranker-base | 0.528 | 0.746 | 0.940 | 0.659 | 0.984 | 51.911 |
| BM25 + e5-base-v2 x6 | 0.824 | 0.946 | 0.984 | 0.887 | 0.994 |  |
|   + ms-marco-MiniLM-L6-v2 | 0.869 | 0.963 | 0.989 | 0.917 | 0.994 | 9.270 |
|   + bge-reranker-base | 0.516 | 0.729 | 0.934 | 0.645 | 0.994 | 52.620 |

## What reranking does to the first stage's Recall@1 misses

| First stage | Reranker | misses, same article | fixed, same article | misses, other article | fixed, other article | new misses |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | ms-marco-MiniLM-L6-v2 | 1026 | 0.573 | 325 | 0.563 | 163 |
| BM25 | bge-reranker-base | 1026 | 0.393 | 325 | 0.375 | 1257 |
| BM25 + all-MiniLM-L6-v2 x2 | ms-marco-MiniLM-L6-v2 | 921 | 0.539 | 196 | 0.515 | 169 |
| BM25 + all-MiniLM-L6-v2 x2 | bge-reranker-base | 921 | 0.307 | 196 | 0.209 | 1665 |
| BM25 + e5-base-v2 x6 | ms-marco-MiniLM-L6-v2 | 789 | 0.466 | 129 | 0.395 | 183 |
| BM25 + e5-base-v2 x6 | bge-reranker-base | 789 | 0.290 | 129 | 0.124 | 1845 |
