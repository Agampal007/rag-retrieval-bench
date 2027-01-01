Tune split: 5364 questions from 24 articles. Test split: 5206 questions from 24 articles. Fusion weights and the model reranked in the third first stage (intfloat/e5-base-v2) were chosen by MRR@10 on the tune split; every number below is the test split.

| Retriever | Recall@1 | Recall@3 | Recall@10 | MRR@10 | Encode + score (s) |
| --- | --- | --- | --- | --- | --- |
| BM25 alone | 0.740 | 0.876 | 0.939 | 0.815 |  |
| all-MiniLM-L6-v2 alone | 0.618 | 0.805 | 0.918 | 0.723 | 16.525 |
| BM25 + all-MiniLM-L6-v2, fusion x2 | 0.785 | 0.920 | 0.971 | 0.857 |  |
| bge-small-en-v1.5 alone | 0.672 | 0.843 | 0.930 | 0.765 | 8.810 |
| BM25 + bge-small-en-v1.5, fusion x4 | 0.803 | 0.925 | 0.974 | 0.868 |  |
| e5-base-v2 alone | 0.749 | 0.910 | 0.972 | 0.834 | 11.100 |
| BM25 + e5-base-v2, fusion x6 | 0.824 | 0.946 | 0.984 | 0.887 |  |
| bge-base-en-v1.5 alone | 0.700 | 0.863 | 0.951 | 0.790 | 11.642 |
| BM25 + bge-base-en-v1.5, fusion x3 | 0.806 | 0.930 | 0.977 | 0.872 |  |
