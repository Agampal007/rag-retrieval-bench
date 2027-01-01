Test split, 5206 questions. 8.1% of the 2067 paragraphs are longer than all-MiniLM-L6-v2's 256-token input limit and are cut off when embedded whole.

| Retriever | Unit scored | Units | Recall@1 | Recall@3 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 | whole paragraph | 2067 | 0.740 | 0.876 | 0.939 | 0.815 |
| BM25 | 1-sentence windows | 10413 | 0.697 | 0.836 | 0.908 | 0.774 |
| BM25 | 2-sentence windows | 8398 | 0.728 | 0.862 | 0.930 | 0.801 |
| BM25 | 3-sentence windows | 6540 | 0.736 | 0.868 | 0.936 | 0.808 |
| all-MiniLM-L6-v2 | whole paragraph | 2067 | 0.618 | 0.805 | 0.918 | 0.723 |
| all-MiniLM-L6-v2 | 1-sentence windows | 10413 | 0.703 | 0.870 | 0.951 | 0.794 |
| all-MiniLM-L6-v2 | 2-sentence windows | 8398 | 0.687 | 0.852 | 0.944 | 0.779 |
| all-MiniLM-L6-v2 | 3-sentence windows | 6540 | 0.661 | 0.834 | 0.934 | 0.757 |
