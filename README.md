# Hybrid Retrieval-Augmented Generation (RAG) Engine

A production-shaped RAG stack built from scratch — no vector database, no network.

## Pipeline
1. **Recursive chunking** with token budget + overlap (prevents boundary-straddled answers)
2. **Dense index** — TF-IDF → Truncated SVD (LSA) → L2-normalised embeddings
3. **Sparse index** — Okapi BM25 (k1=1.5, b=0.75)
4. **Hybrid fusion** — Reciprocal Rank Fusion, no score calibration needed
5. **Reranking** — cross-encoder surrogate: term coverage + min-window proximity + semantics
6. **MMR** diversity selection to de-duplicate near-identical chunks
7. **Grounded synthesis** with inline `[n]` citations
8. **Hallucination guard** — unsupported sentences are dropped before emission
9. **RAGAS-style evaluation** — context precision / recall, faithfulness, answer hit rate

## Result (golden set, 5 queries)
| Metric | Score |
|---|---|
| Context recall | 1.00 |
| Answer hit rate | 1.00 |
| Faithfulness | 0.94 |

## Run
```
python main.py
```
