"""
Step 4: reranking.

Two-stage retrieval, the standard production pattern:
  stage 1, recall:    a fast retriever (hybrid search) fetches ~20 candidates
  stage 2, precision: a slower, smarter cross-encoder re-scores those 20
                      and we keep only the best 4 for Claude

    python 04_reranking.py

See Section 4 of rag_lib.py for the Reranker class.
"""

import time

from rag_lib import (
    HybridRetriever,
    Reranker,
    chunk_markdown_aware,
    evaluate_retrieval,
    get_embeddings,
    load_golden_set,
    load_markdown_docs,
    print_metrics,
)

chunks = chunk_markdown_aware(load_markdown_docs())
hybrid = HybridRetriever(chunks, get_embeddings())
reranker = Reranker()  # BAAI/bge-reranker-v2-m3, downloads ~2.3 GB the first time
golden = load_golden_set()  # golden_set_vi.json
# Note: the default reranker is set by RERANKER_MODEL (in .env or rag_lib.py). The
# smaller cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 is faster; docs/labs/03-models.md
# compares the two on the 60-question golden set.


def hybrid_then_rerank(query: str, k: int = 4):
    candidates = hybrid.search(query, k=20, candidates=20)
    return reranker.rerank(query, candidates, top_n=k)


# --- One question, before and after reranking ------------------------------
query = "Vì sao thêm tiên nghiệm lại giống như điều chuẩn?"  # answer: MAP section of 04-bayesian.html
print(f"Query: {query}\n")
print("Hybrid order:")
for i, doc in enumerate(hybrid.search(query, k=4), start=1):
    print(f"  {i}. {doc.page_content.splitlines()[0]}")
print("After reranking:")
for i, doc in enumerate(hybrid_then_rerank(query, k=4), start=1):
    print(f"  {i}. {doc.page_content.splitlines()[0]}")

# --- Metrics ----------------------------------------------------------------
for k in (1, 3):
    print(f"\nTop {k}:")
    print_metrics("  hybrid", evaluate_retrieval(hybrid.search, golden, k))
    print_metrics("  hybrid + rerank", evaluate_retrieval(hybrid_then_rerank, golden, k))

# --- Cost of reranking -------------------------------------------------------
start = time.perf_counter()
for item in golden:
    hybrid_then_rerank(item["question"])
elapsed = (time.perf_counter() - start) / len(golden)
print(f"\nAverage time per query with reranking: {elapsed * 1000:.0f} ms on this machine.")
print("Reranking trades some latency for precision. Measure both before adopting it.")
