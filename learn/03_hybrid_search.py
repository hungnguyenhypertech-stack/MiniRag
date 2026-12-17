"""
Step 3: hybrid search (vector + keyword, fused with Reciprocal Rank Fusion).

Embeddings capture meaning ("tiên nghiệm" ~ "prior", even across languages)
but blur exact tokens like names, formulas and numbers ("Clairaut",
"Beta(2, 2)"). BM25 keyword search is the opposite. Combining them gets the
best of both.

    python 03_hybrid_search.py
    python 03_hybrid_search.py "weight decay"

See Section 3 of rag_lib.py for tokenize (Vietnamese-friendly), BM25Index,
reciprocal_rank_fusion and HybridRetriever. The web UI page "03 Hybrid search"
(app_03_hybrid.py) shows the same thing with every score and rank.
"""

import sys

from rag_lib import (
    KEYWORD_QUERIES_VI,
    HybridRetriever,
    chunk_markdown_aware,
    evaluate_retrieval,
    get_embeddings,
    load_golden_set,
    load_markdown_docs,
    print_metrics,
)

chunks = chunk_markdown_aware(load_markdown_docs())  # all of data/, heading-aware chunks
retriever = HybridRetriever(chunks, get_embeddings())
golden = load_golden_set()  # golden_set_vi.json

# --- Look at one query through each retriever ------------------------------
# sys.argv[1] is the first word after the script name, if you typed one.
query = sys.argv[1] if len(sys.argv) > 1 else "Clairaut"
answer_text = "∂²f/∂x∂y = ∂²f/∂y∂x"  # what the right chunk contains for "Clairaut"
print(f"Query: {query!r}\n")  # !r prints the value with quotes
for name, search in [
    ("vector", retriever.vector_search),
    ("keyword (BM25)", retriever.keyword_search),
    ("hybrid (RRF)", retriever.search),
]:
    print(f"{name}:")
    for i, doc in enumerate(search(query, k=3), start=1):
        first_line = doc.page_content.splitlines()[0]
        mark = "  <-- has the answer" if answer_text in doc.page_content else ""
        print(f"  {i}. {first_line}{mark}")
    print()

# --- Score each retriever on the golden set and on keyword-style queries ----
# Full questions usually favour vector search; short exact terms favour BM25.
for set_name, test_set in [("golden_set_vi.json", golden), ("keyword-style queries", KEYWORD_QUERIES_VI)]:
    print(f"=== {set_name} ===")
    for k in (1, 3):
        print(f"Top {k}:")
        print_metrics("  vector only", evaluate_retrieval(retriever.vector_search, test_set, k))
        print_metrics("  keyword only", evaluate_retrieval(retriever.keyword_search, test_set, k))
        print_metrics("  hybrid", evaluate_retrieval(retriever.search, test_set, k))
        print()
