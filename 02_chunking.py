"""
Step 2: chunking strategy.

Chunking is the single biggest lever on retrieval quality, and you can
measure it without calling Claude at all. This script builds three indexes
from the same documents (everything in data/) and scores each one against
golden_set_vi.json (questions about the Vietnamese lessons).

    python 02_chunking.py

Strategies (see Section 2 of rag_lib.py):
  A. fixed 300 characters : cuts mid-sentence, no context
  B. recursive 800 / 100   : respects paragraphs and sentences
  C. markdown-aware        : one section per chunk + a contextual header
"""

from rag_lib import (
    build_vector_store,
    chunk_fixed,
    chunk_markdown_aware,
    chunk_recursive,
    evaluate_retrieval,
    get_embeddings,
    load_golden_set,
    load_markdown_docs,
    print_metrics,
)

docs = load_markdown_docs()
golden = load_golden_set()
embeddings = get_embeddings()  # load the model once and reuse it

# A dict maps a name to a list of chunks.
strategies = {
    "A. fixed 300 chars": chunk_fixed(docs, size=300),
    "B. recursive 800/100": chunk_recursive(docs, size=800, overlap=100),
    "C. markdown-aware": chunk_markdown_aware(docs, size=800, overlap=100),
}

print("Chunk statistics")
for name, chunks in strategies.items():  # .items() gives (key, value) pairs
    sizes = [len(c.page_content) for c in chunks]
    print(f"  {name:<24} {len(chunks):>3} chunks, average {sum(sizes) // len(sizes)} characters")

print("\nAn example chunk from strategy C (note the header on the first line):")
print("-" * 60)
print(strategies["C. markdown-aware"][5].page_content)
print("-" * 60)

for k in (1, 3):
    print(f"\nRetrieval quality with vector search, top {k} (higher is better)")
    for name, chunks in strategies.items():
        store = build_vector_store(chunks, embeddings)
        # A lambda is a tiny unnamed function: here it adapts the store to
        # the (query, k) signature that evaluate_retrieval expects.
        metrics = evaluate_retrieval(lambda q, k: store.similarity_search(q, k=k), golden, k=k)
        print_metrics(name, metrics)

print("""
What to look for:
  * Fixed-size chunks split facts across boundaries, so the evidence text is
    often not in any single chunk.
  * Section-aware chunks with a contextual header usually rank the right chunk
    first more often (higher MRR at top 1).
Try it: change size= and overlap= above and re-run. Small changes matter.""")
