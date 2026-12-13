"""
Step 5: grounded answers with citations.

The full pipeline so far (markdown-aware chunks, hybrid search, reranking),
plus Claude's native citations. This step talks to Claude through the
official Anthropic SDK directly, so you also see what the raw API looks like
underneath LangChain.

    python 05_citations.py
    python 05_citations.py "Kỳ vọng và phương sai của phân phối Poisson bằng bao nhiêu?"

See Section 5 of rag_lib.py for answer_with_citations().
"""

import sys

from rag_lib import RAGRetriever, answer_with_citations

questions = sys.argv[1:] or [
    "MAP khác MLE ở điểm nào, và vì sao điều chuẩn L2 lại tương đương với MAP?",
    "Giá vé máy bay từ Hà Nội vào Sài Gòn là bao nhiêu?",  # not in the lessons: should say "I don't know"
]

retriever = RAGRetriever()

for question in questions:
    chunks = retriever.search(question, k=4)
    result = answer_with_citations(question, chunks)

    print("=" * 70)
    print(f"Q: {question}\n")
    print(f"A: {result['answer']}\n")
    for source in result["sources"]:
        print(f"[{source['n']}] {source['title']}")
        for quote in source["quotes"]:
            print(f'      "{quote}"')
    usage = result["usage"]
    print(f"\n(tokens: {usage.input_tokens} in, {usage.output_tokens} out)")
