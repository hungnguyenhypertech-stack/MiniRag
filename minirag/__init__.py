"""
minirag: the shared core of MiniRag.

Everything that is not user interface lives here, so the Streamlit pages, the FastAPI app
and eval_cli.py run exactly the same pipeline:

    basics.py               settings, loader, embeddings, LLM (shared copy of 01_minimal_rag.py)
    common.py               model lists, golden sets, token budgets
    chunking.py             chunking strategies A to F, contextual chunking
    retrieval/keyword.py    BM25, tokenizers, hybrid search with RRF
    retrieval/rerank.py     cross-encoder reranking, threshold, MMR
    retrieval/pipeline.py   hybrid + rerank + threshold as the pages and the agent run it
    store.py                Qdrant (dense and hybrid collections)
    generation.py           grounded answers through the Anthropic SDK
    citations.py            answers with numbered sources and the citation check
    evaluation/metrics.py   hit rate, MRR, recall@k, nDCG
    evaluation/judge.py     LLM-as-judge and saved runs
    evaluation/agentic.py   scoring one question run through the agent
    agents/graph.py         the LangGraph agent (level 6, unchanged)
    tracing.py              spans and traces (logs/traces.jsonl)

Nothing in this package imports Streamlit or FastAPI.
"""
