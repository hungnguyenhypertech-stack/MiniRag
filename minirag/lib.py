"""
minirag/lib.py: one import for everything the old rag_lib.py offered (the lessons and eval_cli use it).
The code itself lives in these modules:

    Section 0  minirag/common.py               settings, loading documents, models
    Section 2  minirag/chunking.py             chunking strategies, parent-child (F), neighbours
    Section 3  minirag/retrieval/keyword.py    BM25 + hybrid search with RRF
    Section 4  minirag/retrieval/rerank.py     cross-encoder reranking, threshold, MMR
    Section 5  minirag/generation.py           grounded answers with citations (Anthropic SDK)
    Section 6  minirag/evaluation/metrics.py   hit rate, MRR, recall@k, nDCG

learn/rag_lib.py re-exports this module, so `import rag_lib` keeps working in the lessons.
"""

from minirag import basics as step01  # noqa: F401  (01_minimal_rag.py, shared copy)
from minirag.common import (  # noqa: F401
    GOLDEN_DIR,
    CHARS_PER_TOKEN,
    CLAUDE_EFFORT,
    CLAUDE_MODEL,
    DATA_DIR,
    EMBEDDING_MAX_TOKENS,
    EMBEDDING_MODEL,
    EMBEDDING_MODELS,
    GOLDEN_SETS,
    GOLDEN_SET_PATH,
    KEYWORD_QUERIES_VI,
    NO_ANSWER,
    PAGE_QUESTION_SETS,
    PROJECT_DIR,
    PROMPT_RESERVE_TOKENS,
    RERANKER_MODEL,
    RERANKER_MODELS,
    RERANK_THRESHOLDS,
    answer_token_budget,
    build_context,
    build_vector_store,
    embedding_max_tokens,
    embedding_token_counts,
    embedding_tokenizer,
    estimate_tokens,
    format_chunks,
    get_chat_model,
    get_embeddings,
    load_golden_set,
    load_markdown_docs,
)
from minirag.chunking import (  # noqa: F401
    CHILD_OVERLAP,
    CHILD_SIZE,
    PARENT_CHILD_HEADER,
    PARENT_SIZE,
    _merge,
    _place,
    add_neighbours,
    body_of,
    chunk_fixed,
    chunk_markdown_aware,
    chunk_parent_child,
    chunk_recursive,
    ends_mid_sentence,
    is_parent_child,
    parent_of,
    reading_order,
    starts_mid_sentence,
    to_parents,
)
from minirag.retrieval.keyword import (  # noqa: F401
    BM25Index,
    DEFAULT_TOKENIZER,
    HybridRetriever,
    TOKENIZERS,
    _segmenter,
    make_tokenizer,
    reciprocal_rank_fusion,
    rrf_points,
    segmented_words,
    syllables,
    tokenize,
)
from minirag.retrieval.rerank import (  # noqa: F401
    CHILD_CANDIDATE_FACTOR,
    HALF_PRECISION_RERANKERS,
    MMR_LAMBDA,
    RAGRetriever,
    Reranker,
    apply_rerank_threshold,
    finish_ranking,
    first_stage_size,
    load_cross_encoder,
    mmr_rerank,
    text_similarity,
    word_set,
)
from minirag.generation import (  # noqa: F401
    CITATION_SYSTEM_PROMPT,
    FALLBACK_MODELS,
    answer_with_citations,
    chunks_to_document_blocks,
)
from minirag.evaluation.metrics import (  # noqa: F401
    METRIC_KEYS,
    NO_EVIDENCE_CATEGORIES,
    _averages,
    _contains,
    evaluate_retrieval,
    evidence_pieces,
    is_scored,
    print_metrics,
    score_ranking,
    validate_evidence,
)
