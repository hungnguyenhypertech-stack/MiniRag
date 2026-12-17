"""
Cross-encoder reranking, score threshold, MMR (was rag_lib.py section 4).
"""

from langchain_core.documents import Document

from minirag import basics as step01
from minirag.common import RERANKER_MODEL, load_markdown_docs
from minirag.chunking import add_neighbours, body_of, chunk_markdown_aware, is_parent_child
from minirag.retrieval.keyword import HybridRetriever, tokenize


# =============================================================================
# Section 4: reranking
# =============================================================================

# Rerankers that were trained to run in half precision. On a GPU (Apple MPS or CUDA) they
# load in float16: half the memory and about twice as fast, with the same ranking on the
# golden set (docs/labs/03-models.md). On a CPU everything stays in float32.
HALF_PRECISION_RERANKERS = {"BAAI/bge-reranker-v2-m3"}


def load_cross_encoder(model_name: str, max_length: int = 512):
    """Load a cross-encoder from Hugging Face (downloaded once).

    max_length: a (query, chunk) pair longer than this is cut at the end of the chunk.
    """
    from sentence_transformers import CrossEncoder

    kwargs = {}
    if model_name in HALF_PRECISION_RERANKERS and step01.has_gpu():
        import torch

        kwargs["model_kwargs"] = {"dtype": torch.float16}
    return CrossEncoder(model_name, max_length=max_length, **kwargs)


class Reranker:
    """A cross-encoder reads the query and a chunk *together* and scores how
    well the chunk answers the query. That is far more accurate than comparing
    two separately computed embeddings, but too slow to run on every chunk, so
    we only run it on the top ~20 candidates from hybrid search.

    Any cross-encoder on Hugging Face works, for example the ones in RERANKER_MODELS:
    BAAI/bge-reranker-v2-m3 (default) or the smaller and faster multilingual mMARCO model.
    """

    def __init__(self, model_name: str = RERANKER_MODEL, max_length: int = 512):
        self.model_name = model_name
        self.model = load_cross_encoder(model_name, max_length)

    def score(self, query: str, docs: list[Document]) -> list[tuple[Document, float]]:
        """Every (chunk, score) pair, best first."""
        if not docs:
            return []
        scores = self.model.predict([(query, d.page_content) for d in docs], batch_size=16)
        # zip pairs each doc with its score; sort the pairs by score.
        return sorted(zip(docs, (float(s) for s in scores)), key=lambda pair: pair[1], reverse=True)

    def rerank(self, query: str, docs: list[Document], top_n: int = 4) -> list[Document]:
        return [doc for doc, _score in self.score(query, docs)[:top_n]]


def apply_rerank_threshold(scored: list[tuple[Document, float]], threshold: float,
                           floor: float) -> tuple[list[tuple[Document, float]], bool]:
    """Keep only chunks that score well enough with the reranker.

    scored is a list of (chunk, rerank score), best first.
    Returns (kept, refused):
      * chunks scoring at least `threshold` are kept;
      * if none does, the top chunk is still kept when it scores at least `floor`,
        so a question with a weak but right chunk is not refused by mistake;
      * if even the top chunk is below `floor`, nothing is kept and refused is True:
        the app answers NO_ANSWER without calling the LLM.
    """
    if not scored:
        return [], True
    kept = [(doc, score) for doc, score in scored if score >= threshold]
    if kept:
        return kept, False
    if scored[0][1] >= floor:
        return scored[:1], False
    return [], True


# --- Strategy F before the reranker ----------------------------------------------------
# Several children of one parent often rank close together, so 20 child candidates shrink to
# far fewer parents. Each search list therefore asks for CHILD_CANDIDATE_FACTOR times more
# children, and the reranker still gets `candidates` units, the same as for strategy C.
CHILD_CANDIDATE_FACTOR = 3


def first_stage_size(chunks: list[Document], candidates: int) -> int:
    """How many chunks each first-stage list (vector, BM25) should return."""
    return candidates * CHILD_CANDIDATE_FACTOR if is_parent_child(chunks) else candidates


def finish_ranking(scored: list[tuple[Document, float]], order: list[Document] | None = None,
                   mmr_lambda: float | None = None, k: int = 4) -> list[tuple[Document, float]]:
    """The steps after rerank (level 4.3 of docs/UPGRADE_PLAN_vi.md), both optional:
      1. mmr_lambda: reorder the whole list with MMR so near-duplicates move down (mmr_rerank);
      2. order: in the top k (what goes into the prompt), glue on the neighbour of every unit
         cut mid-sentence (add_neighbours). Units below k are left as they are.
    Scores stay with their unit, so apply_rerank_threshold works the same afterwards."""
    if mmr_lambda is not None:
        scored = mmr_rerank(scored, mmr_lambda)
    if order is not None:
        stitched = add_neighbours([doc for doc, _ in scored[:k]], order)
        scored = [(doc, score) for doc, (_, score) in zip(stitched, scored)] + list(scored[k:])
    return scored


# --- MMR: drop near-duplicate chunks after rerank ------------------------------------
# With overlap, or with a lesson that repeats a definition, the top k can hold two chunks
# that say almost the same thing. Maximal Marginal Relevance picks chunks one at a time:
#     MMR = lambda * relevance - (1 - lambda) * (highest similarity to a chunk already picked)
# lambda = 1 is plain rerank order; lower values push near-duplicates down.
MMR_LAMBDA = 0.7


def word_set(text: str) -> set[str]:
    return set(tokenize(body_of(text)))


def text_similarity(a: str | set, b: str | set) -> float:
    """How much two chunks overlap in words (Jaccard on tokenize(), 0 to 1).
    A word measure is enough to catch near-duplicates and needs no extra embedding call,
    which matters for strategy F: parents are never embedded. Accepts texts or word_set()s."""
    ta = a if isinstance(a, set) else word_set(a)
    tb = b if isinstance(b, set) else word_set(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def mmr_rerank(scored: list[tuple[Document, float]], lambda_: float = MMR_LAMBDA,
               top_n: int | None = None) -> list[tuple[Document, float]]:
    """Reorder (chunk, rerank score) pairs, best first, with MMR.

    Rerank scores live on different scales (0 to 1 for bge-reranker, logits for mmarco),
    so they are min-max scaled to 0..1 inside the candidate list first. Every pair keeps its
    own rerank score, so the threshold of apply_rerank_threshold still applies afterwards.
    """
    if len(scored) < 2:
        return list(scored)
    values = [s for _, s in scored]
    low, high = min(values), max(values)
    relevance = [(s - low) / (high - low) if high > low else 1.0 for s in values]
    words = [word_set(doc.page_content) for doc, _ in scored]
    left = list(range(len(scored)))
    picked: list[int] = []
    best_sim = [0.0] * len(scored)  # highest similarity of each candidate to the picked ones
    top_n = top_n or len(scored)
    while left and len(picked) < top_n:
        i = max(left, key=lambda j: lambda_ * relevance[j] - (1 - lambda_) * best_sim[j])
        picked.append(i)
        left.remove(i)
        for j in left:
            best_sim[j] = max(best_sim[j], text_similarity(words[i], words[j]))
    return [scored[i] for i in picked]


class RAGRetriever:
    """The full retrieval stack used by steps 5 to 7:
    markdown-aware chunks -> hybrid search (20 candidates) -> rerank -> top 4.
    """

    def __init__(self, embeddings=None, reranker_model: str = RERANKER_MODEL):
        self.chunks = chunk_markdown_aware(load_markdown_docs())
        self.hybrid = HybridRetriever(self.chunks, embeddings)
        self.reranker = Reranker(reranker_model)

    def search(self, query: str, k: int = 4) -> list[Document]:
        candidates = self.hybrid.search(query, k=20, candidates=20)
        return self.reranker.rerank(query, candidates, top_n=k)
