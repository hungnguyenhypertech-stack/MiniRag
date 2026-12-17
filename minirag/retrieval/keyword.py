"""
Keyword search (BM25), tokenizers and hybrid search with RRF (was rag_lib.py section 3).
"""

import functools
import re
import unicodedata

from langchain_core.documents import Document

from minirag.common import build_vector_store


# =============================================================================
# Section 3: keyword search (BM25) and hybrid search with Reciprocal Rank Fusion
# =============================================================================

def tokenize(text: str) -> list[str]:
    r"""Turn text into the "words" BM25 counts. Works for Vietnamese and English.

    1. Lowercase, and normalize the accents (NFC). The same Vietnamese letter
       can be stored as one character "ệ" or as "e" + two accent marks;
       NFC makes both the same, otherwise they would never match.
    2. Split into words. \w matches any letter in any language (ă, ơ, đ, λ ...),
       digits and "_". Codes like "e-42", "d_kl" or "1,5" stay whole.
    3. Add pairs of neighbouring words ("bigrams"). Vietnamese writes one
       syllable per space, so "xác suất" (probability) would otherwise be two
       separate words "xác" + "suất", which also appear in other words.
       The pair "xác suất" keeps the real word, so a match on it counts more.
    """
    text = unicodedata.normalize("NFC", text.lower())
    words = re.findall(r"\w+(?:[-.,]\w+)*", text)
    # zip(words, words[1:]) gives (word1, word2), (word2, word3), ...
    bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])]
    return words + bigrams


# --- Level 5.3: other ways to cut Vietnamese text for the keyword side ---------------
# tokenize() above adds EVERY pair of neighbouring syllables. A word segmenter (pyvi,
# underthesea) instead decides which syllables form one word: "xác suất có điều kiện" ->
# "xác_suất | có | điều_kiện". The lab docs/labs/05-hybrid-qdrant.md compares them:
#   syllable           syllables only, no pairs (the control)
#   bigram             syllables + every pair of neighbours (tokenize, the default)
#   pyvi, underthesea  syllables + the multi-syllable words the segmenter finds
#   pyvi-words, ...    the segmenter's words only (a two-syllable word is no longer
#                      split into its syllables)
# A multi-syllable word is written with a space ("xác suất"), the same way tokenize()
# writes a pair, so the two methods produce the same token when they agree.

def syllables(text: str) -> list[str]:
    """Step 1 and 2 of tokenize(): lowercase, NFC, split into words (syllables). No pairs."""
    return re.findall(r"\w+(?:[-.,]\w+)*", unicodedata.normalize("NFC", text.lower()))


@functools.cache
def _segmenter(tool: str):
    """Load a Vietnamese word segmenter once. Each returns the words of a text as a list,
    a multi-syllable word as one item ("xác_suất" for pyvi, "xác suất" for underthesea)."""
    if tool == "pyvi":
        import warnings

        with warnings.catch_warnings():  # pyvi 0.1.1 has an old regex escape warning
            warnings.simplefilter("ignore", SyntaxWarning)
            from pyvi import ViTokenizer
        return lambda text: ViTokenizer.tokenize(text).split()
    if tool == "underthesea":
        from underthesea import word_tokenize

        return word_tokenize
    raise ValueError(f"unknown word segmenter: {tool}")


def segmented_words(text: str, tool: str) -> list[str]:
    """The words a segmenter finds, each one written as its syllables joined by a space."""
    words = []
    for word in _segmenter(tool)(unicodedata.normalize("NFC", text)):
        parts = syllables(word.replace("_", " "))
        if parts:
            words.append(" ".join(parts))
    return words


def make_tokenizer(name: str):
    """A tokenize function by name (see the table above). Unknown names raise ValueError."""
    if name == "bigram":
        return tokenize
    if name == "syllable":
        return syllables
    tool, _, variant = name.partition("-")
    if tool in ("pyvi", "underthesea") and variant in ("", "words"):
        if variant == "words":
            return lambda text: segmented_words(text, tool)
        # syllables + the multi-syllable words only (a single syllable is already in the list)
        return lambda text: syllables(text) + [w for w in segmented_words(text, tool) if " " in w]
    raise ValueError(f"unknown tokenizer: {name}")


TOKENIZERS = ("bigram", "syllable", "pyvi", "underthesea", "pyvi-words", "underthesea-words")
# The keyword tokenizer used by default. docs/labs/05-hybrid-qdrant.md measured the others.
DEFAULT_TOKENIZER = "bigram"


class BM25Index:
    """Classic keyword search. Great at exact terms (error codes, SKUs, names)
    that embeddings tend to blur.

    A "class" bundles data (self.chunks, self.bm25) with functions that use it.
    __init__ runs once when you create the object: BM25Index(chunks).
    """

    def __init__(self, chunks: list[Document], tokenizer=tokenize):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.tokenizer = tokenizer  # tokenize() by default; see make_tokenizer() for the others
        self.bm25 = BM25Okapi([tokenizer(c.page_content) for c in chunks])

    def search_with_scores(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Top k chunks as (chunk, BM25 score) pairs. Chunks with score 0
        (no query word at all) are left out."""
        scores = self.bm25.get_scores(self.tokenizer(query))
        # Sort chunk positions by score, highest first, and keep the top k.
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]

    def search(self, query: str, k: int = 4) -> list[Document]:
        return [doc for doc, score in self.search_with_scores(query, k)]


def rrf_points(rank: int, k: int = 60, weight: float = 1.0) -> float:
    """Points a document at `rank` (1, 2, ...) gets from one list.

    Without a weight: 1 / (k + rank), the formula of the original paper.
    With a weight w: 1 / (k + rank / w). The weight stretches or shrinks the ranks: with
    w = 0.5, rank 2 counts as rank 4. This is the formula Qdrant uses for weighted RRF
    (Rrf(weights=...), Qdrant 1.17+), so the Python and Qdrant versions give the same order.
    A weight of 0 or less switches the list off.
    """
    if weight <= 0:
        return 0.0
    return 1.0 / (k + rank / weight)


def reciprocal_rank_fusion(result_lists: list[list[Document]], k: int = 60,
                           weights: list[float] | None = None) -> list[Document]:
    """Merge several ranked lists into one.

    Each document gets 1 / (k + rank) points from every list it appears in.
    RRF only uses ranks, not raw scores, so it can combine BM25 scores and
    cosine similarities, which live on completely different scales.
    k=60 is the value from the original paper and works well almost everywhere.
    weights (optional, one per list) gives a list more or less say, see rrf_points().
    """
    weights = weights or [1.0] * len(result_lists)
    scores: dict[str, float] = {}
    by_key: dict[str, Document] = {}
    for results, weight in zip(result_lists, weights):
        for rank, doc in enumerate(results, start=1):
            key = doc.page_content  # identical text means the same chunk
            scores[key] = scores.get(key, 0.0) + rrf_points(rank, k, weight)
            by_key[key] = doc
    ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [by_key[key] for key in ranked_keys]


class HybridRetriever:
    """Vector search + keyword search, fused with RRF."""

    def __init__(self, chunks: list[Document], embeddings=None):
        self.vector_store = build_vector_store(chunks, embeddings)
        self.bm25 = BM25Index(chunks)

    def vector_search(self, query: str, k: int = 4) -> list[Document]:
        return self.vector_store.similarity_search(query, k=k)

    def keyword_search(self, query: str, k: int = 4) -> list[Document]:
        return self.bm25.search(query, k=k)

    def search(self, query: str, k: int = 4, candidates: int = 20) -> list[Document]:
        # Ask each retriever for more candidates than we need, then fuse.
        fused = reciprocal_rank_fusion([
            self.vector_search(query, k=candidates),
            self.keyword_search(query, k=candidates),
        ])
        return fused[:k]
