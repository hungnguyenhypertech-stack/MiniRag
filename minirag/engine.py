"""
minirag/engine.py: build the pipeline and the agent graph from a named profile.

The API (and later eval runs started from the Studio) call this instead of wiring the pieces by
hand. It builds exactly what eval_cli.py and page 07 build by default: strategy C chunks, the Qdrant
store, BM25 in memory with the bigram tokenizer, the cross-encoder reranker, and the level-6 graph
from minirag/agents/graph.py (unchanged).

Heavy objects (documents, chunks, embedding model, vector store, BM25, reranker) are built once per
setting and reused, so the second question of a session does not wait for model loading.
"""

import threading
import time
import tomllib
from pathlib import Path

from minirag import basics as step01
from minirag import store as vector_db
from minirag.agents.graph import build_graph
from minirag.chunking import make_chunks
from minirag.common import PROJECT_DIR, RERANKER_MODEL
from minirag.retrieval.keyword import BM25Index, make_tokenizer
from minirag.retrieval.rerank import load_cross_encoder
from minirag.runstore import config_hash

PROFILES_FILE = PROJECT_DIR / "config" / "profiles.toml"

_lock = threading.Lock()                          # guards the two dicts below, held only briefly
_cache: dict[tuple, object] = {}
_building: dict[tuple, threading.Lock] = {}       # one lock per object being built


def load_profiles(path: Path = PROFILES_FILE) -> dict[str, dict]:
    """All profiles with the default values filled in and "env" replaced by the value from .env."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8")).get("profiles", {})
    default = raw.get("default", {})
    out = {}
    for name, values in raw.items():
        merged = {**default, **values}
        out[name] = resolve_env(merged)
    return out


def resolve_env(profile: dict) -> dict:
    p = dict(profile)
    if p.get("embedding") in (None, "env"):
        p["embedding"] = step01.EMBEDDING_MODEL
    if p.get("reranker") in (None, "env"):
        p["reranker"] = RERANKER_MODEL
    if p.get("provider") in (None, "env"):
        p["provider"] = step01.LLM_PROVIDER
    if p.get("model") in (None, "env"):
        p["model"] = step01.OLLAMA_MODEL if p["provider"] == "ollama" else step01.CLAUDE_MODEL
    return p


def get_profile(name: str | None = None, overrides: dict | None = None) -> tuple[str, dict]:
    profiles = load_profiles()
    name = name if name in profiles else "default"
    profile = {**profiles[name], **(overrides or {})}
    return name, profile


def pipeline_settings(profile: dict) -> dict:
    """The part of a profile that decides the pipeline (what the run hash is computed from)."""
    keys = ("embedding", "reranker", "strategy", "size", "overlap", "tokenizer", "candidates", "rrf_k", "k",
            "provider", "model", "grader", "hyde", "step_back", "decompose", "max_retries", "max_queries",
            "threshold", "graph_search")
    return {k: profile.get(k) for k in keys}


def _cached(key: tuple, build):
    """Build each object once. Only the builders of the SAME key wait for each other, so loading the
    reranker for a chat does not block a request that only needs the documents."""
    with _lock:
        if key in _cache:
            return _cache[key]
        key_lock = _building.setdefault(key, threading.Lock())
    with key_lock:
        with _lock:
            if key in _cache:
                return _cache[key]
        value = build()
        with _lock:
            _cache[key] = value
        return value


def documents():
    return _cached(("docs",), step01.load_documents)


def chunks(strategy: str, size: int, overlap: int):
    return _cached(("chunks", strategy, size, overlap),
                   lambda: make_chunks(strategy, documents(), size, overlap, fixed_size=300))


def embeddings(model_name: str):
    return _cached(("embeddings", model_name), lambda: step01.get_embeddings(model_name))


def vector_store(profile: dict):
    key = ("store", profile["embedding"], profile["strategy"], profile["size"], profile["overlap"])
    return _cached(key, lambda: vector_db.get_or_build_store(
        chunks(profile["strategy"], profile["size"], profile["overlap"]),
        embeddings(profile["embedding"]), profile["embedding"], label="api"))


def bm25(profile: dict):
    key = ("bm25", profile["strategy"], profile["size"], profile["overlap"], profile["tokenizer"])
    return _cached(key, lambda: BM25Index(chunks(profile["strategy"], profile["size"], profile["overlap"]),
                                          make_tokenizer(profile["tokenizer"])))


def reranker(model_name: str | None):
    if not model_name or model_name == "none":
        return None
    return _cached(("reranker", model_name), lambda: load_cross_encoder(model_name, max_length=512))


def _graph_stamp() -> tuple:
    """Changes whenever the extraction cache grows, so the graph is built again with the new chunks."""
    from minirag import graphrag

    path = graphrag.EXTRACT_CACHE
    return (path.stat().st_size, path.stat().st_mtime) if path.exists() else (0, 0)


def graph_index(profile: dict):
    """The entity graph of lesson 11 (minirag/graphrag.py) for a profile's chunks, built from the
    extraction cache (no LLM call). Only chunks that were extracted are in the graph."""
    from minirag import graphrag

    key = ("graphindex", profile["embedding"], profile["strategy"], profile["size"], profile["overlap"],
           _graph_stamp())

    def build():
        with _lock:  # drop graphs built from an older cache
            for old in [k for k in _cache if k[0] == "graphindex" and k != key]:
                del _cache[old]
        parts = chunks(profile["strategy"], profile["size"], profile["overlap"])
        graph = graphrag.build_graph(parts)
        return graphrag.GraphIndex(graph, parts, embeddings(profile["embedding"]), profile["embedding"])
    return _cached(key, build)


class LiveGraph:
    """What the agent gets as ctx["graph"]: asks engine.graph_index() at every search, so a question
    asked after an extraction job uses the bigger graph without rebuilding the agent."""

    def __init__(self, profile: dict):
        self.profile = profile

    def search(self, question: str, k: int = 20, hops: int = 1):
        return graph_index(self.profile).search(question, k=k, hops=hops)


def agent_setup(profile: dict) -> dict:
    """The ctx dict build_graph() expects: the same keys eval_cli.run_agentic and page 07 pass."""
    return {"store": vector_store(profile), "index": bm25(profile), "reranker": reranker(profile["reranker"]),
            "candidates": profile["candidates"], "rrf_k": profile["rrf_k"], "k": profile["k"],
            "provider": profile["provider"], "model": profile["model"], "max_retries": profile["max_retries"],
            "max_queries": profile["max_queries"], "threshold": profile["threshold"], "grader": profile["grader"],
            "hyde": profile["hyde"], "step_back": profile["step_back"], "decompose": profile["decompose"],
            "graph": LiveGraph(profile) if profile.get("graph_search") else None}


def agent(profile: dict):
    """(graph, setup) for a profile, built once per pipeline setting."""
    settings = pipeline_settings(profile)
    key = ("graph", config_hash(settings))

    def build():
        setup = agent_setup(profile)
        return build_graph(setup), setup
    return _cached(key, build)


def warm(profile: dict) -> dict:
    """Load everything a profile needs and say how long each part took (for the health page)."""
    timings = {}
    for name, fn in [("documents", documents),
                     ("chunks", lambda: chunks(profile["strategy"], profile["size"], profile["overlap"])),
                     ("embedding", lambda: embeddings(profile["embedding"])),
                     ("vector_store", lambda: vector_store(profile)),
                     ("bm25", lambda: bm25(profile)),
                     ("reranker", lambda: reranker(profile["reranker"])),
                     ("graph", lambda: agent(profile))]:
        start = time.perf_counter()
        fn()
        timings[name] = round(time.perf_counter() - start, 2)
    return timings


# What depends on the files in data/ (the models do not, so they stay loaded).
DATA_KINDS = ("docs", "chunks", "store", "bm25", "graph", "graphindex")


def forget_data() -> None:
    """Drop everything built from data/, after a document was added or removed. The next question
    (or reindex()) loads the documents again and embeds only the new chunks (the embedding cache in
    Qdrant keeps the vectors of the chunks that did not change)."""
    with _lock:
        for key in [k for k in _cache if k[0] in DATA_KINDS]:
            del _cache[key]


def loaded_store(profile: dict):
    """The vector store of a profile if it is already built, else None (never builds it)."""
    key = ("store", profile["embedding"], profile["strategy"], profile["size"], profile["overlap"])
    with _lock:
        return _cache.get(key)


def loaded_sources() -> set[str] | None:
    """The sources of the documents the API has loaded, or None when none are loaded yet."""
    with _lock:
        docs = _cache.get(("docs",))
    return None if docs is None else {d.metadata.get("source", "") for d in docs}


def is_loaded(kind: str) -> bool:
    with _lock:
        return any(key[0] == kind for key in _cache)
