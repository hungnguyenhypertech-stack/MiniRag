"""
"Zero-style" graph (lesson 11, part 5): a graph built WITHOUT any LLM call, from embeddings only.

Microsoft announced "GraphRAG Zero" in November 2026: a graph derived from the geometry of text
embeddings, with no LLM call at index time. Microsoft has not published how its nodes, edges and
clusters are built, nor the code (it ships inside Azure AI Search / Foundry IQ). This file is OUR OWN
approximation of the idea, built from well-known parts, so you can compare it with the LLM-built
entity graph of minirag/graphrag.py on the same golden set:

    nodes    = chunks (not entities)
    edges    = each chunk is linked to its m most similar chunks (cosine of the embeddings we already
               compute for vector search), weight = cosine          -> a "kNN graph"
    clusters = Louvain on that graph                                 -> topics, no LLM summary
    search   = take the top chunks of vector search as seeds, then spread their score over the graph
               with Personalized PageRank (as HippoRAG does)        -> chunks one or two links away

Index time: one embedding per chunk (already done for vector search) + a matrix product: seconds.
Question time: one query embedding + PageRank on ~800 nodes: milliseconds. No LLM anywhere.
"""

import re

import networkx as nx
import numpy as np

from minirag.graphrag import GRAPH_DIR, chunk_id

NEIGHBOURS = 6          # m: edges per chunk to its most similar chunks
MIN_SIMILARITY = 0.0    # drop an edge below this cosine (0 = keep the m best whatever they score)
SEEDS = 5               # top vector hits that start the walk
RESTART = 0.5           # PageRank: chance to jump back to a seed at each step (1 - alpha)


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def chunk_vectors(chunks, embeddings, embedding_name: str) -> np.ndarray:
    """One normalized vector per chunk, cached in var/graphrag/chunks_<model>.npz by chunk id.
    (The Qdrant store has the same vectors, but reading them back needs the Qdrant client, which only
    one process may open in local mode; a small file of our own avoids that.)"""
    path = GRAPH_DIR / f"chunks_{_slug(embedding_name)}.npz"
    known = {}
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        known = dict(zip(saved["ids"].tolist(), saved["vectors"]))
    ids = [chunk_id(c) for c in chunks]
    missing = [(cid, c) for cid, c in zip(ids, chunks) if cid not in known]
    if missing:
        vectors = embeddings.embed_documents([c.page_content for _, c in missing])
        for (cid, _), v in zip(missing, vectors):
            known[cid] = np.asarray(v, dtype=np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(known)
        np.savez(path, ids=np.array(keys), vectors=np.stack([known[k] for k in keys]))
    return np.stack([known[cid] for cid in ids])


def build_knn_graph(vectors: np.ndarray, ids: list[str], m: int = NEIGHBOURS,
                    min_similarity: float = MIN_SIMILARITY) -> nx.Graph:
    """Link every chunk to its m most similar chunks. The graph is undirected, so a chunk can end up
    with more than m edges (others chose it too)."""
    sims = vectors @ vectors.T          # cosine of every pair (the vectors are normalized)
    np.fill_diagonal(sims, -1.0)        # a chunk is not its own neighbour
    graph = nx.Graph()
    graph.add_nodes_from(ids)
    for i, cid in enumerate(ids):
        for j in np.argsort(-sims[i])[:m]:
            if sims[i, j] >= min_similarity:
                graph.add_edge(cid, ids[j], weight=float(sims[i, j]))
    return graph


class ZeroGraphIndex:
    """Same .search(question, k, hops) as graphrag.GraphIndex, so the pipeline and eval_cli can use
    either one as the third RRF list."""

    def __init__(self, chunks, embeddings, embedding_name: str, m: int = NEIGHBOURS):
        self.chunks = chunks
        self.ids = [chunk_id(c) for c in chunks]
        self.by_id = dict(zip(self.ids, chunks))
        self.embeddings = embeddings
        self.vectors = chunk_vectors(chunks, embeddings, embedding_name)
        self.graph = build_knn_graph(self.vectors, self.ids, m=m)

    def search(self, question: str, k: int = 20, hops: int = 1, seeds: int = SEEDS):
        """Personalized PageRank from the top vector hits. hops is accepted for the same signature:
        hops=0 returns just the seeds (no walk)."""
        qv = np.asarray(self.embeddings.embed_query(question), dtype=np.float32)
        sims = self.vectors @ qv
        top = np.argsort(-sims)[:seeds]
        seed_ids = [self.ids[i] for i in top]
        if hops < 1:
            ranked = [(self.ids[i], float(sims[i])) for i in top]
        else:
            weights = {self.ids[i]: max(float(sims[i]), 1e-6) for i in top}
            scores = nx.pagerank(self.graph, alpha=1 - RESTART, personalization=weights, weight="weight")
            ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]
        results = [(self.by_id[cid], score) for cid, score in ranked]
        trace = {"seeds": [{"chunk": cid, "similarity": float(sims[self.ids.index(cid)])} for cid in seed_ids],
                 "added": [cid for cid, _ in ranked if cid not in seed_ids]}
        return results, trace

    def clusters(self, min_size: int = 3, seed: int = 42) -> list[dict]:
        """Topics = Louvain groups of the kNN graph. For each, the chunk closest to the group's centre
        stands in for a summary (no LLM)."""
        groups = nx.community.louvain_communities(self.graph, weight="weight", seed=seed)
        index = {cid: i for i, cid in enumerate(self.ids)}
        out = []
        for members in groups:
            if len(members) < min_size:
                continue
            rows = [index[c] for c in members]
            centre = self.vectors[rows].mean(axis=0)
            centre /= np.linalg.norm(centre) or 1.0
            order = sorted(rows, key=lambda r: -float(self.vectors[r] @ centre))
            files = sorted({self.chunks[r].metadata.get("source", "").split("/")[-1] for r in rows})
            out.append({"size": len(members), "centre": centre, "representatives": [self.ids[r] for r in order[:3]],
                        "files": files})
        out.sort(key=lambda c: c["size"], reverse=True)
        for i, c in enumerate(out, start=1):
            c["id"] = i
        return out
