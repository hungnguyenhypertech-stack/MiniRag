"""Lesson 11 (minirag/graphrag.py): parsing, merging entities, graph search and the RRF hook.
No LLM and no embedding model: the extraction results are written by hand."""

from langchain_core.documents import Document

from minirag import graphrag as gr
from minirag.retrieval.pipeline import fuse_with_details

MODEL = "test-model"


def make_cache(pairs):
    """pairs: list of (chunk, entities, relations) -> a cache dict like load_extract_cache()."""
    cache = {}
    for chunk, entities, relations in pairs:
        cache[gr.cache_key(chunk, MODEL)] = {
            "key": gr.cache_key(chunk, MODEL), "error": None,
            "entities": [{"name": n, "type": "concept", "aliases": a, "description": f"mô tả {n}"}
                         for n, a in entities],
            "relations": [{"source": s, "relation": r, "target": t, "description": ""} for s, r, t in relations],
        }
    return cache


A = Document(page_content="PageRank tính phân phối dừng của một chuỗi Markov trên đồ thị web.")
B = Document(page_content="Chuỗi Markov (Markov chain) có ma trận chuyển và phân phối dừng.")
C = Document(page_content="PageRank xếp hạng trang web theo liên kết.")
D = Document(page_content="Phân kỳ KL không đối xứng.")
CHUNKS = [A, B, C, D]
CACHE = make_cache([
    (A, [("PageRank", []), ("phân phối dừng", []), ("chuỗi Markov", [])],
     [("PageRank", "tính", "phân phối dừng"), ("phân phối dừng", "thuộc về", "chuỗi Markov"),
      ("PageRank", "dùng", "chuỗi Markov")]),
    (B, [("Chuỗi Markov (Markov chain)", []), ("ma trận chuyển", []), ("phân phối dừng", [])],
     [("Markov chain", "có", "ma trận chuyển")]),
    (C, [("PageRank", ["page rank"])], []),
    (D, [("phân kỳ KL", ["KL divergence"])], []),
])


def test_parse_extraction_keeps_usable_items():
    raw = 'Đây là kết quả:\n```json\n{"entities": [{"name": "MLE", "type": "weird"}, {"name": ""}, 3],' \
          ' "relations": [{"source": "MLE", "target": "mle"}, {"source": "MLE", "target": "MAP"}]}\n```'
    data = gr.parse_extraction(raw)
    assert [e["name"] for e in data["entities"]] == ["MLE"]
    assert data["entities"][0]["type"] == "other"          # unknown type -> other
    assert len(data["relations"]) == 1                       # MLE -> mle is a self-loop and dropped
    assert gr.parse_extraction("không phải JSON") == {"entities": [], "relations": []}


def test_normalize_and_parenthesis():
    assert gr.normalize("  «Phân kỳ  KL». ") == "phân kỳ kl"
    assert gr.split_parenthesis("Chuỗi Markov (Markov chain)") == ("Chuỗi Markov", "Markov chain")
    assert not gr.good_alias("A") and not gr.good_alias("12") and gr.good_alias("KL")


def test_build_graph_merges_names_and_aliases():
    graph = gr.build_graph(CHUNKS, MODEL, CACHE)
    # "chuỗi Markov", "Chuỗi Markov (Markov chain)" and the relation end "Markov chain" are one node
    markov = [n for n, d in graph.nodes(data=True) if d["name"].lower() == "chuỗi markov"]
    assert len(markov) == 1
    data = graph.nodes[markov[0]]
    assert data["chunks"] == {gr.chunk_id(A), gr.chunk_id(B)}
    assert graph.has_edge(markov[0], gr.normalize("ma trận chuyển"))
    assert graph.graph["chunks_with_extraction"] == 4


def test_search_puts_the_bridge_chunk_first():
    graph = gr.build_graph(CHUNKS, MODEL, CACHE)
    index = gr.GraphIndex(graph, CHUNKS)  # no embeddings: exact name matches only
    results, trace = index.search("PageRank liên quan gì đến chuỗi Markov?", k=4)
    assert {s["name"] for s in trace["seeds"]} == {"PageRank", "chuỗi Markov"}
    assert results[0][0] is A                     # the chunk that states the link between both
    assert trace["paths"] and trace["paths"][0]["path"] == ["PageRank", "chuỗi Markov"]
    assert D not in [doc for doc, _ in results]   # unrelated chunk never comes in


def test_alias_in_question_finds_the_node():
    graph = gr.build_graph(CHUNKS, MODEL, CACHE)
    index = gr.GraphIndex(graph, CHUNKS)
    results, trace = index.search("KL divergence có đối xứng không", k=3)
    assert trace["seeds"][0]["name"] == "phân kỳ KL"
    assert results[0][0] is D


def test_longer_exact_match_wins_over_its_part():
    graph = gr.build_graph(CHUNKS, MODEL, CACHE)
    index = gr.GraphIndex(graph, CHUNKS)
    seeds = index.match_entities("phân phối dừng là gì")
    assert [s["name"] for s in seeds] == ["phân phối dừng"]


def test_fuse_with_details_takes_an_optional_graph_list():
    v = [(A, 0.9), (B, 0.8)]
    b = [(B, 5.0)]
    g = [(C, 2.0), (A, 1.0)]
    two = fuse_with_details(v, b, 60)
    three = fuse_with_details(v, b, 60, g)
    assert [r["doc"] for r in two] == [B, A]
    assert C in [r["doc"] for r in three]
    row_a = next(r for r in three if r["doc"] is A)
    assert row_a["graph rank"] == 2 and abs(row_a["rrf"] - (1 / 61 + 1 / 62)) < 1e-12


def test_communities_group_linked_entities():
    graph = gr.build_graph(CHUNKS, MODEL, CACHE)
    communities = gr.detect_communities(graph, min_size=2)
    assert communities and all(c["size"] >= 2 for c in communities)
    assert "phân kỳ kl" not in {n for c in communities for n in c["nodes"]}  # isolated node


class FakeEmbeddings:
    """Vectors by keyword, so the test knows which chunks are close."""
    WORDS = ("pagerank", "markov", "kl", "ma trận")

    def _vec(self, text):
        import numpy as np
        v = np.array([1.0 if w in text.lower() else 0.0 for w in self.WORDS]) + 0.01
        return (v / np.linalg.norm(v)).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_zero_graph_walks_from_vector_seeds(tmp_path, monkeypatch):
    from minirag import graphrag_zero as zero
    monkeypatch.setattr(zero, "GRAPH_DIR", tmp_path)  # keep the vector cache out of var/
    index = zero.ZeroGraphIndex(CHUNKS, FakeEmbeddings(), "fake", m=1)
    assert index.graph.number_of_nodes() == 4 and index.graph.number_of_edges() >= 2
    results, trace = index.search("PageRank", k=4, seeds=1)
    assert trace["seeds"][0]["chunk"] == gr.chunk_id(C) or trace["seeds"][0]["chunk"] == gr.chunk_id(A)
    assert len(results) == 4 and trace["added"]          # the walk reached chunks beyond the seed
    only_seeds, _ = index.search("PageRank", k=4, hops=0, seeds=2)
    assert len(only_seeds) == 2
    assert index.clusters(min_size=1)


def test_extract_all_stops_between_chunks_and_resumes(tmp_path, monkeypatch):
    """The app's Dừng button: should_stop() is asked before every chunk; what is done stays cached."""
    monkeypatch.setattr(gr, "EXTRACT_CACHE", tmp_path / "cache.jsonl")

    class FakeLLM:
        calls = 0

        def invoke(self, messages):
            FakeLLM.calls += 1
            return type("R", (), {"text": '{"entities": [{"name": "PageRank"}], "relations": []}'})()

    asked = []
    stats = gr.extract_all(CHUNKS, FakeLLM(), MODEL, should_stop=lambda: asked.append(1) or len(asked) > 2)
    assert stats == {**stats, "extracted": 2, "todo": 4, "stopped": True}
    assert FakeLLM.calls == 2 and len(gr.missing_chunks(CHUNKS, MODEL)) == 2
    again = gr.extract_all(CHUNKS, FakeLLM(), MODEL)
    assert again["extracted"] == 2 and not again["stopped"] and not gr.missing_chunks(CHUNKS, MODEL)
    status = gr.status_by_source(CHUNKS, MODEL)
    assert status[""] == {"chunks": 4, "extracted": 4, "entities": 4}
