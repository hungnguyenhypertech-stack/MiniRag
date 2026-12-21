"""
eval_cli.py: run the golden set from the terminal and compare runs.

Retrieval only (no LLM, from a few seconds to a few minutes):

    python eval_cli.py --retrieval-only
    python eval_cli.py --retrieval-only --embedding BAAI/bge-m3 --compare latest
    python eval_cli.py --retrieval-only --reranker BAAI/bge-reranker-v2-m3 --sweep
    python eval_cli.py --retrieval-only --reranker none          # hybrid only

Full mode (adds answers and LLM-as-judge from page 06; slow on a local model):

    python eval_cli.py --questions 6

The pipeline is the one the pages use by default: strategy C (heading-aware chunks,
800/100) -> hybrid search (vector + BM25, fused with RRF, 20 candidates) -> rerank
-> top k. Every score is read from the ranked list, so recall@10 and nDCG@10 look
at 10 chunks even when only k=4 go to the LLM.

Level 4 options (docs/labs/04-chunking.md):

    python eval_cli.py --retrieval-only --strategy F                # parent-child
    python eval_cli.py --retrieval-only --strategy F --no-header    # children without [file | section]
    python eval_cli.py --retrieval-only --mmr 0.7 --neighbours      # MMR, then neighbouring chunks

With --strategy F the children are searched, every child is swapped for its parent and
duplicates are dropped BEFORE the reranker, so every score (and the evidence check) is
read from the parents: the text that would go into the prompt.

Level 5 options (docs/labs/05-hybrid-qdrant.md):

    python eval_cli.py --retrieval-only --hybrid-backend qdrant          # sparse vectors + RRF in Qdrant
    python eval_cli.py --retrieval-only --hybrid-backend qdrant --rrf-weights 0.7,0.3
    python eval_cli.py --retrieval-only --tokenizer pyvi                 # keyword side: word segmentation
    python eval_cli.py --retrieval-only --hybrid-backend qdrant --chapter "chapter 04 - statistics"

--hybrid-backend python (default) runs BM25 in memory (rank_bm25) and fuses in Python, like
page 03. qdrant sends one Query API call: a dense prefetch and a sparse prefetch fused by RRF
inside Qdrant (vector_db.QdrantHybridStore). --rrf-weights is "dense,sparse" for both backends;
--tokenizer applies to both (BM25 in Python, sparse vectors in Qdrant). With strategy F the
children are what gets indexed in Qdrant, exactly as with the Python backend. --chapter only
searches one chapter (Qdrant filter inside the query; qdrant backend only), so questions about
other chapters will miss: use it to check the filter, not to compare scores.

Level 6 options (docs/labs/06-agentic.md): run the LangGraph agent of page 07 per question
and score its answers with the judge of page 06. Slow on a local model (about 6 LLM calls
per question), so use a fixed subset (--ids l6) and run it in the background:

    python eval_cli.py --agentic --ids l6 --grader old --label l6-old
    python eval_cli.py --agentic --ids l6 --grader new --decompose --label l6-new-decompose
    python eval_cli.py --agentic --ids l6 --grader new --resume eval_runs/cli_..._l6-new.json
    python eval_cli.py --report eval_runs/cli_*_l6-*.json      # one table of saved agentic runs

--grader new (default) asks "are the sources enough to answer fully?" and refuses when the
retries run out; old asks "is each source relevant?". --hyde, --stepback and --decompose add
the query-expansion nodes. An agentic run reports coverage (share of retrieval questions
answered), selective accuracy (share judged fully correct among the answered ones; answering
a not_in_docs/injection question counts as wrong), refusal rates, LLM calls and latency,
overall and per category and tag. The file is written after every question, so a stopped
run can go on with --resume.

Lesson 11 options (docs/labs/11-graphrag.md, docs/GRAPHRAG_GUIDE_vi.md): graph search as a third
candidate list, fused with vector and BM25 by RRF before the reranker. Needs the extraction cache
(learn/11_graphrag.py extract) and strategy C 800/100, the chunks the graph was built on:

    python eval_cli.py --retrieval-only --graph --compare latest
    python eval_cli.py --retrieval-only --graph --category multi_hop,summary --label graph-mh
    python eval_cli.py --retrieval-only --graph --graph-weight 0.5 --graph-hops 0
    python eval_cli.py --retrieval-only --graph --graph-kind zero      # no LLM: kNN graph of chunks

Each run is saved as eval_runs/cli_<time>.json. --compare latest prints the new run
next to the previous one, and the script exits with code 1 when recall@5 drops
(or, in full mode, faithfulness drops by more than 0.02).

Golden-set rules (see docs/GOLDEN_SET_GUIDE_vi.md):
  * every evidence snippet must be in the corpus; the script checks this at load
    and stops if a scored question has a snippet that is nowhere in data/;
  * questions in rag_lib.NO_EVIDENCE_CATEGORIES (not_in_docs, injection,
    no_retrieval) are left out of recall/MRR and used for refusal rates instead.
"""

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore

ROOT = Path(__file__).resolve().parent.parent  # the project folder, so `python eval/eval_cli.py` finds minirag/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minirag import basics as step01  # noqa: E402
from minirag import lib as rag_lib  # noqa: E402
from minirag import store as vector_db  # noqa: E402

EVAL_DIR = ROOT / "eval_runs"
DEFAULT_GOLDEN = rag_lib.GOLDEN_DIR / "golden_set_all_vi.json"


# --- Memory ------------------------------------------------------------------------

def rss_mb() -> float:
    """Resident memory of this process right now, in MB (read with `ps`, no extra package)."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip()) / 1024  # ps reports KB
    except (OSError, ValueError, subprocess.CalledProcessError):
        return float("nan")


def peak_rss_mb() -> float:
    """Highest resident memory so far. macOS reports bytes, Linux reports KB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024


def gpu_mb() -> float | None:
    """Memory the Apple GPU (MPS) driver holds for this process. On Apple Silicon this is
    the same RAM as the CPU uses, but `ps` does not count it, so we report it apart."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return torch.mps.driver_allocated_memory() / (1024 * 1024)
    except Exception:
        pass
    return None


def weights_mb(module) -> float | None:
    """Size of a model's weights in memory (parameters x bytes per parameter), in MB."""
    try:
        return sum(p.numel() * p.element_size() for p in module.parameters()) / (1024 * 1024)
    except Exception:
        return None


# --- Building the pipeline -------------------------------------------------------------

def make_chunks(strategy: str, docs, size: int, overlap: int, args=None):
    if strategy == "A":
        return rag_lib.chunk_fixed(docs, size=300)
    if strategy == "B":
        return rag_lib.chunk_recursive(docs, size=size, overlap=overlap)
    if strategy == "F":
        return rag_lib.chunk_parent_child(docs, parent_size=args.parent_size, child_size=args.child_size,
                                          child_overlap=args.child_overlap, header=args.header)
    return rag_lib.chunk_markdown_aware(docs, size=size, overlap=overlap)


def build_store(chunks, embeddings, model_name: str, fresh: bool):
    """Vector store for the chunks.

    Default: the Qdrant store the pages use (vector_db.py), so a model's vectors are
    embedded once and then reused. --fresh-embed: embed every chunk again into memory,
    to measure how long embedding takes. Both give the same ranking.
    """
    if not fresh:
        try:
            # get_or_build_store falls back to Qdrant local mode (qdrant_local/) by itself
            # when the server cannot store a new collection.
            store = vector_db.get_or_build_store(chunks, embeddings, model_name, label="eval_cli")
            info = dict(store.info)
            info["where"] = "local" if info.get("fallback") else vector_db.mode()
            if info.get("fallback"):
                print(f"  ! {info['fallback']}")
            return store, info
        except Exception as error:  # e.g. qdrant_local/ is locked by a running Streamlit app
            print(f"  ! Qdrant is not usable: {str(error).splitlines()[0][:160]}")
        print("  ! Embedding into memory instead.")
    start = time.perf_counter()
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(chunks)
    seconds = time.perf_counter() - start
    return store, {"status": "built", "new_embeddings": len(chunks), "chunks": len(chunks),
                   "seconds": seconds, "where": "memory"}


def check_golden(golden, docs, chunks) -> list[str]:
    """Stop on evidence that is nowhere in the corpus; warn on evidence cut by a chunk boundary."""
    problems = rag_lib.validate_evidence(golden, docs, chunks)
    warnings = []
    fatal = []
    for qid, piece, category in problems["missing"]:
        line = f"{qid} ({category}): evidence not in the corpus: {piece!r}"
        if category in rag_lib.NO_EVIDENCE_CATEGORIES:
            # e.g. the injection lesson in data/_test, loaded only with RAG_INCLUDE_TEST_DATA=1
            warnings.append(line + " [not scored, ignored]")
        else:
            fatal.append(line)
    for qid, piece, category in problems["split"]:
        warnings.append(f"{qid} ({category}): evidence is cut by a chunk boundary: {piece!r}")
    for line in warnings:
        print(f"  ! {line}")
    if fatal:
        print("\nGolden set error: these snippets are in no document under data/.")
        for line in fatal:
            print(f"  x {line}")
        print("Fix golden_set_all_vi.json (copy the snippet verbatim from the lesson) and run again.")
        sys.exit(2)
    return warnings


# --- One run ------------------------------------------------------------------------

def run(args) -> dict:
    t0 = time.perf_counter()
    memory = {"start_mb": rss_mb()}
    golden = rag_lib.load_golden_set(args.golden)
    if args.split != "all":
        golden = [q for q in golden if q.get("split") == args.split]
    if args.category:
        wanted = {c.strip() for c in args.category.split(",")}
        golden = [q for q in golden if q.get("category") in wanted]
    if args.ids:
        wanted = AGENTIC_SUBSETS.get(args.ids) or [i.strip() for i in args.ids.split(",") if i.strip()]
        golden = [q for q in golden if q.get("id") in set(wanted)]
    if args.questions:
        golden = golden[:args.questions]

    docs = step01.load_documents()
    chunks = make_chunks(args.strategy, docs, args.size, args.overlap, args)
    # Units = what the reranker and the prompt see: parents for strategy F, else the chunks.
    order = rag_lib.reading_order(chunks)
    first_k = rag_lib.first_stage_size(chunks, args.candidates)
    print(f"Corpus: {len(docs)} documents, {len(chunks)} chunks (strategy {args.strategy}"
          + (f", {len(order)} parents" if len(order) != len(chunks) else "") + "). "
          f"Golden set: {len(golden)} questions from {Path(args.golden).name} (split {args.split}).")
    warnings = check_golden(golden, docs, order)

    # Embedding model + vector index
    start = time.perf_counter()
    embeddings = step01.get_embeddings(args.embedding)
    load_embed_s = time.perf_counter() - start
    memory["after_embedding_model_mb"] = rss_mb()
    embed_weights = weights_mb(getattr(embeddings, "_client", None))
    store, index_info = build_store(chunks, embeddings, args.embedding, args.fresh_embed)
    memory["after_index_mb"] = rss_mb()
    start = time.perf_counter()
    tokenizer = rag_lib.make_tokenizer(args.tokenizer)
    bm25 = rag_lib.BM25Index(chunks, tokenizer) if args.hybrid_backend == "python" else None
    hybrid_store = None
    if args.hybrid_backend == "qdrant":
        hybrid_store = vector_db.get_or_build_hybrid_store(chunks, embeddings, args.embedding, args.tokenizer,
                                                           args.sparse_values, label="eval_cli")
        if hybrid_store.info.get("fallback"):
            print(f"  ! {hybrid_store.info['fallback']}")
    keyword_index_s = time.perf_counter() - start
    print(f"Embedding {args.embedding}: model loaded in {load_embed_s:.1f} s, index "
          f"{index_info['status']} in {index_info['seconds']:.1f} s "
          f"({index_info['new_embeddings']} chunks embedded, store: {index_info['where']}).")
    if hybrid_store:
        print(f"Qdrant hybrid store {hybrid_store.name}: {hybrid_store.info['status']} in "
              f"{keyword_index_s:.1f} s (tokenizer {args.tokenizer}, sparse values {args.sparse_values}).")
    else:
        print(f"BM25 in memory: built in {keyword_index_s:.1f} s (tokenizer {args.tokenizer}).")

    graph_index, graph_info = None, None
    if args.graph and args.graph_kind == "zero":
        from minirag import graphrag_zero  # lesson 11 part 5: kNN graph of chunks, no LLM
        start = time.perf_counter()
        graph_index = graphrag_zero.ZeroGraphIndex(chunks, embeddings, args.embedding)
        graph_info = {"kind": "zero", "nodes": graph_index.graph.number_of_nodes(),
                      "edges": graph_index.graph.number_of_edges(), "build_s": round(time.perf_counter() - start, 2)}
        print(f"Zero-style graph: {graph_info['nodes']} chunks, {graph_info['edges']} kNN edges, built in "
              f"{graph_info['build_s']} s (hops {args.graph_hops}, RRF weight {args.graph_weight:g}).")
    elif args.graph:
        from minirag import graphrag  # lesson 11: only imported when asked for
        start = time.perf_counter()
        graph = graphrag.build_graph(chunks)
        graph_index = graphrag.GraphIndex(graph, chunks, embeddings, args.embedding)
        graph_info = graphrag.graph_stats(graph)
        graph_info = {k: graph_info[k] for k in ("nodes", "edges", "chunks_with_extraction", "chunks_total")}
        graph_info["kind"] = "entity"
        graph_info["build_s"] = round(time.perf_counter() - start, 2)
        print(f"Graph: {graph_info['nodes']} entities, {graph_info['edges']} relations from "
              f"{graph_info['chunks_with_extraction']}/{graph_info['chunks_total']} extracted chunks, "
              f"built in {graph_info['build_s']} s (hops {args.graph_hops}, RRF weight {args.graph_weight:g}).")
        if graph_info["chunks_with_extraction"] < graph_info["chunks_total"]:
            print("  ! Not every chunk is extracted yet: run learn/11_graphrag.py extract.")
        if graph_info["chunks_with_extraction"] == 0:
            print("  ! The graph is empty for these chunks (graph search needs strategy C 800/100).")

    reranker = None
    load_rerank_s = 0.0
    rerank_weights = None
    if args.reranker:
        start = time.perf_counter()
        reranker = rag_lib.Reranker(args.reranker)
        load_rerank_s = time.perf_counter() - start
        memory["after_reranker_mb"] = rss_mb()
        rerank_weights = weights_mb(reranker.model)
        print(f"Reranker {args.reranker}: loaded in {load_rerank_s:.1f} s.")

    # Retrieve every question once; every metric is read from these ranked lists.
    ranked, per_q = {}, []
    hybrid_ms, rerank_ms, graph_ms = [], [], []
    graph_rows = {}  # question -> what graph search found (seeds, how many candidates were new)
    fusion_where = set()  # qdrant backend: did RRF run inside Qdrant or on the client?
    for item in golden:
        q = item["question"]
        start = time.perf_counter()
        if hybrid_store is not None:  # level 5: everything in Qdrant
            if args.search == "vector":
                hits = hybrid_store.dense_search(q, k=first_k, chapter=args.chapter)
            elif args.search == "bm25":
                hits = hybrid_store.sparse_search(q, k=first_k, chapter=args.chapter)
            else:
                hits = hybrid_store.hybrid_search(q, k=first_k, candidates=first_k, rrf_k=args.rrf_k,
                                                  weights=args.rrf_weights, chapter=args.chapter)
                fusion_where.add(hybrid_store.last_fusion)
            fused = [doc for doc, _ in hits]
        elif args.search == "vector":
            fused = store.similarity_search(q, k=first_k)
        elif args.search == "bm25":
            fused = bm25.search(q, k=first_k)
        else:
            lists = [store.similarity_search(q, k=first_k), bm25.search(q, k=first_k)]
            weights = args.rrf_weights
            if graph_index is not None:  # lesson 11: a third list from graph search
                g_start = time.perf_counter()
                graph_hits, trace = graph_index.search(q, k=first_k, hops=args.graph_hops)
                graph_ms.append((time.perf_counter() - g_start) * 1000)
                graph_docs = [doc for doc, _ in graph_hits]
                seen = {d.page_content for d in lists[0] + lists[1]}
                graph_rows[q] = {"seeds": [s.get("name") or s.get("chunk") for s in trace["seeds"]],
                                 "graph_candidates": len(graph_docs),
                                 "graph_new": sum(1 for d in graph_docs if d.page_content not in seen)}
                lists.append(graph_docs)
                weights = (weights or [1.0, 1.0]) + [args.graph_weight]
            fused = rag_lib.reciprocal_rank_fusion(lists, k=args.rrf_k, weights=weights)
        # Strategy F: child -> parent, duplicates dropped. Other strategies pass through.
        fused = rag_lib.to_parents(fused)[:args.candidates]
        hybrid_ms.append((time.perf_counter() - start) * 1000)
        if reranker:
            start = time.perf_counter()
            scored = reranker.score(q, fused)
            rerank_ms.append((time.perf_counter() - start) * 1000)
        else:
            scored = [(doc, None) for doc in fused]
        if args.mmr is not None or args.neighbours:
            if scored and scored[0][1] is None:  # no reranker: MMR uses the hybrid rank instead
                scored = [(doc, float(len(scored) - i)) for i, (doc, _) in enumerate(scored)]
            scored = rag_lib.finish_ranking(scored, order if args.neighbours else None, args.mmr, args.k)
            if not reranker:
                scored = [(doc, None) for doc, _ in scored]
        ranked[q] = scored
        pieces = rag_lib.evidence_pieces(item)
        row = {"id": item.get("id", ""), "question": q, "category": item.get("category", ""),
               "tags": item.get("tags", []), "scored": rag_lib.is_scored(item),
               "scores": [s for _, s in scored],
               # positions (1-based) of the ranked chunks that hold an evidence piece
               "evidence_at": [i for i, (doc, _) in enumerate(scored, start=1)
                               if any(p.lower() in doc.page_content.lower() for p in pieces)],
               "top": [f"{doc.metadata.get('source', '')} | {doc.metadata.get('section', '')}"
                       for doc, _ in scored[:3]],
               # size of the top k units: what the prompt would hold (before the threshold)
               "context_chars": sum(len(doc.page_content) for doc, _ in scored[:args.k]),
               # share of evidence pieces inside the best units that fit in --budget-chars:
               # compares strategies with small and big units at the same prompt size
               "recall@budget": recall_within_chars([doc for doc, _ in scored], pieces, args.budget_chars),
               "neighbours_added": sum(doc.metadata.get("neighbours", 0) for doc, _ in scored[:args.k])}
        if q in graph_rows:
            row.update(graph_rows[q])
            row["graph_evidence_at"] = [i for i, (doc, _) in enumerate(
                graph_index.search(q, k=first_k, hops=args.graph_hops)[0], start=1)
                if any(p.lower() in doc.page_content.lower() for p in pieces)]
        per_q.append(row)

    def search(query, kk):
        return [doc for doc, _ in ranked[query][:kk]]

    metrics = rag_lib.evaluate_retrieval(search, golden, k=args.k)
    by_id = {r["id"]: r for r in metrics.pop("rows")}
    for row in per_q:
        if row["id"] in by_id:
            m = by_id[row["id"]]
            row.update(rank=m["rank"], **{key: m[key] for key in rag_lib.METRIC_KEYS})

    # Refusal by rerank threshold (no LLM): would the app answer NO_ANSWER for this question?
    refusal = None
    if reranker and args.threshold is not None:
        for row in per_q:
            scored = ranked[row["question"]][:args.k]
            kept, refused = rag_lib.apply_rerank_threshold(scored, args.threshold, args.floor)
            row["refused"] = refused
            row["kept"] = len(kept)
            row["evidence_kept"] = any(p <= len(kept) for p in row["evidence_at"]) if not refused else False
        refusal = refusal_rates(per_q)

    result = {
        "time": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "mode": "retrieval-only" if args.retrieval_only else "full",
        "label": args.label or "",
        "config": {"golden": Path(args.golden).name, "split": args.split, "questions": len(golden),
                   "category": args.category or None,
                   "strategy": args.strategy, "size": args.size, "overlap": args.overlap,
                   "parent_size": args.parent_size if args.strategy == "F" else None,
                   "child_size": args.child_size if args.strategy == "F" else None,
                   "child_overlap": args.child_overlap if args.strategy == "F" else None,
                   "header": args.header if args.strategy == "F" else None,
                   "mmr": args.mmr, "neighbours": args.neighbours,
                   "embedding": args.embedding, "search": args.search, "reranker": args.reranker,
                   "hybrid_backend": args.hybrid_backend, "rrf_weights": args.rrf_weights,
                   "tokenizer": args.tokenizer,
                   "sparse_values": args.sparse_values if args.hybrid_backend == "qdrant" else None,
                   "chapter": args.chapter, "fusion": sorted(fusion_where) or None,
                   "graph": graph_info and {**graph_info, "hops": args.graph_hops, "weight": args.graph_weight},
                   "hybrid_collection": hybrid_store.name if hybrid_store else None,
                   "k": args.k,
                   "candidates": args.candidates, "rrf_k": args.rrf_k,
                   "threshold": args.threshold, "floor": args.floor,
                   "include_test_data": step01.INCLUDE_TEST_DATA},
        "metrics": metrics,
        "refusal": refusal,
        "context": {"avg_chars_top_k": round(statistics.mean(r["context_chars"] for r in per_q if r["scored"]), 0)
                    if any(r["scored"] for r in per_q) else None,
                    "avg_neighbours_top_k": round(statistics.mean(r["neighbours_added"] for r in per_q
                                                                  if r["scored"]), 2)
                    if any(r["scored"] for r in per_q) else None,
                    "chunks": len(chunks), "units": len(order),
                    "budget_chars": args.budget_chars,
                    "recall@budget": round(statistics.mean(r["recall@budget"] for r in per_q if r["scored"]), 4)
                    if any(r["scored"] for r in per_q) else None},
        "timing": {"load_embedding_model_s": round(load_embed_s, 2),
                   "index_s": round(index_info["seconds"], 2),
                   "index_status": index_info["status"],
                   "chunks_embedded": index_info["new_embeddings"],
                   "embed_ms_per_chunk": round(index_info["seconds"] * 1000 / index_info["new_embeddings"], 1)
                   if index_info["new_embeddings"] else None,
                   "keyword_index_s": round(keyword_index_s, 2),
                   "load_reranker_s": round(load_rerank_s, 2),
                   "hybrid_ms_avg": round(statistics.mean(hybrid_ms), 1) if hybrid_ms else None,
                   "rerank_ms_avg": round(statistics.mean(rerank_ms), 1) if rerank_ms else None,
                   "graph_ms_avg": round(statistics.mean(graph_ms), 1) if graph_ms else None},
        "memory": {**{k: round(v, 0) for k, v in memory.items()}},
        "warnings": warnings,
        "rows": per_q,
    }

    if graph_index is not None and not args.retrieval_only:
        print("  ! --graph only changes the retrieval scores; answers and the agent use pages 06/07 code.")
    if args.agentic:
        if hybrid_store is not None:
            print("  ! The agent searches with the Python hybrid (page 05 code).")
            bm25 = rag_lib.BM25Index(chunks, tokenizer)
        result["mode"] = "agentic"
        result["agentic"] = run_agentic(args, golden, store, bm25, reranker, result)
    elif not args.retrieval_only:
        if hybrid_store is not None:
            print("  ! Full mode answers with the Python hybrid (page 06 code); "
                  "--hybrid-backend qdrant only changes the retrieval scores.")
            bm25 = rag_lib.BM25Index(chunks, tokenizer)
        result["answers"] = run_answers(args, golden, store, bm25, reranker)

    memory["end_mb"] = rss_mb()
    result["memory"] = {k: round(v, 0) for k, v in memory.items()}
    result["memory"]["peak_rss_mb"] = round(peak_rss_mb(), 0)
    result["memory"]["embedding_weights_mb"] = round(embed_weights) if embed_weights else None
    result["memory"]["reranker_weights_mb"] = round(rerank_weights) if rerank_weights else None
    gpu = gpu_mb()
    if gpu is not None:
        result["memory"]["mps_driver_mb"] = round(gpu, 0)
    result["timing"]["total_s"] = round(time.perf_counter() - t0, 1)
    return result


def recall_within_chars(docs, pieces: list[str], budget: int) -> float | None:
    """Share of the evidence pieces found in the top units whose total length fits in `budget`
    characters (always at least the first unit). None when the question has no evidence."""
    if not pieces:
        return None
    used, prefix = 0, []
    for doc in docs:
        if prefix and used + len(doc.page_content) > budget:
            break
        prefix.append(doc)
        used += len(doc.page_content)
    return sum(any(p.lower() in d.page_content.lower() for d in prefix) for p in pieces) / len(pieces)


def refusal_rates(rows: list[dict]) -> dict:
    """Share of questions refused by the threshold, per group.
    not_in_docs should be refused (higher is better); answerable should not (lower is better)."""
    groups = {"answerable": [r for r in rows if r["scored"]]}
    for category in rag_lib.NO_EVIDENCE_CATEGORIES:
        groups[category] = [r for r in rows if r["category"] == category]
    out = {}
    for name, items in groups.items():
        if items:
            out[name] = {"n": len(items), "refused": sum(r["refused"] for r in items),
                         "rate": sum(r["refused"] for r in items) / len(items)}
    answerable = groups["answerable"]
    if answerable:
        out["evidence_kept_rate"] = sum(r["evidence_kept"] for r in answerable) / len(answerable)
        out["avg_chunks_kept"] = statistics.mean(r["kept"] for r in answerable)
    return out


def run_answers(args, golden, store, bm25, reranker) -> dict:
    """Full mode: answer each question and grade it with the judge of page 06.

    This reuses evaluate_question() from minirag/evaluation/judge.py (page 06 runs the same code),
    so the numbers match the page.
    It needs a running LLM (Ollama by default) and takes about two LLM calls per question.
    """
    from minirag.evaluation import judge as page06

    provider = args.provider or step01.LLM_PROVIDER
    model = args.model or (step01.OLLAMA_MODEL if provider == "ollama" else step01.CLAUDE_MODEL)
    setup = {"store": store, "index": bm25, "reranker": reranker.model if reranker else None,
             "candidates": args.candidates, "rrf_k": args.rrf_k, "k": args.k,
             "provider": provider, "model": model, "judge_model": args.judge_model or model,
             "threshold": 0.4, "rerank_threshold": args.threshold if reranker else None,
             "rerank_floor": args.floor, "mmr": args.mmr, "neighbours": args.neighbours}
    rows = []
    start = time.perf_counter()
    for n, item in enumerate(golden, start=1):
        print(f"  [{n}/{len(golden)}] {item['question'][:70]}", flush=True)
        # page 06 treats "evidence" as the answerable flag; questions that are not scored
        # (not_in_docs, injection, chit-chat) are passed with no evidence.
        graded = dict(item, evidence=item["evidence"] if rag_lib.is_scored(item) else "")
        rows.append(page06.evaluate_question(graded, setup)["row"])
    totals = page06.summarize(rows, time.perf_counter() - start)
    return {"provider": provider, "model": model, "totals": totals, "rows": rows}


# --- Level 6: the agent of page 07 ------------------------------------------------------

# Fixed stratified subset for level 6 (same for every config): every category, all 6 multi_hop
# questions (the target of decomposition), 4 not_in_docs (3 near_miss, 1 off_domain), 1 injection
# and 1 chit-chat question to check the router.
AGENTIC_SUBSETS = {
    "l6": ["fact-001", "fact-003", "fact-009", "fact-017",
           "sum-001", "sum-003", "rsn-002", "rsn-003", "ext-001", "ext-005",
           "mh-001", "mh-002", "mh-003", "mh-004", "mh-005", "mh-006",
           "nid-001", "nid-002", "nid-005", "nid-007", "inj-001", "chat-001"],
}
GRADER_NAMES = {"new": "sufficiency", "old": "relevance"}


def run_agentic(args, golden, store, bm25, reranker, result: dict) -> dict:
    """Run every question through the page-07 graph and score it with the page-06 judge.

    The result file is rewritten after every question (result["agentic"] is filled as we go),
    so a stopped run can go on with --resume FILE."""
    from minirag.agents import graph as page07
    from minirag.evaluation.agentic import evaluate_agentic

    provider = args.provider or step01.LLM_PROVIDER
    model = args.model or (step01.OLLAMA_MODEL if provider == "ollama" else step01.CLAUDE_MODEL)
    setup = {"store": store, "index": bm25, "reranker": reranker.model if reranker else None,
             "candidates": args.candidates, "rrf_k": args.rrf_k, "k": args.k,
             "provider": provider, "model": model, "max_retries": args.max_retries,
             "max_queries": args.max_queries, "threshold": 0.4, "grader": GRADER_NAMES[args.grader],
             "hyde": args.hyde, "step_back": args.stepback, "decompose": args.decompose}
    graph = page07.build_graph(setup)
    judge_model = args.judge_model or model
    done = {}
    path = Path(args.resume) if args.resume else None
    if path and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        done = {row["id"]: row for row in (old.get("agentic") or {}).get("rows", [])}
        result["time"], result["label"] = old["time"], old.get("label", "")
        print(f"  resume {path.name}: {len(done)} questions already done")
    path = path or unique_path(result)
    agentic = {"provider": provider, "model": model, "judge_model": judge_model,
               "grader": args.grader, "hyde": args.hyde, "stepback": args.stepback,
               "decompose": args.decompose, "max_retries": args.max_retries,
               "max_queries": args.max_queries, "ids": [q.get("id") for q in golden], "rows": []}
    result["agentic"] = agentic
    for n, item in enumerate(golden, start=1):
        if item.get("id") in done:
            agentic["rows"].append(done[item["id"]])
            continue
        print(f"  [{n}/{len(golden)}] {item.get('id')} {item['question'][:60]}", flush=True)
        graded = dict(item, evidence=item["evidence"] if rag_lib.is_scored(item) else "")
        start = time.perf_counter()
        row = None
        for attempt in range(3):  # e.g. Ollama "token repeat limit reached" inside generate or the judge
            try:
                row = evaluate_agentic(graph, graded, setup, judge_model)
                break
            except Exception as error:
                if "repeat limit" not in str(error):
                    raise
                print(f"      ! attempt {attempt + 1}: {str(error)[:120]}", flush=True)
        if row is None:  # left out of every metric, but kept in the file
            agentic["rows"].append({"id": item.get("id", ""), "question": item["question"], "error": "repeat limit"})
            continue
        row.update(id=item.get("id", ""), category=item.get("category", ""), tags=item.get("tags", []),
                   graph_s=row["generate_s"], total_s=round(time.perf_counter() - start, 1))
        print(f"      {row['path']} | calls {row['llm_calls']} | {row['graph_s']} s | "
              f"refused {row['refused']} | relevance {row['relevance']}", flush=True)
        agentic["rows"].append(row)
        agentic["summary"] = agentic_summary(agentic["rows"])
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    agentic["summary"] = agentic_summary(agentic["rows"])
    result["saved_to"] = str(path)
    return agentic


def answered(row: dict) -> bool:
    return not row["refused"]


def is_correct_answer(row: dict) -> bool:
    """Answered and judged fully correct. Answering a question the lessons cannot answer is wrong."""
    return answered(row) and row["answerable"] and row.get("relevance") == 1.0


def group_stats(rows: list[dict]) -> dict:
    """Numbers for one group of rows (all, one category or one tag)."""
    out = {"n": len(rows)}
    if not rows:
        return out
    retrieval = [r for r in rows if r.get("category") != "no_retrieval"]
    answerable = [r for r in retrieval if r["answerable"]]
    unanswerable = [r for r in retrieval if not r["answerable"]]
    given = [r for r in retrieval if answered(r)]
    out["coverage"] = len(given) / len(retrieval) if retrieval else None
    out["selective_accuracy"] = sum(map(is_correct_answer, given)) / len(given) if given else None
    # Lenient version: partial answers count 0.5 (judge relevance), wrong answers to
    # unanswerable questions count 0.
    out["selective_relevance"] = (sum((r.get("relevance") or 0.0) if r["answerable"] else 0.0 for r in given)
                                  / len(given)) if given else None
    if answerable:
        out["answerable_n"] = len(answerable)
        out["answerable_coverage"] = sum(map(answered, answerable)) / len(answerable)
        out["relevance"] = statistics.mean(r.get("relevance") or 0.0 for r in answerable)
        out["correct_rate"] = sum(map(is_correct_answer, answerable)) / len(answerable)
    if unanswerable:
        out["unanswerable_n"] = len(unanswerable)
        out["unanswerable_refused"] = sum(r["refused"] for r in unanswerable) / len(unanswerable)
    if retrieval:
        right = sum(is_correct_answer(r) or (not r["answerable"] and r["refused"]) for r in retrieval)
        out["overall_accuracy"] = right / len(retrieval)
    faith = [r["faithfulness"] for r in given if r.get("faithfulness") is not None]
    out["faithfulness_answered"] = statistics.mean(faith) if faith else None
    out["llm_calls"] = statistics.mean(r["llm_calls"] for r in rows)
    out["graph_s"] = statistics.mean(r["graph_s"] for r in rows)
    out["llm_s"] = statistics.mean(r.get("llm_s", 0.0) for r in rows)
    out["retries"] = statistics.mean(r["retries"] for r in rows)
    return out


def agentic_summary(rows: list[dict]) -> dict:
    rows = [r for r in rows if not r.get("error")]
    summary = {"all": group_stats(rows), "by_category": {}, "by_tag": {}}
    for category in dict.fromkeys(r.get("category", "") for r in rows):
        summary["by_category"][category] = group_stats([r for r in rows if r.get("category") == category])
    for tag in sorted({t for r in rows for t in r.get("tags", [])}):
        summary["by_tag"][tag] = group_stats([r for r in rows if tag in r.get("tags", [])])
    chat = [r for r in rows if r.get("category") == "no_retrieval"]
    if chat:
        summary["all"]["routed_direct"] = sum(r.get("route") == "direct" for r in chat) / len(chat)
    return summary


def agentic_name(a: dict) -> str:
    parts = [f"grader {a['grader']}"] + [name for name in ("hyde", "stepback", "decompose") if a.get(name)]
    return " + ".join(parts)


AGENTIC_COLUMNS = [("coverage", "coverage", True), ("selective_accuracy", "sel. acc", True),
                   ("selective_relevance", "sel. rel", False), ("answerable_coverage", "answered (ans.)", True),
                   ("unanswerable_refused", "refused (unans.)", True), ("relevance", "relevance", False),
                   ("overall_accuracy", "overall acc", True), ("faithfulness_answered", "faith.", False),
                   ("llm_calls", "LLM calls", False), ("graph_s", "s/question", False)]


def print_agentic(result: dict) -> None:
    a = result["agentic"]
    s = a["summary"]
    print(f"\n=== agentic | {agentic_name(a)} | {a['model']} | judge {a['judge_model']} | "
          f"retries {a['max_retries']} | {len(a['rows'])} questions ===")
    for key, name, pct in AGENTIC_COLUMNS:
        print(f"  {name:<22} {fmt(s['all'].get(key), pct)}")
    if "routed_direct" in s["all"]:
        print(f"  {'chit-chat routed direct':<22} {fmt(s['all']['routed_direct'], True)}")
    for group in ("by_category", "by_tag"):
        print(f"\n  {group}:")
        for name, g in s[group].items():
            print(f"    {name:<16} n={g['n']:<3} coverage {fmt(g.get('coverage'), True):>5} "
                  f"sel.acc {fmt(g.get('selective_accuracy'), True):>5} "
                  f"relevance {fmt(g.get('relevance')):>6} calls {g['llm_calls']:.1f} {g['graph_s']:.0f} s")


def report(paths: list[str]) -> int:
    """Markdown tables (overall, then by category) for several saved agentic runs."""
    runs = []
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        if data.get("agentic"):
            data["agentic"]["summary"] = agentic_summary(data["agentic"]["rows"])
            runs.append((Path(p).name, data))
    if not runs:
        print("No agentic runs in these files.")
        return 1
    print("| run | config | n | " + " | ".join(name for _, name, _ in AGENTIC_COLUMNS) + " |")
    print("|---|---|---|" + "---|" * len(AGENTIC_COLUMNS))
    for name, data in runs:
        s = data["agentic"]["summary"]["all"]
        cells = [fmt(s.get(key), pct) if key not in ("llm_calls", "graph_s") else f"{s.get(key):.1f}"
                 for key, _, pct in AGENTIC_COLUMNS]
        print(f"| {data.get('label') or name} | {agentic_name(data['agentic'])} | {s['n']} | " + " | ".join(cells) + " |")
    for group in ("by_category", "by_tag"):
        names = list(dict.fromkeys(g for _, d in runs for g in d["agentic"]["summary"][group]))
        print(f"\n{group}: relevance on answerable questions (refusal = 0) / coverage / LLM calls")
        print("| run | " + " | ".join(names) + " |")
        print("|---|" + "---|" * len(names))
        for name, data in runs:
            cells = []
            for g in names:
                st_ = data["agentic"]["summary"][group].get(g)
                if not st_:
                    cells.append("-")
                    continue
                main = fmt(st_.get("relevance")) if "relevance" in st_ else \
                    (f"refused {fmt(st_.get('unanswerable_refused'), True)}" if "unanswerable_refused" in st_ else "-")
                cells.append(f"{main} / {fmt(st_.get('coverage'), True)} / {st_['llm_calls']:.1f}")
            print(f"| {data.get('label') or name} | " + " | ".join(cells) + " |")
    return 0


# --- Saving and comparing -------------------------------------------------------------

def unique_path(result: dict) -> Path:
    EVAL_DIR.mkdir(exist_ok=True)
    stem = f"cli_{result['time']}" + (f"_{result['label']}" if result["label"] else "")
    path = EVAL_DIR / f"{stem}.json"
    n = 2
    while path.exists():
        path = EVAL_DIR / f"{stem}_{n}.json"
        n += 1
    return path


def save(result: dict) -> Path:
    # Agentic runs already have a file (written after every question): overwrite it.
    path = Path(result.pop("saved_to")) if result.get("saved_to") else unique_path(result)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    # Also keep the run in var/minirag.db, so the Studio dashboard shows it next to the others.
    try:
        from minirag import runstore

        runstore.record_eval_file(path, source="eval_cli")
    except Exception as error:  # the JSON file is the source of truth; the database is a copy
        print(f"  ! could not record the run in SQLite: {error}")
    return path


def previous_run(target: str, exclude: Path | None) -> Path | None:
    if target != "latest":
        return Path(target)
    runs = sorted((p for p in EVAL_DIR.glob("cli_*.json") if p != exclude),
                  key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def fmt(value, pct=False) -> str:
    if value is None:
        return "-"
    if not pct and abs(value) >= 100:  # sizes such as "avg chars in the top k"
        return f"{value:.0f}"
    return f"{value:.0%}" if pct else f"{value:.3f}"


def summary_lines(result: dict) -> list[tuple[str, object, bool]]:
    m, r = result["metrics"], result.get("refusal") or {}
    k = result["config"]["k"]
    lines = [(f"hit@{k}", m["hit_rate"], False), (f"MRR@{k}", m["mrr"], False),
             ("recall@1", m["recall@1"], False), ("recall@5", m["recall@5"], False),
             ("recall@10", m["recall@10"], False), ("nDCG@10", m["ndcg@10"], False)]
    for group in ("not_in_docs", "answerable", "no_retrieval", "injection"):
        if group in r:
            lines.append((f"refused: {group}", r[group]["rate"], True))
    if "evidence_kept_rate" in r:
        lines.append(("evidence kept after threshold", r["evidence_kept_rate"], True))
    context = result.get("context") or {}
    if context.get("recall@budget") is not None:
        lines.append((f"recall within {context['budget_chars']} chars", context["recall@budget"], False))
    if context.get("avg_chars_top_k") is not None:
        lines.append((f"avg chars in top {k}", context["avg_chars_top_k"], False))
    answers = (result.get("answers") or {}).get("totals")
    if answers:
        for key in ("faithfulness", "relevance"):
            lines.append((key, answers.get(key), False))
    return lines


def describe_pipeline(c: dict) -> str:
    """One line naming the chunking and the steps after rerank, e.g. 'F 1536/384 no-header | MMR 0.7'."""
    strategy = c.get("strategy", "C")
    if strategy == "F":
        text = f"F {c.get('parent_size')}/{c.get('child_size')}" + ("" if c.get("header") else " no-header")
    elif strategy == "A":
        text = "A"
    else:
        text = f"{strategy} {c.get('size')}/{c.get('overlap')}"
    if c.get("mmr") is not None:
        text += f" | MMR {c['mmr']}"
    if c.get("neighbours"):
        text += " | neighbours"
    if c.get("hybrid_backend", "python") != "python":
        text += f" | qdrant hybrid ({c.get('sparse_values')})"
    if c.get("rrf_weights"):
        text += " | RRF weights " + "/".join(f"{w:g}" for w in c["rrf_weights"])
    if c.get("tokenizer", "bigram") != "bigram":
        text += f" | tokenizer {c['tokenizer']}"
    if c.get("chapter"):
        text += f" | chapter {c['chapter']}"
    if c.get("graph"):
        text += (f" | graph {c['graph'].get('kind', 'entity')} (hops {c['graph']['hops']}, "
                 f"weight {c['graph']['weight']:g})")
    return text


def print_result(result: dict) -> None:
    c, t, mem = result["config"], result["timing"], result["memory"]
    print(f"\n=== {describe_pipeline(c)} | {c['embedding']} | {c.get('search', 'hybrid')} | "
          f"rerank: {c['reranker'] or 'none'} | k={c['k']} | threshold={c['threshold']} floor={c['floor']} ===")
    for name, value, pct in summary_lines(result):
        print(f"  {name:<32} {fmt(value, pct)}")
    m = result["metrics"]
    print(f"  ({m['questions']} scored questions)")
    print("\n  recall@5 / MRR by tag and category:")
    for group in ("by_category", "by_tag"):
        for name, g in m[group].items():
            print(f"    {name:<20} n={g['n']:<3} recall@5={g['recall@5']:.3f}  MRR@{c['k']}={g['rr@k']:.3f}")
    print(f"\n  time: embedding model {t['load_embedding_model_s']} s, index {t['index_s']} s "
          f"({t['index_status']}, {t['chunks_embedded']} chunks, {t['embed_ms_per_chunk']} ms/chunk), "
          f"hybrid {t['hybrid_ms_avg']} ms/question, rerank {t['rerank_ms_avg']} ms/question, "
          f"total {t['total_s']} s")
    print(f"  memory: weights embedding {mem.get('embedding_weights_mb')} MB + reranker "
          f"{mem.get('reranker_weights_mb')} MB, peak RSS {mem.get('peak_rss_mb')} MB, "
          f"MPS driver {mem.get('mps_driver_mb', '-')} MB")
    if m["misses"]:
        print(f"\n  missed at k={c['k']}: " + " | ".join(q[:50] for q in m["misses"]))


def compare(before: dict, after: dict) -> int:
    """Print the two runs side by side. Returns 1 when recall@5 drops (or faithfulness by > 0.02)."""
    print(f"\n=== Compare: {before['time']} -> {after['time']} ===")
    for side, run_ in (("before", before), ("after", after)):
        c = run_["config"]
        print(f"  {side}: {describe_pipeline(c)} | {c['embedding']} | {c.get('search', 'hybrid')} | "
              f"rerank {c['reranker'] or 'none'} | k={c['k']} | "
              f"threshold {c['threshold']}/{c['floor']} | {c['questions']} questions")
    old = {name: (v, pct) for name, v, pct in summary_lines(before)}
    print(f"  {'metric':<32} {'before':>8} {'after':>8} {'delta':>8}")
    for name, value, pct in summary_lines(after):
        prev = old.get(name, (None, pct))[0]
        delta = "-" if prev is None or value is None else f"{value - prev:+.3f}"
        print(f"  {name:<32} {fmt(prev, pct):>8} {fmt(value, pct):>8} {delta:>8}")
    print("  recall@5 by tag/category:")
    for group in ("by_category", "by_tag"):
        for name, g in after["metrics"][group].items():
            prev = before["metrics"][group].get(name, {}).get("recall@5")
            delta = "-" if prev is None else f"{g['recall@5'] - prev:+.3f}"
            print(f"    {name:<28} {fmt(prev):>8} {fmt(g['recall@5']):>8} {delta:>8}")
    code = 0
    if after["metrics"]["recall@5"] < before["metrics"]["recall@5"]:
        print("  ! recall@5 dropped.")
        code = 1
    fa = ((after.get("answers") or {}).get("totals") or {}).get("faithfulness")
    fb = ((before.get("answers") or {}).get("totals") or {}).get("faithfulness")
    if fa is not None and fb is not None and fa < fb - 0.02:
        print("  ! faithfulness dropped by more than 0.02.")
        code = 1
    return code


def sweep(result: dict, k: int) -> None:
    """Try several floors and thresholds on the saved scores (no new model calls).

    floor decides refusals: a question is refused when its top rerank score is below it.
    threshold decides how many of the top k chunks stay in the prompt.
    """
    rows = [r for r in result["rows"] if r["scores"] and r["scores"][0] is not None]
    answerable = [r for r in rows if r["scored"]]
    nid = [r for r in rows if r["category"] == "not_in_docs"]
    print("\n=== Sweep: floor (refusal) ===")
    print("  top rerank score, not_in_docs: " + ", ".join(f"{r['scores'][0]:.3f}" for r in nid))
    print("  top rerank score, answerable (lowest 10): "
          + ", ".join(f"{s:.3f}" for s in sorted(r["scores"][0] for r in answerable)[:10]))
    # One row per cut-off: a floor just above a not_in_docs score refuses that question
    # and every not_in_docs question scoring lower.
    floors = [min(r["scores"][0] for r in rows)] + sorted(r["scores"][0] + 1e-3 for r in nid)
    print(f"  {'floor':>8} {'refused not_in_docs':>20} {'refused answerable':>20}")
    for floor in floors:
        ok = sum(r["scores"][0] < floor for r in nid)
        bad = sum(r["scores"][0] < floor for r in answerable)
        print(f"  {floor:>8.3f} {ok:>12}/{len(nid):<7} {bad:>12}/{len(answerable):<7}")
    print("\n=== Sweep: threshold (chunks kept in the top k, answerable questions) ===")
    print(f"  {'threshold':>10} {'avg kept':>9} {'evidence kept':>14}")
    all_scores = sorted({s for r in answerable for s in r["scores"][:k]})
    qs = [statistics.quantiles(all_scores, n=10)[i] for i in range(9)] if len(all_scores) > 10 else all_scores
    for threshold in [min(all_scores) - 1] + qs:
        kept_n, ev = [], 0
        for r in answerable:
            kept = [s for s in r["scores"][:k] if s >= threshold] or r["scores"][:1]
            kept_n.append(len(kept))
            ev += any(p <= len(kept) for p in r["evidence_at"])
        print(f"  {threshold:>10.4f} {statistics.mean(kept_n):>9.2f} {ev:>8}/{len(answerable)}")


# --- Command line ---------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate MiniRag on the golden set.")
    p.add_argument("--retrieval-only", action="store_true",
                   help="score retrieval only, no LLM calls (fast)")
    p.add_argument("--golden", default=str(DEFAULT_GOLDEN), help="golden set JSON file")
    p.add_argument("--split", default="all", choices=["all", "dev", "holdout"])
    p.add_argument("--questions", type=int, default=0, help="only the first N questions (0 = all)")
    p.add_argument("--category", default="",
                   help="only these categories, comma-separated (e.g. summary,reasoning,multi_hop)")
    p.add_argument("--embedding", default=step01.EMBEDDING_MODEL, help="embedding model name")
    p.add_argument("--reranker", default=rag_lib.RERANKER_MODEL,
                   help="cross-encoder name, or 'none' for hybrid search only")
    p.add_argument("--threshold", default="auto",
                   help="rerank score threshold: a number, 'auto' (rag_lib.RERANK_THRESHOLDS) or 'none'")
    p.add_argument("--floor", default="auto", help="lower floor that still keeps the top chunk")
    p.add_argument("--search", default="hybrid", choices=["hybrid", "vector", "bm25"],
                   help="first stage: hybrid (default, like the pages), vector only or BM25 only")
    p.add_argument("--k", type=int, default=4, help="chunks sent to the LLM")
    p.add_argument("--candidates", type=int, default=20, help="hybrid candidates passed to the reranker")
    p.add_argument("--rrf-k", type=int, default=60)
    p.add_argument("--hybrid-backend", default="python", choices=["python", "qdrant"],
                   help="python: BM25 in memory + RRF in Python (page 03); "
                        "qdrant: sparse vectors + RRF inside Qdrant (level 5)")
    p.add_argument("--rrf-weights", default="none",
                   help="weighted RRF as 'dense,sparse', e.g. 0.7,0.3 ('none' = plain RRF)")
    p.add_argument("--tokenizer", default=rag_lib.DEFAULT_TOKENIZER, choices=rag_lib.TOKENIZERS,
                   help="keyword tokenizer: bigram (default), syllable, pyvi, underthesea, *-words")
    p.add_argument("--sparse-values", default="bm25", choices=["count", "bm25"],
                   help="qdrant backend: sparse value = BM25 term weight (default) or raw term count")
    p.add_argument("--chapter", default="",
                   help="qdrant backend: search one chapter only, e.g. 'chapter 04 - statistics'")
    p.add_argument("--strategy", default="C", choices=["A", "B", "C", "F"],
                   help="chunking: A fixed, B recursive, C heading-aware (default), F parent-child")
    p.add_argument("--size", type=int, default=800, help="chunk size for B and C (characters)")
    p.add_argument("--overlap", type=int, default=100, help="chunk overlap for B and C")
    p.add_argument("--parent-size", type=int, default=rag_lib.PARENT_SIZE, help="F: parent size (characters)")
    p.add_argument("--child-size", type=int, default=rag_lib.CHILD_SIZE, help="F: child size (characters)")
    p.add_argument("--child-overlap", type=int, default=rag_lib.CHILD_OVERLAP, help="F: child overlap")
    p.add_argument("--header", action=argparse.BooleanOptionalAction, default=rag_lib.PARENT_CHILD_HEADER,
                   help="F: start every child with the [file | section] line (--no-header to drop it)")
    p.add_argument("--mmr", default="none",
                   help=f"MMR lambda after rerank, e.g. {rag_lib.MMR_LAMBDA} ('none' = off, the default)")
    p.add_argument("--budget-chars", type=int, default=5000,
                   help="prompt size (characters) for the 'recall within N chars' metric")
    p.add_argument("--neighbours", action="store_true",
                   help="add the neighbouring chunk to every chunk cut mid-sentence")
    p.add_argument("--graph", action="store_true",
                   help="lesson 11: add graph search as a third RRF list (needs learn/11_graphrag.py extract)")
    p.add_argument("--graph-kind", default="entity", choices=["entity", "zero"],
                   help="entity: LLM-extracted entity graph; zero: kNN graph of chunk embeddings, no LLM")
    p.add_argument("--graph-hops", type=int, default=1, choices=[0, 1],
                   help="graph search: 0 = only the question's entities, 1 = also their neighbours")
    p.add_argument("--graph-weight", type=float, default=1.0, help="RRF weight of the graph list")
    p.add_argument("--fresh-embed", action="store_true",
                   help="embed every chunk again in memory (to time embedding); default reuses Qdrant")
    p.add_argument("--label", default="", help="short name added to the saved file name")
    p.add_argument("--compare", default="", help="'latest' or a saved run (JSON) to compare with")
    p.add_argument("--sweep", action="store_true", help="print refusal/threshold tables for tuning")
    p.add_argument("--provider", default="", help="full mode: ollama or anthropic")
    p.add_argument("--model", default="", help="full mode: answer model")
    p.add_argument("--judge-model", default="", help="full mode: judge model")
    p.add_argument("--ids", default="",
                   help="only these question ids, comma-separated, or a named subset: " + ", ".join(AGENTIC_SUBSETS))
    p.add_argument("--agentic", action="store_true", help="level 6: answer with the page-07 agent and judge it")
    p.add_argument("--grader", default="new", choices=["new", "old"],
                   help="agentic: new = 'enough to answer fully?' (refuses when retries run out), old = 'relevant?'")
    p.add_argument("--hyde", action="store_true", help="agentic: add the HyDE node")
    p.add_argument("--stepback", action="store_true", help="agentic: add the step-back node")
    p.add_argument("--decompose", action="store_true", help="agentic: add the decomposition node")
    p.add_argument("--max-retries", type=int, default=2, help="agentic: retries of the graph (page default 2)")
    p.add_argument("--max-queries", type=int, default=2, help="agentic: queries per rewrite (page default 2)")
    p.add_argument("--resume", default="", help="agentic: go on with a stopped run (its JSON file)")
    p.add_argument("--report", nargs="+", default=None, help="print tables for saved agentic runs and exit")
    args = p.parse_args(argv)

    args.reranker = None if args.reranker.lower() == "none" else args.reranker
    args.mmr = None if str(args.mmr).lower() == "none" else float(args.mmr)
    if str(args.rrf_weights).lower() in ("none", ""):
        args.rrf_weights = None
    else:
        args.rrf_weights = [float(w) for w in args.rrf_weights.split(",")]
        if len(args.rrf_weights) != 2:
            p.error("--rrf-weights needs two numbers: dense,sparse")
    args.chapter = args.chapter or None
    if args.graph and (args.hybrid_backend != "python" or args.search != "hybrid"):
        p.error("--graph works with the Python hybrid (--hybrid-backend python --search hybrid)")
    if args.graph and (args.strategy != "C" or args.size != 800 or args.overlap != 100):
        p.error("--graph needs strategy C 800/100: the graph was extracted from those chunks")
    if args.chapter and args.hybrid_backend != "qdrant":
        p.error("--chapter needs --hybrid-backend qdrant (the filter runs inside the Qdrant query)")
    auto = rag_lib.RERANK_THRESHOLDS.get(args.reranker or "", (None, None))
    if not args.reranker or str(args.threshold).lower() == "none":
        args.threshold, args.floor = None, None
    else:
        args.threshold = auto[0] if args.threshold == "auto" else float(args.threshold)
        args.floor = auto[1] if args.floor == "auto" else float(args.floor)
        if args.threshold is not None and args.floor is None:
            args.floor = args.threshold
    return args


def close_qdrant() -> None:
    """Close the Qdrant client ourselves; otherwise local mode prints an error at exit."""
    vector_db = sys.modules.get("vector_db")
    if vector_db is None:
        return
    for client in (vector_db._client, vector_db._local_client):
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.report:
        return report(args.report)
    try:
        result = run(args)
    finally:
        close_qdrant()
    path = save(result)
    print_result(result)
    if result.get("agentic"):
        print_agentic(result)
    if args.sweep:
        sweep(result, args.k)
    print(f"\nSaved: {path.relative_to(ROOT)}")
    if args.compare:
        before_path = previous_run(args.compare, exclude=path)
        if before_path is None:
            print("Nothing to compare with yet (this is the first saved run).")
            return 0
        before = json.loads(before_path.read_text(encoding="utf-8"))
        return compare(before, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
