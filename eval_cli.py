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

import rag_lib

step01 = rag_lib.step01
EVAL_DIR = Path(__file__).parent / "eval_runs"
DEFAULT_GOLDEN = Path(__file__).parent / "golden_set_all_vi.json"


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

def make_chunks(strategy: str, docs, size: int, overlap: int):
    if strategy == "A":
        return rag_lib.chunk_fixed(docs, size=300)
    if strategy == "B":
        return rag_lib.chunk_recursive(docs, size=size, overlap=overlap)
    return rag_lib.chunk_markdown_aware(docs, size=size, overlap=overlap)


def build_store(chunks, embeddings, model_name: str, fresh: bool):
    """Vector store for the chunks.

    Default: the Qdrant store the pages use (vector_db.py), so a model's vectors are
    embedded once and then reused. --fresh-embed: embed every chunk again into memory,
    to measure how long embedding takes. Both give the same ranking.
    """
    if not fresh:
        try:
            import vector_db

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
    if args.questions:
        golden = golden[:args.questions]

    docs = step01.load_documents()
    chunks = make_chunks(args.strategy, docs, args.size, args.overlap)
    print(f"Corpus: {len(docs)} documents, {len(chunks)} chunks (strategy {args.strategy}). "
          f"Golden set: {len(golden)} questions from {Path(args.golden).name} (split {args.split}).")
    warnings = check_golden(golden, docs, chunks)

    # Embedding model + vector index
    start = time.perf_counter()
    embeddings = step01.get_embeddings(args.embedding)
    load_embed_s = time.perf_counter() - start
    memory["after_embedding_model_mb"] = rss_mb()
    embed_weights = weights_mb(getattr(embeddings, "_client", None))
    store, index_info = build_store(chunks, embeddings, args.embedding, args.fresh_embed)
    memory["after_index_mb"] = rss_mb()
    bm25 = rag_lib.BM25Index(chunks)
    print(f"Embedding {args.embedding}: model loaded in {load_embed_s:.1f} s, index "
          f"{index_info['status']} in {index_info['seconds']:.1f} s "
          f"({index_info['new_embeddings']} chunks embedded, store: {index_info['where']}).")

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
    hybrid_ms, rerank_ms = [], []
    for item in golden:
        q = item["question"]
        start = time.perf_counter()
        if args.search == "vector":
            fused = store.similarity_search(q, k=args.candidates)
        elif args.search == "bm25":
            fused = bm25.search(q, k=args.candidates)
        else:
            fused = rag_lib.reciprocal_rank_fusion(
                [store.similarity_search(q, k=args.candidates), bm25.search(q, k=args.candidates)],
                k=args.rrf_k)[:args.candidates]
        hybrid_ms.append((time.perf_counter() - start) * 1000)
        if reranker:
            start = time.perf_counter()
            scored = reranker.score(q, fused)
            rerank_ms.append((time.perf_counter() - start) * 1000)
        else:
            scored = [(doc, None) for doc in fused]
        ranked[q] = scored
        pieces = rag_lib.evidence_pieces(item)
        row = {"id": item.get("id", ""), "question": q, "category": item.get("category", ""),
               "tags": item.get("tags", []), "scored": rag_lib.is_scored(item),
               "scores": [s for _, s in scored],
               # positions (1-based) of the ranked chunks that hold an evidence piece
               "evidence_at": [i for i, (doc, _) in enumerate(scored, start=1)
                               if any(p.lower() in doc.page_content.lower() for p in pieces)],
               "top": [f"{doc.metadata.get('source', '')} | {doc.metadata.get('section', '')}"
                       for doc, _ in scored[:3]]}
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
                   "strategy": args.strategy, "size": args.size, "overlap": args.overlap,
                   "embedding": args.embedding, "search": args.search, "reranker": args.reranker,
                   "k": args.k,
                   "candidates": args.candidates, "rrf_k": args.rrf_k,
                   "threshold": args.threshold, "floor": args.floor,
                   "include_test_data": step01.INCLUDE_TEST_DATA},
        "metrics": metrics,
        "refusal": refusal,
        "timing": {"load_embedding_model_s": round(load_embed_s, 2),
                   "index_s": round(index_info["seconds"], 2),
                   "index_status": index_info["status"],
                   "chunks_embedded": index_info["new_embeddings"],
                   "embed_ms_per_chunk": round(index_info["seconds"] * 1000 / index_info["new_embeddings"], 1)
                   if index_info["new_embeddings"] else None,
                   "load_reranker_s": round(load_rerank_s, 2),
                   "hybrid_ms_avg": round(statistics.mean(hybrid_ms), 1) if hybrid_ms else None,
                   "rerank_ms_avg": round(statistics.mean(rerank_ms), 1) if rerank_ms else None},
        "memory": {**{k: round(v, 0) for k, v in memory.items()}},
        "warnings": warnings,
        "rows": per_q,
    }

    if not args.retrieval_only:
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

    This reuses evaluate_question() from app_06_evaluation.py, so the numbers match the page.
    It needs a running LLM (Ollama by default) and takes about two LLM calls per question.
    """
    import app_06_evaluation as page06

    provider = args.provider or step01.LLM_PROVIDER
    model = args.model or (step01.OLLAMA_MODEL if provider == "ollama" else step01.CLAUDE_MODEL)
    setup = {"store": store, "index": bm25, "reranker": reranker.model if reranker else None,
             "candidates": args.candidates, "rrf_k": args.rrf_k, "k": args.k,
             "provider": provider, "model": model, "judge_model": args.judge_model or model,
             "threshold": 0.4, "rerank_threshold": args.threshold if reranker else None,
             "rerank_floor": args.floor}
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


# --- Saving and comparing -------------------------------------------------------------

def save(result: dict) -> Path:
    EVAL_DIR.mkdir(exist_ok=True)
    stem = f"cli_{result['time']}" + (f"_{result['label']}" if result["label"] else "")
    path = EVAL_DIR / f"{stem}.json"
    n = 2
    while path.exists():
        path = EVAL_DIR / f"{stem}_{n}.json"
        n += 1
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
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
    answers = (result.get("answers") or {}).get("totals")
    if answers:
        for key in ("faithfulness", "relevance"):
            lines.append((key, answers.get(key), False))
    return lines


def print_result(result: dict) -> None:
    c, t, mem = result["config"], result["timing"], result["memory"]
    print(f"\n=== {c['embedding']} | {c.get('search', 'hybrid')} | rerank: {c['reranker'] or 'none'} | k={c['k']} | "
          f"threshold={c['threshold']} floor={c['floor']} ===")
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
        print(f"  {side}: {c['embedding']} | {c.get('search', 'hybrid')} | rerank {c['reranker'] or 'none'} | k={c['k']} | "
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
    p.add_argument("--strategy", default="C", choices=["A", "B", "C"])
    p.add_argument("--size", type=int, default=800)
    p.add_argument("--overlap", type=int, default=100)
    p.add_argument("--fresh-embed", action="store_true",
                   help="embed every chunk again in memory (to time embedding); default reuses Qdrant")
    p.add_argument("--label", default="", help="short name added to the saved file name")
    p.add_argument("--compare", default="", help="'latest' or a saved run (JSON) to compare with")
    p.add_argument("--sweep", action="store_true", help="print refusal/threshold tables for tuning")
    p.add_argument("--provider", default="", help="full mode: ollama or anthropic")
    p.add_argument("--model", default="", help="full mode: answer model")
    p.add_argument("--judge-model", default="", help="full mode: judge model")
    args = p.parse_args(argv)

    args.reranker = None if args.reranker.lower() == "none" else args.reranker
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
    try:
        result = run(args)
    finally:
        close_qdrant()
    path = save(result)
    print_result(result)
    if args.sweep:
        sweep(result, args.k)
    print(f"\nSaved: {path.relative_to(Path(__file__).parent)}")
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
