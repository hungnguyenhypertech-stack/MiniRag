"""
Step 11: GraphRAG, built by hand (entities + relations -> networkx graph -> graph search).

Read docs/GRAPHRAG_GUIDE_vi.md first: it explains every step below with the numbers of this corpus.
The code lives in minirag/graphrag.py; the web page "11 GraphRAG" (app_11_graphrag.py) shows the same
steps with tables and a drawing of the graph.

Run from the project folder (the uv .venv has no pip, use .venv/bin/python):

    .venv/bin/python learn/11_graphrag.py extract --limit 5            # part 1 on 5 chunks, prints the JSON
    .venv/bin/python learn/11_graphrag.py extract                      # part 1 on every chunk (gemma4: 2-3 h)
    .venv/bin/python learn/11_graphrag.py extract --chapter probability # only one chapter
    .venv/bin/python learn/11_graphrag.py stats                        # part 2: build the graph, print numbers
    .venv/bin/python learn/11_graphrag.py ask "PageRank liên quan gì đến chuỗi Markov?"   # part 3
    .venv/bin/python learn/11_graphrag.py communities --summarize      # part 4: groups + LLM summaries
    .venv/bin/python learn/11_graphrag.py global "Tài liệu nói về những chủ đề lớn nào?"  # part 4: answer

extract can be stopped (Ctrl+C) at any time: every chunk is saved as soon as it is done, and the next
run only does the chunks that are missing.
"""

import argparse
import json
import sys
import time

import _root  # noqa: F401  (puts the project folder on sys.path, for minirag/)

from minirag import basics as step01
from minirag import graphrag as gr
from minirag import lib as rag_lib
from minirag.retrieval.pipeline import short

# The same chunks as the pages and eval_cli use by default: strategy C (heading-aware), 800/100.
# The graph points to chunks by the hash of their text, so it only fits this chunking.
CHUNK_SIZE, CHUNK_OVERLAP = 800, 100


def load_chunks(chapter: str = ""):
    chunks = rag_lib.chunk_markdown_aware(step01.load_documents(), size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    if chapter:
        chunks = [c for c in chunks if chapter.lower() in c.metadata["source"].lower()]
    return chunks


def cmd_extract(args):
    chunks = load_chunks(args.chapter)
    model = args.model or (gr.EXTRACT_MODEL if args.provider == "ollama" else step01.CLAUDE_MODEL)
    todo = gr.missing_chunks(chunks, model)
    print(f"{len(chunks)} chunks in scope, {len(chunks) - len(todo)} already extracted with {model}, "
          f"{len(todo)} to go" + (f" (this run: {min(args.limit, len(todo))})" if args.limit else "") + ".")
    if not todo:
        return
    llm = gr.extraction_llm(args.provider, model)
    started = time.perf_counter()

    def progress(done, total, chunk, seconds):
        left = (time.perf_counter() - started) / done * (total - done)
        print(f"[{done}/{total}] {seconds:5.1f} s  ~{left / 60:5.1f} min left  {short(chunk)}",
              flush=True)
        if args.show:  # print what the LLM found, to judge the quality yourself
            record = gr.load_extract_cache()[gr.cache_key(chunk, model)]
            print("   entities:", ", ".join(e["name"] for e in record["entities"]))
            for r in record["relations"]:
                print(f"   - {r['source']} --[{r['relation']}]--> {r['target']}")

    stats = gr.extract_all(chunks, llm, model, limit=args.limit, on_progress=progress)
    print(f"Done: {stats['extracted']} chunks in {stats['seconds'] / 60:.1f} min, {stats['errors']} errors.")


def build(args):
    chunks = load_chunks()
    graph = gr.build_graph(chunks, args.model or gr.EXTRACT_MODEL)
    return chunks, graph


def cmd_stats(args):
    _, graph = build(args)
    stats = gr.graph_stats(graph)
    print(json.dumps(stats, ensure_ascii=False, indent=1))
    if args.export:
        print("Exported to", gr.export_graph(graph))


def cmd_ask(args):
    chunks, graph = build(args)
    embeddings = step01.get_embeddings(step01.EMBEDDING_MODEL)
    index = gr.GraphIndex(graph, chunks, embeddings, step01.EMBEDDING_MODEL)
    results, trace = index.search(args.question, k=args.k, hops=args.hops)
    print("Seeds (entities of the question):")
    for s in trace["seeds"]:
        print(f"  {s['name']:<35} {s['how']:<9} {s['score']:.2f}")
    print("Paths between seeds:")
    for p in trace["paths"] or [{"path": ["(none)"], "triples": []}]:
        print("  " + " -> ".join(p["path"]), " | ".join(" ".join(t) for t in p["triples"]))
    print(f"Top {args.k} chunks by graph score:")
    for rank, (chunk, score) in enumerate(results, start=1):
        why = "; ".join(dict.fromkeys(trace["reasons"][gr.chunk_id(chunk)]))[:120]
        print(f"  {rank:>2}. {score:5.2f}  {short(chunk)}\n       {why}")


def cmd_communities(args):
    _, graph = build(args)
    communities = gr.detect_communities(graph, min_size=args.min_size)
    print(f"{len(communities)} communities with at least {args.min_size} entities.")
    if args.summarize:
        model = gr.EXTRACT_MODEL
        llm = gr.extraction_llm("ollama", model)
        gr.summarize_communities(graph, communities, llm, model, limit=args.limit,
                                 on_progress=lambda d, t, c, s: print(f"[{d}/{t}] {s:4.1f} s  community {c['id']}"))
    summaries = {c["key"]: c for c in gr.summaries_for(communities, gr.EXTRACT_MODEL)}
    for c in communities[:args.show]:
        title = summaries.get(c["key"], {}).get("title", "(chưa tóm tắt)")
        names = ", ".join(graph.nodes[n]["name"] for n in c["nodes"][:8])
        print(f"#{c['id']:<3} {c['size']:>3} entities {c['chunks']:>3} chunks  {title}\n     {names}")


def cmd_global(args):
    chunks, graph = build(args)
    communities = gr.detect_communities(graph)
    summarized = gr.summaries_for(communities, gr.EXTRACT_MODEL)
    if not summarized:
        sys.exit("No community summaries yet: run `communities --summarize` first.")
    embeddings = step01.get_embeddings(step01.EMBEDDING_MODEL)
    picked = gr.global_search(args.question, summarized, embeddings, top=args.top)
    for c, sim in picked:
        print(f"  #{c['id']} {sim:.2f} {c['title']}")
    answer = step01.get_llm().invoke([("human", gr.global_answer_prompt(args.question, picked))]).text
    print("\n" + answer)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="", help="extraction model (default: OLLAMA_MODEL, i.e. gemma4)")
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="part 1: LLM reads chunks and writes entities + relations")
    e.add_argument("--chapter", default="", help="only chunks whose file path contains this text")
    e.add_argument("--limit", type=int, default=0, help="stop after N chunks (0 = all)")
    e.add_argument("--provider", default="ollama", choices=["ollama", "anthropic"])
    e.add_argument("--show", action="store_true", help="print the entities and relations of each chunk")
    s = sub.add_parser("stats", help="part 2: build the graph and print numbers")
    s.add_argument("--export", action="store_true", help="also write var/graphrag/graph.json")
    a = sub.add_parser("ask", help="part 3: graph search for one question")
    a.add_argument("question")
    a.add_argument("--k", type=int, default=10)
    a.add_argument("--hops", type=int, default=1, choices=[0, 1])
    c = sub.add_parser("communities", help="part 4: communities (+ LLM summaries with --summarize)")
    c.add_argument("--summarize", action="store_true")
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--min-size", type=int, default=4)
    c.add_argument("--show", type=int, default=15)
    g = sub.add_parser("global", help="part 4: answer from community summaries")
    g.add_argument("question")
    g.add_argument("--top", type=int, default=3)
    args = p.parse_args(argv)
    {"extract": cmd_extract, "stats": cmd_stats, "ask": cmd_ask, "communities": cmd_communities,
     "global": cmd_global}[args.command](args)


if __name__ == "__main__":
    main()
