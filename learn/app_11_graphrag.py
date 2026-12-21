"""
Trang 11 · GraphRAG (bonus). Lõi nằm ở minirag/graphrag.py, bản chạy trong terminal là 11_graphrag.py,
còn phần giải thích đầy đủ nằm trong docs/GRAPHRAG_GUIDE_vi.md.

Trang chia bốn phần, đúng thứ tự chạy của GraphRAG:
  1. EXTRACT  LLM đọc từng chunk và ghi ra entity, quan hệ (chậm, chạy một lần, có cache).
  2. BUILD    gộp kết quả của mọi chunk thành một graph networkx.
  3. SEARCH   tìm entity của câu hỏi trong graph, đi sang hàng xóm, rồi đưa danh sách chunk này
              vào pipeline làm danh sách thứ ba cạnh vector và BM25, trước bước rerank.
  4. GLOBAL   chia graph thành cộng đồng (community), LLM tóm tắt từng cộng đồng, rồi trả lời câu hỏi
              tổng quát từ các bản tóm tắt.
"""

import time

import streamlit as st

import rag_lib
from app_02_chunking import ALL, cached_embeddings, cached_store, step01
from app_03_hybrid import cached_bm25, fuse_with_details, short
from app_04_reranking import RERANKERS, cached_reranker, rerank_with_scores
from minirag import graphrag as gr
from pipeline_diagram import show_pipeline
from ui_help import embedding_model_picker

# Graph được trích xuất từ chunk của chiến lược C, 800/100, trên toàn bộ data/. Graph trỏ tới chunk
# bằng mã băm nội dung chunk, nên trang này cố định đúng thiết lập đó.
STRATEGY, SIZE, OVERLAP, FIXED = "C. Theo tiêu đề", 800, 100, 300
CATEGORIES = ("multi_hop", "summary", "reasoning", "fact_single", "exact_term", "not_in_docs")


# --- Các hàm hỗ trợ có cache ---------------------------------------------------------

def cache_stamp() -> tuple:
    """Kích thước và thời điểm sửa của file cache. Khi job trích xuất ghi thêm dòng mới, giá trị này
    đổi, nên graph được build lại ở lần chạy sau của trang."""
    path = gr.EXTRACT_CACHE
    return (path.stat().st_size, path.stat().st_mtime) if path.exists() else (0, 0)


@st.cache_resource(show_spinner=False)
def cached_graph_index(model_name: str, embedding_name: str, stamp: tuple):
    index, _ = cached_bm25(STRATEGY, ALL, SIZE, OVERLAP, FIXED)
    start = time.perf_counter()
    graph = gr.build_graph(index.chunks, model_name)
    build_s = time.perf_counter() - start
    start = time.perf_counter()
    graph_index = gr.GraphIndex(graph, index.chunks, cached_embeddings(embedding_name), embedding_name)
    return graph_index, build_s, time.perf_counter() - start


@st.cache_resource(show_spinner=False)
def cached_zero_index(embedding_name: str, neighbours: int):
    from minirag.graphrag_zero import ZeroGraphIndex

    index, _ = cached_bm25(STRATEGY, ALL, SIZE, OVERLAP, FIXED)
    start = time.perf_counter()
    zero = ZeroGraphIndex(index.chunks, cached_embeddings(embedding_name), embedding_name, m=neighbours)
    return zero, time.perf_counter() - start


@st.cache_data(show_spinner=False)
def cached_communities(model_name: str, embedding_name: str, stamp: tuple, min_size: int):
    graph_index, _, _ = cached_graph_index(model_name, embedding_name, stamp)
    return gr.detect_communities(graph_index.graph, min_size=min_size)


def golden_questions() -> list[dict]:
    items = rag_lib.load_golden_set(rag_lib.GOLDEN_DIR / "golden_set_all_vi.json")
    order = {c: i for i, c in enumerate(CATEGORIES)}
    items = [q for q in items if q.get("category") in order]
    return sorted(items, key=lambda q: order[q["category"]])


def mark(doc, pieces) -> str:
    return "✅" if any(p.lower() in doc.page_content.lower() for p in pieces) else ""


# --- Trang -----------------------------------------------------------------------------

def page_11_graphrag():
    st.title("11 · GraphRAG")
    st.markdown(
        "**Định nghĩa.** Các bài trước tìm chunk có *chữ* giống câu hỏi. GraphRAG dựng thêm một index "
        "thứ hai: một graph gồm các *khái niệm* mà tài liệu nhắc tới (entity, ví dụ \"chuỗi Markov\", "
        "\"PageRank\") và *quan hệ* giữa chúng (\"PageRank tính phân phối dừng của chuỗi Markov\"). "
        "Khi có câu hỏi, mình tìm entity của câu hỏi trong graph rồi đi theo các cạnh. Nhờ vậy mình tới "
        "được chunk không có chữ nào giống câu hỏi, và tìm được chunk nối hai khái niệm mà câu hỏi "
        "multi-hop cần."
    )
    show_pipeline("11")
    st.markdown(
        "**Nội dung demo.** Trang có bốn phần, đúng thứ tự GraphRAG chạy. Phần 1 và 2 chạy lúc index, "
        "phần 3 chạy cho mỗi câu hỏi, phần 4 là bước nâng cao cho câu hỏi tổng quát. Đọc kèm "
        "`docs/GRAPHRAG_GUIDE_vi.md` để hiểu vì sao mỗi bước được làm như vậy.\n\n"
        "Graph search ở đây là **tuỳ chọn**: tắt nó đi thì pipeline giống hệt trang 04."
    )

    with st.sidebar:
        st.subheader("Thiết lập")
        st.caption(f"Chunk: chiến lược C, {SIZE}/{OVERLAP}, toàn bộ data/ (graph được trích xuất từ "
                   "đúng tập chunk này).")
        extract_model = st.text_input("Model đã dùng để trích xuất", gr.EXTRACT_MODEL,
                                      help="Cache lưu kết quả theo tên model. Đổi model thì graph chỉ "
                                           "gồm các chunk đã trích xuất bằng model đó.")
        embedding_name = embedding_model_picker()
        hops = st.radio("Số bước đi trên graph (hops)", [0, 1], index=1, horizontal=True,
                        help="0: chỉ lấy chunk có entity của câu hỏi. 1: đi thêm sang các entity hàng xóm.")
        graph_weight = st.slider("Trọng số của danh sách graph trong RRF", 0.0, 2.0, 1.0, 0.1,
                                 help="1 nghĩa là graph có tiếng nói ngang vector và BM25. 0 là tắt.")
        candidates = st.slider("Số ứng viên đưa vào rerank", 5, 50, 20)
        k = st.slider("Số chunk giữ lại sau rerank (k)", 1, 10, 4)
        rrf_k = st.number_input("Hằng số RRF", 1, 200, 60)
        reranker_name = st.selectbox("Cross-encoder (reranker)", list(RERANKERS))

    stamp = cache_stamp()
    with st.spinner("Đang build graph từ cache trích xuất (lần đầu phải embed tên các entity)..."):
        graph_index, build_s, label_s = cached_graph_index(extract_model, embedding_name, stamp)
    chunks = list(graph_index.by_id.values())

    tab1, tab2, tab3, tab4, tab5 = st.tabs(["1 · EXTRACT", "2 · BUILD", "3 · SEARCH trong pipeline", "4 · GLOBAL",
                                            "5 · Kiểu Zero (không LLM)"])
    with tab1:
        part_extract(chunks, extract_model)
    with tab2:
        part_build(graph_index, build_s, label_s)
    with tab3:
        part_search(graph_index, embedding_name, hops, graph_weight, candidates, k, rrf_k, reranker_name)
        part_answer()
    with tab4:
        part_global(graph_index, extract_model, embedding_name, stamp)
    with tab5:
        part_zero(embedding_name, hops, graph_weight, candidates, k, rrf_k, reranker_name)


# --- Phần 1 ------------------------------------------------------------------------------

def part_extract(chunks, model):
    st.markdown(
        "LLM đọc **từng chunk** và trả về JSON gồm danh sách entity (tên, loại, tên khác, mô tả) và "
        "danh sách quan hệ (nguồn, quan hệ, đích). Đây là bước tốn nhất của GraphRAG: mỗi chunk một lần "
        "gọi LLM. Với gemma4 trên máy 16 GB, mỗi chunk mất khoảng 10–15 giây, nên cả 780 chunk mất khoảng "
        "2–3 giờ. Vì vậy bước này chạy trong terminal và lưu từng kết quả vào "
        "`var/graphrag/extract_cache.jsonl`. Dừng giữa chừng cũng không mất gì."
    )
    st.code(".venv/bin/python learn/11_graphrag.py extract", language="bash")
    cache = gr.load_extract_cache()
    done = [c for c in chunks if gr.cache_key(c, model) in cache]
    st.progress(len(done) / max(len(chunks), 1),
                text=f"Đã trích xuất {len(done)}/{len(chunks)} chunk bằng {model}.")
    by_chapter = {}
    for c in chunks:
        chapter = c.metadata["source"].split("/")[-2] if "/" in c.metadata["source"] else "data/"
        row = by_chapter.setdefault(chapter, {"chương": chapter, "chunk": 0, "đã trích xuất": 0})
        row["chunk"] += 1
        row["đã trích xuất"] += gr.cache_key(c, model) in cache
    st.dataframe(list(by_chapter.values()), hide_index=True)
    times = [r["seconds"] for r in cache.values() if r.get("model") == model and r.get("seconds")]
    if times:
        st.caption(f"Thời gian trung bình mỗi chunk: {sum(times) / len(times):.1f} s "
                   f"(trên {len(times)} chunk đã chạy).")

    st.markdown("#### Xem một chunk và kết quả trích xuất của nó")
    files = sorted({c.metadata["source"] for c in chunks})
    source = st.selectbox("File", files, index=next((i for i, f in enumerate(files) if "bayesian" in f), 0))
    in_file = [c for c in chunks if c.metadata["source"] == source]
    # Chọn sẵn chunk đầu tiên có entity, vì vài chunk đầu file chỉ có tiêu đề.
    first_rich = next((i for i, c in enumerate(in_file)
                       if (cache.get(gr.cache_key(c, model)) or {}).get("entities")), 0)
    pick = st.selectbox("Chunk", range(len(in_file)), index=first_rich,
                        format_func=lambda i: f"{i + 1}. {short(in_file[i])}"
                        + ("  ✓" if gr.cache_key(in_file[i], model) in cache else ""))
    chunk = in_file[pick]
    left, right = st.columns(2)
    with left:
        st.markdown("**Nội dung chunk**")
        st.text(chunk.page_content)
    with right:
        record = cache.get(gr.cache_key(chunk, model))
        st.markdown("**Kết quả trong cache**")
        if record:
            st.caption(f"{record['seconds']} s · mã chunk `{record['chunk_id']}`")
            st.json({"entities": record["entities"], "relations": record["relations"]}, expanded=1)
        else:
            st.info("Chunk này chưa được trích xuất.")
    with st.expander("Xem prompt gửi cho LLM, và thử gọi LLM ngay cho chunk này"):
        st.text(gr.EXTRACT_PROMPT.replace("{chunk}", chunk.page_content))
        st.caption("Nút dưới gọi LLM một lần để bạn xem câu trả lời thô. Kết quả không ghi vào cache. "
                   "Nếu job trích xuất đang chạy thì Ollama phải xếp hàng, nên sẽ chậm hơn.")
        if st.button("Gọi LLM trích xuất chunk này"):
            start = time.perf_counter()
            with st.spinner("Đang gọi LLM..."):
                parsed, raw = gr.extract_chunk(gr.extraction_llm("ollama", model), chunk)
            st.caption(f"{time.perf_counter() - start:.1f} s. Câu trả lời thô của LLM:")
            st.code(raw, language="json")
            st.caption("Sau khi parse_extraction() bỏ các mục hỏng:")
            st.json(parsed, expanded=1)


# --- Phần 2 ------------------------------------------------------------------------------

def part_build(graph_index, build_s, label_s):
    graph = graph_index.graph
    st.markdown(
        "`build_graph()` gộp JSON của mọi chunk thành **một** graph. Hai tên được coi là cùng một entity "
        "khi chúng giống nhau sau khi chuẩn hoá (chữ thường, bỏ dấu câu ở hai đầu), hoặc khi LLM ghi một tên "
        "là alias của tên kia, ví dụ \"phân kỳ KL\" và \"KL divergence\". Việc gộp này gọi là *entity "
        "resolution*. Gộp thiếu thì một khái niệm bị tách thành nhiều node rời nhau, còn gộp ẩu thì hai "
        "khái niệm khác nhau bị dính làm một. Mỗi node và mỗi cạnh đều nhớ nó đến từ chunk nào, nên "
        "từ graph luôn quay lại được văn bản gốc."
    )
    stats = gr.graph_stats(graph)
    cols = st.columns(5)
    cols[0].metric("Entity", stats["nodes"])
    cols[1].metric("Quan hệ", stats["edges"])
    cols[2].metric("Chunk đã đọc", f"{stats['chunks_with_extraction']}/{stats['chunks_total']}")
    cols[3].metric("Node lẻ", stats["isolated_nodes"])
    cols[4].metric("Thành phần", stats["components"])
    st.caption("Node lẻ là entity không có cạnh nào. Thành phần là số mảng graph rời nhau (thành phần liên "
               f"thông): càng ít thì graph càng nối liền. Build graph mất {build_s * 1000:.0f} ms. Embed tên "
               f"entity mất {label_s:.1f} s (lần sau đọc lại từ var/graphrag/labels_*.npz).")
    if not stats["nodes"]:
        st.warning("Graph đang trống. Hãy chạy bước trích xuất ở phần 1 trước.")
        return
    left, right = st.columns(2)
    with left:
        st.markdown("**Entity có nhiều cạnh nhất (hub)**")
        st.dataframe([{"entity": n, "số cạnh": d} for n, d in stats["top_degree"]], hide_index=True)
        st.caption("Hub như \"ma trận\" nối với rất nhiều thứ, nên gần như không giúp phân biệt chunk. "
                   "Graph search chia điểm của mỗi node cho căn bậc hai số chunk của nó, giống cách IDF "
                   "trong BM25 hạ điểm từ phổ biến.")
    with right:
        st.markdown("**Loại entity**")
        st.dataframe([{"loại": t, "số entity": n} for t, n in stats["types"]], hide_index=True)

    st.markdown("#### Xem một entity và hàng xóm của nó")
    names = sorted(graph.nodes, key=lambda n: graph.degree(n), reverse=True)
    node = st.selectbox("Entity", names[:500], format_func=lambda n: f"{graph.nodes[n]['name']} "
                                                                     f"({graph.degree(n)} cạnh)")
    data = graph.nodes[node]
    st.markdown(f"**{data['name']}** · loại `{data['type']}` · xuất hiện trong {len(data['chunks'])} chunk"
                + (f" · tên khác: {', '.join(data['aliases'])}" if data["aliases"] else ""))
    for d in data["descriptions"][:3]:
        st.markdown(f"- {d}")
    st.graphviz_chart(gr.to_dot(graph_index.neighbourhood([node], hops=1, max_nodes=20), highlight=[node]))
    rows = []
    for other, edge in sorted(graph[node].items(), key=lambda kv: kv[1]["weight"], reverse=True)[:20]:
        rows.append({"hàng xóm": graph.nodes[other]["name"], "số lần nêu": edge["weight"],
                     "quan hệ (như LLM ghi)": " | ".join(" ".join(t) for t in edge["triples"][:2]),
                     "chunk nêu quan hệ": len(edge["chunks"])})
    st.dataframe(rows, hide_index=True)


# --- Phần 3 ------------------------------------------------------------------------------

def part_search(graph_index, embedding_name, hops, graph_weight, candidates, k, rrf_k, reranker_name):
    st.markdown(
        "Graph search chạy ở **tầng 1** của pipeline, cạnh vector search và BM25. Ba danh sách được gộp "
        "bằng RRF, rồi cross-encoder chấm lại như trang 04. Đặt ở đây vì hai lý do:\n"
        "- **Hiệu quả:** graph kéo vào chunk mà vector và BM25 bỏ sót. Graph cũng kéo theo nhiễu, nhưng "
        "reranker sẽ loại chunk không trả lời được câu hỏi, giống mọi chunk khác.\n"
        "- **Tiết kiệm:** lúc hỏi không cần gọi LLM. Câu hỏi được so với tên entity bằng chính embedding "
        "model của vector search, rồi việc đi một bước trên graph chỉ mất chưa tới một mili giây. Chi phí "
        "thêm là vài ứng viên mới cho reranker chấm."
    )
    items = golden_questions()
    pick = st.selectbox("Câu hỏi mẫu từ golden set (multi_hop và summary đứng đầu)", range(len(items)),
                        format_func=lambda i: f"[{items[i]['category']}] {items[i]['question']}")
    item = items[pick]
    question = st.text_input("Câu hỏi", item["question"])
    pieces = rag_lib.evidence_pieces(item) if question == item["question"] else []
    if pieces:
        st.caption("Bằng chứng cần tìm (✅ đánh dấu chunk chứa nó): " + " · ".join(f"“{p}”" for p in pieces))
    if not st.button("Tìm", type="primary"):
        return

    # Bước 3a: entity của câu hỏi
    start = time.perf_counter()
    seeds = graph_index.match_entities(question)
    graph_hits, trace = graph_index.search(question, k=candidates, hops=hops, seeds=seeds)
    graph_ms = (time.perf_counter() - start) * 1000
    with st.expander(f"3a · Entity của câu hỏi (seed) và đường nối, {graph_ms:.0f} ms", expanded=True):
        if not seeds:
            st.warning("Không tìm thấy entity nào của câu hỏi trong graph, nên graph search không thêm gì. "
                       "Pipeline khi đó giống hệt trang 04.")
        st.dataframe([{"entity": s["name"], "khớp kiểu": "chữ trùng" if s["how"] == "exact" else "embedding",
                       "điểm": round(s["score"], 3), "khớp với tên": s["label"]} for s in seeds], hide_index=True)
        if trace["paths"]:
            st.markdown("**Đường nối giữa các seed** (đây là phần multi-hop):")
            for p in trace["paths"]:
                st.markdown(f"- {' → '.join(p['path'])}: " + "; ".join(" ".join(t) for t in p["triples"]))
        if seeds:
            sub = graph_index.neighbourhood([s["node"] for s in seeds], hops=1, max_nodes=30)
            st.graphviz_chart(gr.to_dot(sub, highlight=[s["node"] for s in seeds]))

    with st.expander(f"3b · Danh sách của graph search ({len(graph_hits)} chunk)"):
        st.caption("Điểm = tổng các phần: chunk có entity của câu hỏi (1,0 × độ khớp), chunk nêu quan hệ "
                   f"của entity đó ({gr.EDGE_WEIGHT}), chunk của hàng xóm ({gr.NEIGHBOUR_WEIGHT}), và chunk "
                   f"nối hai entity của câu hỏi ({gr.BRIDGE_WEIGHT}). Mỗi phần chia cho căn bậc hai số chunk "
                   "của node hoặc cạnh đó.")
        st.dataframe([{"#": i, "": mark(doc, pieces), "điểm graph": round(score, 3), "chunk": short(doc),
                       "lý do": "; ".join(dict.fromkeys(trace["reasons"][gr.chunk_id(doc)]))[:160]}
                      for i, (doc, score) in enumerate(graph_hits, start=1)], hide_index=True)

    compare_pipelines(question, graph_hits, pieces, embedding_name, graph_weight, candidates, k, rrf_k,
                      reranker_name, title="3c · Hybrid + rerank, không có graph và có graph")


def compare_pipelines(question, graph_hits, pieces, embedding_name, graph_weight, candidates, k, rrf_k,
                      reranker_name, title):
    """Chạy hybrid + rerank hai lần trên cùng câu hỏi: không có và có danh sách graph, rồi đặt cạnh nhau."""
    store, _ = cached_store(STRATEGY, ALL, SIZE, OVERLAP, FIXED, embedding_name)
    bm25, _ = cached_bm25(STRATEGY, ALL, SIZE, OVERLAP, FIXED)
    first_k = candidates
    vector_results = store.similarity_search_with_score(question, k=first_k)
    bm25_results = bm25.search_with_scores(question, k=first_k)
    weighted_graph = graph_hits if graph_weight > 0 else None
    without = fuse_with_details(vector_results, bm25_results, rrf_k)[:candidates]
    with_graph = fuse_with_details(vector_results, bm25_results, rrf_k, weighted_graph)
    if weighted_graph is not None and graph_weight != 1.0:  # RRF có trọng số cho riêng danh sách graph
        for row in with_graph:
            if row.get("graph rank"):
                row["rrf"] += rag_lib.rrf_points(row["graph rank"], rrf_k, graph_weight) - row["graph points"]
        with_graph.sort(key=lambda r: r["rrf"], reverse=True)
    with_graph = with_graph[:candidates]

    model, _ = cached_reranker(reranker_name)
    union = list({row["doc"].page_content: row["doc"] for row in without + with_graph}.values())
    start = time.perf_counter()
    scores = {doc.page_content: s for doc, s in rerank_with_scores(model, question, union)}
    rerank_s = time.perf_counter() - start
    new_docs = {r["doc"].page_content for r in with_graph} - {r["doc"].page_content for r in without}

    def table(rows):
        ranked = sorted(rows, key=lambda r: scores[r["doc"].page_content], reverse=True)
        return [{"#": i, "": mark(r["doc"], pieces),
                 "mới từ graph": "🟣" if r["doc"].page_content in new_docs else "",
                 "chunk": short(r["doc"]), "rerank": round(scores[r["doc"].page_content], 3),
                 "RRF": round(r["rrf"], 4), "hạng vector": r["vector rank"], "hạng BM25": r["bm25 rank"],
                 "hạng graph": r.get("graph rank")} for i, r in enumerate(ranked, start=1)], ranked

    st.markdown(f"#### {title} (rerank {len(union)} chunk: {rerank_s:.1f} s)")
    st.caption(f"Graph đưa thêm {len(new_docs)} ứng viên mà vector và BM25 không có (🟣). Cả hai bảng xếp theo "
               f"điểm rerank, và {k} dòng đầu là top k được gửi cho LLM. Cột hạng để trống nghĩa là danh sách đó "
               "không tìm thấy chunk này.")
    rows_without, ranked_without = table(without)
    rows_with, ranked_with = table(with_graph)
    st.markdown("**Không có graph** (giống trang 04)")
    st.dataframe(rows_without[:max(k, 10)], hide_index=True)
    st.markdown("**Có graph**")
    st.dataframe(rows_with[:max(k, 10)], hide_index=True)
    if pieces:
        def rank_of(ranked):
            return next((i for i, r in enumerate(ranked, start=1) if mark(r["doc"], pieces)), None)
        a, b = rank_of(ranked_without), rank_of(ranked_with)
        st.info(f"Chunk chứa bằng chứng đứng hạng **{a or 'không có'}** khi không có graph, và hạng "
                f"**{b or 'không có'}** khi có graph (sau rerank). Muốn chắc chắn, hãy đo trên cả golden set "
                "bằng `eval_cli.py --retrieval-only --graph --compare latest`.")

    # Nút "Tìm" chỉ đúng trong một lần chạy, nên lưu top k lại để nút trả lời (lần chạy sau) dùng tiếp.
    st.session_state["graph_top"] = [r["doc"] for r in ranked_with[:k]]
    st.session_state["graph_question"] = question


def part_answer():
    """Gọi LLM với top k của pipeline có graph, sau khi đã bấm Tìm."""
    if not st.session_state.get("graph_top"):
        return
    st.divider()
    question = st.session_state["graph_question"]
    if st.button(f"Trả lời bằng LLM với top {len(st.session_state['graph_top'])} chunk của pipeline có graph"):
        answer_with_llm(question, st.session_state["graph_top"])


def answer_with_llm(question, docs):
    context = "\n\n".join(f"[source: {d.metadata['source']}]\n{step01.escape_tags(d.page_content)}" for d in docs)
    with st.spinner("Đang gọi LLM..."):
        start = time.perf_counter()
        response = step01.get_llm().invoke([("system", step01.SYSTEM_PROMPT),
                                            ("human", f"<context>\n{context}\n</context>\n\nQuestion: {question}")])
    st.markdown(response.text)
    st.caption(f"{time.perf_counter() - start:.1f} s")


# --- Phần 4 ------------------------------------------------------------------------------

def part_global(graph_index, model, embedding_name, stamp):
    graph = graph_index.graph
    st.markdown(
        "Câu hỏi kiểu \"tài liệu nói về những chủ đề lớn nào?\" không có một chunk nào trả lời được. "
        "Microsoft GraphRAG xử lý loại này như sau: chia graph thành các **cộng đồng** (nhóm entity nối "
        "với nhau dày đặc), nhờ LLM viết tóm tắt cho từng cộng đồng ngay lúc index, rồi trả lời câu hỏi "
        "tổng quát từ các bản tóm tắt đó (gọi là *global search*). Phần 3 ở trên là *local search*.\n\n"
        "Trang này dùng thuật toán Louvain có sẵn trong networkx. Microsoft dùng Leiden nhiều tầng, "
        "nhưng ý tưởng giống nhau."
    )
    min_size = st.slider("Chỉ giữ cộng đồng có ít nhất bao nhiêu entity", 2, 20, 4)
    communities = cached_communities(model, embedding_name, stamp, min_size)
    summarized = {c["key"]: c for c in gr.summaries_for(communities, model)}
    st.caption(f"{len(communities)} cộng đồng, {len(summarized)} đã có tóm tắt.")
    st.dataframe([{"#": c["id"], "số entity": c["size"], "số chunk": c["chunks"],
                   "tiêu đề (LLM)": summarized.get(c["key"], {}).get("title", ""),
                   "entity chính": ", ".join(graph.nodes[n]["name"] for n in c["nodes"][:8])}
                  for c in communities], hide_index=True)
    count = st.number_input("Tóm tắt thêm bao nhiêu cộng đồng (mỗi cộng đồng một lần gọi LLM)", 1, 200, 5)
    st.caption("Hoặc chạy trong terminal: `.venv/bin/python learn/11_graphrag.py communities --summarize`")
    if st.button("Tóm tắt bằng LLM"):
        bar = st.progress(0.0)
        gr.summarize_communities(graph, communities, gr.extraction_llm("ollama", model), model, limit=count,
                                 on_progress=lambda d, t, c, s: bar.progress(d / t, text=f"Cộng đồng {c['id']}: {s:.1f} s"))
        st.rerun()
    if summarized:
        with st.expander("Xem các bản tóm tắt"):
            for c in communities:
                s = summarized.get(c["key"])
                if s:
                    st.markdown(f"**#{c['id']} {s['title']}**\n\n{s['summary']}")
        st.markdown("#### Global search")
        question = st.text_input("Câu hỏi tổng quát", "Tài liệu nói về những chủ đề lớn nào trong xác suất?")
        top = st.slider("Số cộng đồng đưa vào prompt", 1, 8, 3)
        if st.button("Trả lời từ các bản tóm tắt"):
            picked = gr.global_search(question, list(summarized.values()), cached_embeddings(embedding_name), top=top)
            st.dataframe([{"#": c["id"], "tiêu đề": c["title"], "cosine": round(s, 3)} for c, s in picked],
                         hide_index=True)
            prompt = gr.global_answer_prompt(question, picked)
            with st.expander("Prompt"):
                st.text(prompt)
            with st.spinner("Đang gọi LLM..."):
                st.markdown(step01.get_llm().invoke([("human", prompt)]).text)



# --- Phần 5 ------------------------------------------------------------------------------

def part_zero(embedding_name, hops, graph_weight, candidates, k, rrf_k, reranker_name):
    st.markdown(
        "Tháng 11/2026, Microsoft giới thiệu **GraphRAG Zero**: graph được dựng từ embedding, không gọi LLM "
        "lúc index. Microsoft chưa công bố cách dựng node, cạnh và cụm, cũng chưa mở code (nó chạy trong "
        "Azure AI Search). Vì vậy phần này là **bản mô phỏng của MiniRag**, ghép từ các kỹ thuật đã biết, "
        "để bạn so với graph entity ở phần 1–3:\n"
        "- **Node là chunk**, không phải entity.\n"
        "- **Cạnh:** mỗi chunk nối với m chunk giống nó nhất (cosine của chính các vector dùng cho vector "
        "search). Đây gọi là *kNN graph*.\n"
        "- **Tìm:** lấy 5 chunk đầu của vector search làm seed, rồi lan điểm ra graph bằng *Personalized "
        "PageRank* (cách HippoRAG dùng). Chunk nằm cách seed một hai cạnh sẽ được điểm.\n"
        "- **Cụm:** Louvain trên kNN graph. Mỗi cụm lấy chunk gần tâm cụm nhất làm đại diện, không cần "
        "LLM tóm tắt.\n\n"
        "Dựng graph này chỉ mất vài giây và không tốn lần gọi LLM nào. Đổi lại, graph không biết quan hệ "
        "*là gì*: nó chỉ biết hai chunk \"nghe giống nhau\"."
    )
    neighbours = st.slider("Số cạnh mỗi chunk (m)", 2, 15, 6)
    with st.spinner("Đang embed chunk (lần đầu) và dựng kNN graph..."):
        zero, build_s = cached_zero_index(embedding_name, neighbours)
    cols = st.columns(3)
    cols[0].metric("Chunk (node)", zero.graph.number_of_nodes())
    cols[1].metric("Cạnh kNN", zero.graph.number_of_edges())
    cols[2].metric("Thời gian dựng", f"{build_s:.1f} s")

    with st.expander("Các cụm chủ đề (Louvain trên kNN graph)"):
        clusters = zero.clusters()
        st.dataframe([{"#": c["id"], "số chunk": c["size"], "file": ", ".join(c["files"][:4]),
                       "chunk đại diện": short(zero.by_id[c["representatives"][0]])} for c in clusters],
                     hide_index=True)

    items = golden_questions()
    pick = st.selectbox("Câu hỏi mẫu", range(len(items)), key="zero_pick",
                        format_func=lambda i: f"[{items[i]['category']}] {items[i]['question']}")
    item = items[pick]
    question = st.text_input("Câu hỏi", item["question"], key="zero_question")
    pieces = rag_lib.evidence_pieces(item) if question == item["question"] else []
    if not st.button("Tìm bằng graph kiểu Zero", type="primary"):
        return
    start = time.perf_counter()
    hits, trace = zero.search(question, k=candidates, hops=hops)
    st.caption(f"Graph search mất {(time.perf_counter() - start) * 1000:.0f} ms. Seed là "
               f"{len(trace['seeds'])} chunk đầu của vector search; {len(trace['added'])} chunk còn lại do "
               "PageRank kéo vào.")
    seed_ids = {s["chunk"] for s in trace["seeds"]}
    st.dataframe([{"#": i, "": mark(doc, pieces), "seed": "●" if gr.chunk_id(doc) in seed_ids else "",
                   "điểm PageRank": round(score, 4), "chunk": short(doc)}
                  for i, (doc, score) in enumerate(hits, start=1)], hide_index=True)
    compare_pipelines(question, hits, pieces, embedding_name, graph_weight, candidates, k, rrf_k, reranker_name,
                      title="Hybrid + rerank, không có và có graph kiểu Zero")


if __name__ == "__main__":  # chạy riêng: streamlit run app_11_graphrag.py
    st.set_page_config(page_title="11 · GraphRAG", layout="wide")
    page_11_graphrag()
