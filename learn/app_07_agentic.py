"""
Trang "07 Agentic RAG" của giao diện web (app.py hiển thị nó trong menu thanh bên).

Từ bước 01 đến 06, pipeline chạy theo một đường thẳng: tìm một lần, rồi trả lời.
Lần tìm đó trượt thì câu trả lời cũng trượt theo. Ở bước 07, LLM tự quyết định từng bước,
và bước nào chưa đạt thì quay lại làm bước đó. Luồng này được viết thành một graph bằng LangGraph:

        START
          |
        route ──(chào hỏi, không cần tìm)──> answer_direct ──> END
          |
      (cần tìm)
          v
       [hyde] → [step_back] → [decompose]   ba node tuỳ chọn (cấp 6.2), mỗi node thêm truy vấn
          v                                 cho lần tìm đầu tiên
   +-> rewrite_query     viết câu hỏi thành 1 đến 3 truy vấn tìm kiếm
   |      v
   |   retrieve          hybrid + rerank của bước 03, 04 cho từng truy vấn
   |      v
   |   grade_documents   LLM chấm từng chunk, rồi xét các chunk đã ĐỦ để trả lời trọn vẹn chưa
   |    /        \\
   | (chưa đủ)    (đủ; hoặc hết lượt thử lại, khi đó từ chối)
   |                    v
   +--+           +-> generate          trả lời kèm trích dẫn [n] của bước 05
                  |      v
                  |   check_grounding   câu trả lời có bám nguồn không
                  |    /        \\
                  +-(chưa bám)   (bám nguồn, hoặc hết lượt) ──> END

Cấp 6 của docs/UPGRADE_PLAN_vi.md (số đo trong docs/labs/06-agentic.md):
  * Grader mặc định hỏi "các nguồn đã đủ để trả lời trọn vẹn chưa?" thay vì "có liên quan không?".
    Grader cũ vẫn chọn được (ctx["grader"] = "relevance").
  * HyDE, step-back và decomposition là ba node bật tắt được, prompt mượn từ Enterprise RAG.

Khác với file terminal 07_agentic_rag.py:
  * File terminal dùng tool calling của Claude. gemma4 trên Ollama gọi tool chưa ổn định,
    nên ở đây mỗi quyết định là một prompt yêu cầu trả về JSON theo mẫu. Code tự đọc JSON đó.
    Đọc không được thì có đường lui (fallback) để graph vẫn chạy tiếp.
  * Mỗi node ghi lại một dòng nhật ký (trace): prompt, output thô, quyết định, lý do, thời gian.
    Trang hiện từng dòng ngay khi node chạy xong (stream).
"""

import time
from datetime import datetime

import streamlit as st

import rag_lib
from minirag import runstore
from pipeline_diagram import show_pipeline  # sơ đồ pipeline ở đầu trang
from ui_help import HELP, embedding_model_picker, golden_warning  # nội dung icon ? cạnh mỗi thiết lập, xem ui_help.py
# Dùng lại các khối xây dựng của trang 02: chọn tài liệu, chia chunk, vector store có cache.
from app_02_chunking import (
    STRATEGIES,
    cached_documents,
    cached_store,
    filter_docs,
    make_chunks,
    page_question_picker,
    scope_options,
    step01,
)
# Dùng lại hybrid search của trang 03 và cross-encoder của trang 04.
from app_03_hybrid import cached_bm25, first_rank, fuse_with_details, fused_units, short
from app_04_reranking import RERANKERS, cached_reranker, rerank_with_scores

# Bộ câu hỏi riêng của trang này (rag_lib.PAGE_QUESTION_SETS["07"]), mỗi câu có "why".
AGENT_SET = "Câu hỏi cho agent (golden_set_agentic_vi.json)"
AGENT_SET_HELP = ("Bộ \"cho agent\" có 4 nhóm, mỗi nhóm làm graph đi một đường khác: không cần tìm, "
    "cần viết lại câu hỏi, câu nhiều phần, và câu không có trong tài liệu.")
# Dùng lại retrieve, prompt có trích dẫn và phần kiểm tra trích dẫn của trang 05.
from app_05_citations import (
    CITATION_PROMPT,
    build_user_message,
    check_sentences,
    find_markers,
    format_sources,
    link_markers,
    numbers_in,
    retrieve,
)
# Dùng lại LLM chế độ JSON, judge, cách tính điểm và cách lưu lần chạy của trang 06.
from app_06_evaluation import (
    EVAL_DIR,
    get_judge_llm,
    is_refusal,
    judge,
    save_run,
    show_totals,
    summarize,
)


# --- Prompt cho từng node ------------------------------------------------------------
# Viết bằng tiếng Anh vì model nhỏ làm theo luật tiếng Anh ổn định hơn (giống bước 05, 06).
# Phần "reason" thì yêu cầu viết bằng tiếng Việt để bạn đọc trace cho dễ.
# Hai dấu {{ }} là để .format() hiểu đó là dấu ngoặc nhọn thật, không phải chỗ điền biến.

# Phần không có giao diện đã chuyển vào package minirag/ (lõi dùng chung với API và eval_cli).
from minirag.agents.graph import (  # noqa: F401  (các trang khác import lại từ file này)
    ROUTE_PROMPT,
    REWRITE_PROMPT,
    REWRITE_FEEDBACK,
    GRADE_PROMPT_RELEVANCE,
    GRADE_PROMPT,
    GRADERS,
    REWRITE_FEEDBACK_MISSING,
    HYDE_PROMPT,
    STEP_BACK_PROMPT,
    DECOMPOSE_PROMPT,
    EXPANSIONS,
    GROUNDING_PROMPT,
    GENERATE_FEEDBACK,
    DIRECT_PROMPT,
    parse_json,
    ask_json,
    ask_text,
    llm_record,
    is_true,
    AgentState,
    step,
    search_one,
    enabled_expansions,
    build_graph,
    recursion_limit,
    NODE_INFO,
    EDGE_LABELS,
)
from minirag.evaluation.agentic import (  # noqa: F401  (các trang khác import lại từ file này)
    evaluate_agentic,
)


# Nhãn trên thanh bên → khoá trong GRADERS.
GRADER_LABELS = {"Đủ để trả lời chưa (cấp 6)": "sufficiency", "Có liên quan không (cũ)": "relevance"}


# --- Ba cách mở rộng truy vấn (cấp 6.2), mượn từ Enterprise RAG (backend/src/adaptive/rewriter.py) ---
# Prompt gốc trả về chữ thường. Ở đây đổi sang JSON (giống mọi node khác của trang) và yêu cầu
# viết bằng tiếng Việt, vì bài học viết bằng tiếng Việt.


# --- Gọi LLM và đọc JSON -----------------------------------------------------------------


# --- State: dữ liệu đi qua các node -------------------------------------------------------
# Mỗi node nhận toàn bộ state và trả về một dict chỉ gồm các khoá nó thay đổi.
# LangGraph ghép dict đó vào state. Riêng "trace" có Annotated[..., operator.add]:
# LangGraph CỘNG danh sách mới vào danh sách cũ thay vì ghi đè, nên trace dài dần qua từng node.


# --- Graph -------------------------------------------------------------------------------


# --- Vẽ graph ------------------------------------------------------------------------


def graph_dot(graph, trace: list | None = None) -> str:
    """Graph dưới dạng DOT (ngôn ngữ của Graphviz) để st.graphviz_chart vẽ.
    Nếu có trace: tô màu các node đã chạy, ghi số lần chạy, và in đậm các cạnh đã đi qua."""
    trace = trace or []
    path = ["__start__"] + [entry["node"] for entry in trace] + (["__end__"] if trace else [])
    visits = {node: path.count(node) for node in set(path)}
    walked = set(zip(path, path[1:]))
    lines = ["digraph G {", "rankdir=TB;", 'node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", '
             'fontname="Helvetica", fontsize=11];', 'edge [fontname="Helvetica", fontsize=9];']
    drawing = graph.get_graph()
    for node_id in drawing.nodes:
        if node_id in ("__start__", "__end__"):
            label = node_id.strip("_").upper()
            shape = 'shape=ellipse, fillcolor="#dddddd"'
        else:
            label = f"{node_id}\\n{NODE_INFO.get(node_id, '')}"
            shape = ""
        if visits.get(node_id) and node_id not in ("__start__", "__end__"):
            label += f"\\n(chạy {visits[node_id]} lần)"
            shape += (", " if shape else "") + 'fillcolor="#c8e6c9", penwidth=2'
        lines.append(f'"{node_id}" [label="{label}"{", " + shape if shape else ""}];')
    for edge in drawing.edges:
        attrs = []
        label = EDGE_LABELS.get((edge.source, edge.target))
        if label:
            attrs.append(f'label="{label}"'.replace("\n", "\\n"))
        if edge.conditional:
            attrs.append("style=dashed")
        if (edge.source, edge.target) in walked:
            attrs.append('color="#2e7d32", penwidth=2.5')
        lines.append(f'"{edge.source}" -> "{edge.target}" [{", ".join(attrs)}];')
    lines.append("}")
    return "\n".join(lines)


# --- Hiện trace -------------------------------------------------------------------------

def state_view(state: dict) -> dict:
    """State rút gọn để hiện trên trang: chunk được đổi thành tên file + mục, câu trả lời cắt ngắn."""
    view = {}
    for key, value in state.items():
        if key == "trace":
            view["trace"] = f"{len(value)} dòng"
        elif key == "documents":
            view[key] = [f"[{n}] {short(doc)}" for n, (doc, score) in enumerate(value, start=1)]
        elif key == "relevant":
            view[key] = [short(doc) for doc in value]
        elif key == "answer":
            view[key] = value if len(value) < 300 else value[:300] + " ..."
        else:
            view[key] = value
    return view


def show_step(n: int, entry: dict, view: dict):
    """Một node trong trace: tóm tắt, quyết định, prompt và output thô, state sau bước này.
    view là state đã rút gọn bằng state_view()."""
    title = f"{n} · {entry['node'].upper()} ({entry['seconds']:.1f} s)"
    with st.expander(title, expanded=entry["node"] in ("grade_documents", "check_grounding")):
        st.caption(NODE_INFO.get(entry["node"], ""))
        st.markdown(entry["summary"])
        if entry["decision"]:
            st.markdown(f"**Quyết định** {entry['decision']}")
        names = ["Kết quả"] + [f"LLM: {call['name']}" for call in entry["llm"]] + ["State sau bước này"]
        tabs = st.tabs(names)
        with tabs[0]:
            if entry["table"]:
                st.dataframe(entry["table"], hide_index=True)
            else:
                st.caption("Bước này không có bảng kết quả.")
        for tab, call in zip(tabs[1:-1], entry["llm"]):
            with tab:
                st.caption(f"{call['seconds']:.1f} s, {call['tokens_in']} token vào, {call['tokens_out']} token ra.")
                st.markdown("**Prompt**")
                with st.container(height=220):
                    st.code(call["prompt"], language=None, wrap_lines=True)
                st.markdown("**Output thô** (đúng nguyên văn model trả về)")
                st.code(call["raw"] or "(rỗng)", language=None, wrap_lines=True)
                if call["parsed"] is None:
                    st.warning("Không đọc được JSON trong output này, node đã dùng fallback.")
                elif call["parsed"] != "-":
                    st.markdown("**JSON đã đọc**")
                    st.json(call["parsed"])
        with tabs[-1]:
            st.json(view, expanded=False)


def run_live(graph, question: str, max_retries: int, trace_box) -> dict:
    """Chạy graph và hiện từng node ngay khi nó chạy xong.
    stream_mode="values" trả về TOÀN BỘ state sau mỗi node, nên mình vừa có dòng trace mới
    vừa có state tại thời điểm đó."""
    snapshots, final = [], None
    status = trace_box.status("Đang chạy graph...", expanded=False)
    with trace_box:
        for state in graph.stream({"question": question, "retries": 0, "trace": []},
                                  config={"recursion_limit": recursion_limit(max_retries)},
                                  stream_mode="values"):
            final = state
            # Lần đầu stream trả về state ban đầu (trace rỗng). Các lần sau, mỗi lần thêm một dòng.
            for n in range(len(snapshots), len(state["trace"])):
                view = state_view(state)
                snapshots.append(view)
                show_step(n + 1, state["trace"][n], view)
                node = state["trace"][n]["node"]
                status.update(label=f"Xong bước {n + 1}: {node}. Đang chạy bước tiếp theo...")
    status.update(label=f"Graph chạy xong sau {len(final['trace'])} bước.", state="complete")
    return {"final": final, "snapshots": snapshots}


def replay(run: dict):
    """Hiện lại trace đã lưu (khi Streamlit chạy lại trang, ví dụ lúc bạn đổi một ô khác)."""
    for n, entry in enumerate(run["final"]["trace"], start=1):
        show_step(n, entry, run["snapshots"][n - 1])


def show_summary(run: dict):
    """Con số tổng, đường đi trong graph, câu trả lời và nguồn."""
    final = run["final"]
    trace = final["trace"]
    calls = [call for entry in trace for call in entry["llm"]]
    path = " → ".join(entry["node"] for entry in trace)
    cols = st.columns(5)
    cols[0].metric("Số bước", len(trace))
    cols[1].metric("Số lần gọi LLM", len(calls))
    cols[2].metric("Lượt thử lại", f"{final.get('retries', 0)}/{run['max_retries']}")
    cols[3].metric("Tổng thời gian", f"{run['seconds']:.1f} s")
    cols[4].metric("Thời gian LLM", f"{sum(c['seconds'] for c in calls):.1f} s")
    st.caption(f"Đường đi: START → {path} → END")
    st.dataframe([{"bước": n, "node": e["node"], "thời gian (s)": round(e["seconds"], 2),
                   "quyết định": e["decision"]} for n, e in enumerate(trace, start=1)], hide_index=True)

    st.subheader("Câu trả lời")
    grounded = final.get("grounded", "?")
    labels = {"yes": "✅ bám nguồn", "partial": "🟡 bám nguồn một phần", "no": "❌ không bám nguồn",
              "refusal": "· từ chối, vì tài liệu không có thông tin", "direct": "· trả lời thẳng, không dùng tài liệu",
              "?": "? không đọc được đánh giá của LLM"}
    st.caption(f"Kiểm tra grounding: {labels.get(grounded, grounded)}")
    sources = final.get("relevant", [])
    answer = final.get("answer", "")
    st.markdown(link_markers(answer, sources) if sources else answer)

    cited = sorted({n for m in find_markers(answer) for n in numbers_in(m)})
    if sources and cited:
        st.subheader("Nguồn được trích dẫn")
    for n in cited:
        if not 1 <= n <= len(sources):
            st.error(f"[{n}] không tồn tại: chỉ có nguồn [1] đến [{len(sources)}].")
            continue
        doc = sources[n - 1]
        st.subheader(f"[{n}] {doc.metadata['source']}", anchor=f"nguon-{n}")
        if doc.metadata.get("section"):
            st.caption(f"Mục: {doc.metadata['section']}")
        with st.container(height=180):
            st.text(doc.page_content)


# --- Trang ------------------------------------------------------------------------------

def page_07_agentic():
    st.title("07 · Agentic RAG")
    # Mở đầu mỗi trang: định nghĩa kỹ thuật trước, rồi tới nội dung demo.
    st.markdown(
        "**Định nghĩa.** Agentic RAG là để LLM tự quyết định từng bước, thay vì chạy pipeline theo "
        "một đường thẳng. LLM chọn có cần tìm không và tìm bằng truy vấn nào. Sau đó nó chấm các "
        "chunk tìm được và check câu trả lời có bám nguồn không. Bước nào chưa đạt thì quay lại làm "
        "bước đó."
    )
    st.markdown(
        "- Từ bước 01 đến 06, pipeline chạy một đường thẳng: tìm một lần rồi trả lời. Lần tìm đó trượt "
        "thì câu trả lời cũng trượt theo.\n"
        "- Luồng này là một **graph** của LangGraph. Mỗi node là một hàm Python: nhận state, trả về phần state "
        "nó thay đổi. Cạnh nét đứt là **conditional edge**: đọc state để chọn node tiếp theo.\n"
        "- gemma4 trên Ollama gọi tool chưa ổn định, nên mỗi quyết định ở đây là một prompt yêu cầu trả về "
        "**JSON** theo mẫu. Code tự đọc JSON đó. Đọc không được thì node dùng **fallback** và graph vẫn chạy tiếp.\n"
        "- Grader không chỉ hỏi chunk có liên quan không, mà hỏi các chunk đã **đủ để trả lời trọn vẹn** chưa. "
        "Chưa đủ thì agent tìm lại, hết lượt thì từ chối. Ở thanh bên, bạn bật thêm được **HyDE**, **step-back** "
        "và **decomposition** để mở rộng truy vấn trước lần tìm đầu tiên."
    )
    show_pipeline("07")  # bước này thêm/sửa gì trên pipeline
    st.markdown(
        "**Nội dung demo.** Một agent viết bằng LangGraph đi qua các node bên dưới. Bước nào chưa đạt "
        "thì agent quay lại, tối đa số lượt bạn đặt ở thanh bên.\n\n1. Chỉnh retrieval, số lượt thử "
        "lại, số truy vấn mỗi lần rewrite và LLM ở thanh bên.\n2. Xem mục GRAPH để nắm các node và "
        "cạnh, rồi chọn câu hỏi trong **Bộ câu hỏi mẫu** và bấm **Hỏi agent**.\n3. Mỗi bước agent đi "
        "qua hiện thành một ô gồm prompt, output thô, JSON đã đọc và quyết định. Cuối trang có nút "
        "chạy golden set để so với bước 05."
    )
    st.caption("route → (hyde, step_back, decompose nếu bật) → rewrite_query → retrieve → grade_documents "
               "→ generate → check_grounding, bước nào chưa đạt thì quay lại")

    all_docs = cached_documents()

    # ---------- Thiết lập ở thanh bên ----------
    with st.sidebar:
        st.subheader("Thiết lập retrieval")
        scope = st.selectbox("Tài liệu", scope_options(all_docs), index=1, help=HELP["scope"])
        strategy = st.selectbox("Chiến lược chunking (từ bước 02)", list(STRATEGIES), index=2,
                                help=HELP["strategy"])
        size = st.number_input("Kích thước chunk (ký tự)", 100, 3000, 800, step=100,
                               help=HELP["chunk_size"])
        overlap = st.number_input("Chunk overlap (số ký tự lặp lại giữa hai chunk liền nhau)",
                                  0, 1000, 100, step=50, help=HELP["overlap"])
        fixed_size = 300
        if strategy.startswith("A"):
            fixed_size = st.number_input("Kích thước chunk cho A (cố định)", 50, 3000, 300, step=50,
                                         help=HELP["fixed_size"])
        k = st.slider("Số chunk tối đa đưa cho LLM (k)", 1, 10, 4,
                      help=HELP["k_07"])
        candidates = st.slider("Số ứng viên đưa vào rerank", 5, 50, 20,
                               help=HELP["candidates_rerank"])
        rrf_k = st.number_input("Hằng số RRF (từ bước 03)", 1, 200, 60, help=HELP["rrf_k"])
        use_rerank = st.checkbox("Rerank bằng cross-encoder (bước 04)", value=True,
                                 help=HELP["use_rerank"])
        reranker_name = st.selectbox("Cross-encoder (reranker)", list(RERANKERS), disabled=not use_rerank,
                                     help=HELP["reranker"])
        model_name = embedding_model_picker()
        if st.button("🔄 Tải lại dữ liệu", help=HELP["reload"]):
            cached_documents.clear()
            cached_store.clear()
            cached_bm25.clear()
            st.success("Đã xoá cache. Lần chạy tiếp theo sẽ nạp lại.")

        st.subheader("Agent")
        max_retries = st.slider("Số lượt thử lại tối đa", 0, 3, 2,
                                help=HELP["max_retries"])
        max_queries = st.slider("Số truy vấn tối đa mỗi lần rewrite", 1, 3, 2,
                                help=HELP["max_queries"])
        threshold = st.slider("Ngưỡng trùng từ cho trích dẫn (từ bước 05)", 0.0, 1.0, 0.4, step=0.05,
                              help=HELP["threshold"])
        grader_label = st.radio("Grader", list(GRADER_LABELS), index=0, help=HELP["grader"])
        st.caption("Mở rộng truy vấn trước khi tìm (mỗi ô bật thêm một node và một lần gọi LLM):")
        use_hyde = st.checkbox("HyDE", value=False, help=HELP["hyde"])
        use_step_back = st.checkbox("Step-back", value=False, help=HELP["step_back"])
        use_decompose = st.checkbox("Decomposition", value=False, help=HELP["decompose"])

        st.subheader("LLM")
        providers = ["ollama", "anthropic"]
        default = providers.index(step01.LLM_PROVIDER) if step01.LLM_PROVIDER in providers else 0
        provider = st.radio("Provider", providers, index=default,
                            help=HELP["provider"])
        default_model = step01.OLLAMA_MODEL if provider == "ollama" else step01.CLAUDE_MODEL
        model = st.text_input("Model cho mọi node", default_model,
                              help=HELP["model_agent"])

    if overlap >= size:
        st.error("Overlap phải nhỏ hơn kích thước chunk.")
        return

    docs = filter_docs(all_docs, scope)
    if not docs:
        st.warning("Không có tài liệu nào trong phạm vi này.")
        return
    chunks = make_chunks(strategy, docs, size, overlap, fixed_size)
    with st.expander(f"1+2 · LOAD và CHUNK: {len(docs)} tài liệu → {len(chunks)} chunk theo {strategy}"):
        st.write(STRATEGIES[strategy])

    # ---------- GRAPH ----------
    # Dựng graph với ctx rỗng chỉ để vẽ. Lúc chạy thật mình dựng lại với ctx đầy đủ.
    toggles = {"grader": GRADER_LABELS[grader_label], "hyde": use_hyde, "step_back": use_step_back,
               "decompose": use_decompose}
    drawing = build_graph(toggles)
    run = st.session_state.get("agentic_run")
    with st.expander("3 · GRAPH: các node và cạnh", expanded=True):
        st.caption("Nét liền = luôn đi tiếp. Nét đứt = conditional edge, node trước quyết định đi đường nào. "
                   "Sau khi chạy, các node và cạnh đã đi qua được tô xanh.")
        st.graphviz_chart(graph_dot(drawing, run["final"]["trace"] if run else None))
        with st.popover("Xem dạng Mermaid"):
            st.caption("LangGraph tự sinh đoạn này bằng graph.get_graph().draw_mermaid(). "
                       "Dán vào https://mermaid.live để xem.")
            st.code(drawing.get_graph().draw_mermaid(), language=None)

    # ---------- Câu hỏi ----------
    st.subheader("Hỏi và xem agent làm từng bước")
    # Thêm câu không có trong bài học, một câu chào hỏi và một câu nhiều phần,
    # để thấy graph đi các đường khác nhau.
    extra = [item for item in rag_lib.load_golden_set() if not item["evidence"]]
    extra += [
        {"question": "Chào bạn, bạn giúp được mình những gì?", "evidence": ""},
        {"question": "MAP khác MLE ở điểm nào, và phân kỳ KL có đối xứng không?", "evidence": ""},
    ]
    question, expected = page_question_picker("07", AGENT_SET, AGENT_SET_HELP, general_extra=extra)

    setup = {"scope": scope, "strategy": strategy, "size": size, "overlap": overlap,
             "fixed_size": fixed_size, "k": k, "candidates": candidates, "rrf_k": rrf_k,
             "rerank": reranker_name if use_rerank else None, "embedding": model_name,
             "provider": provider, "model": model, "max_retries": max_retries,
             "max_queries": max_queries, "threshold": threshold, **toggles}

    if st.button("Hỏi agent", type="primary"):
        ctx = make_context(setup)
        if ctx is None:
            return
        graph = build_graph(ctx)
        trace_box = st.container()
        start = time.perf_counter()
        try:
            result = run_live(graph, question, max_retries, trace_box)
        except Exception as error:  # ví dụ: Ollama chưa chạy, sai tên model, thiếu API key
            show_llm_error(error, provider, model)
            return
        result.update(question=question, expected=expected, max_retries=max_retries,
                      seconds=time.perf_counter() - start)
        # Lưu run vào var/minirag.db để xem lại trên Studio (màn Runs). Lỗi khi ghi log không làm hỏng trang.
        try:
            runstore.record_agent_run(result["final"], source="learn", question=question,
                                      config={k: v for k, v in setup.items() if k != "scope"},
                                      total_ms=result["seconds"] * 1000)
        except Exception as error:
            st.warning(f"Không ghi được run vào SQLite: {error}")
        st.session_state["agentic_run"] = result
        st.rerun()  # chạy lại trang để sơ đồ graph phía trên tô màu đường đi vừa chạy

    if run is None:
        st.info("Bấm **Hỏi agent**. Mỗi node hiện ra ngay khi chạy xong. Với gemma4 trên CPU, một câu hỏi "
                "cần 4 đến 8 lần gọi LLM, khoảng một đến vài phút.")
    else:
        if run["question"] != question:
            st.info("Kết quả bên dưới là của câu hỏi trước. Bấm **Hỏi agent** để chạy với câu hỏi mới.")
        st.markdown(f"**TRACE** của câu: {run['question']}")
        replay(run)
        if run["expected"]:
            docs_found = [doc for doc, score in run["final"].get("documents", [])]
            rank = first_rank(docs_found, run["expected"])
            st.caption(f"Chunk chứa “{run['expected']}”: "
                       + (f"hạng {rank} trong lần retrieve cuối." if rank else "không có trong lần retrieve cuối."))
        show_summary(run)
        st.success("Thử luôn: hỏi câu về giá vé máy bay và xem grader loại hết chunk, rồi graph quay lại "
                   "rewrite_query. Sau đó hỏi câu chào hỏi để thấy router đi thẳng tới answer_direct. "
                   "Cuối cùng đặt số lượt thử lại về 0 và so sánh.")

    show_golden_eval(setup)


def make_context(setup: dict) -> dict | None:
    """Nạp BM25, vector store, cross-encoder (có cache) và gom mọi thứ các node cần vào một dict."""
    s = setup
    index, _ = cached_bm25(s["strategy"], s["scope"], s["size"], s["overlap"], s["fixed_size"])
    with st.spinner("Đang embed các chunk (chỉ chunk chưa có trong vector DB mới phải embed)..."):
        store, _ = cached_store(s["strategy"], s["scope"], s["size"], s["overlap"], s["fixed_size"],
                                s["embedding"])
    reranker = None
    if s["rerank"]:
        with st.spinner(f"Đang tải {s['rerank']} (lần đầu phải download)..."):
            try:
                reranker, _ = cached_reranker(s["rerank"])
            except Exception as error:
                st.error(f"Không tải được cross-encoder '{s['rerank']}': {error}")
                return None
    return {"store": store, "index": index, "reranker": reranker, "k": s["k"],
            "candidates": s["candidates"], "rrf_k": s["rrf_k"], "provider": s["provider"],
            "model": s["model"], "max_retries": s["max_retries"], "max_queries": s["max_queries"],
            "threshold": s["threshold"], "grader": s.get("grader", "sufficiency"),
            "hyde": s.get("hyde", False), "step_back": s.get("step_back", False),
            "decompose": s.get("decompose", False)}


def show_llm_error(error: Exception, provider: str, model: str):
    st.error(f"Graph dừng vì lỗi: {error}")
    if "recursion" in str(error).lower():
        st.info("LangGraph dừng vì graph chạy quá nhiều bước (recursion_limit). "
                "Giảm số lượt thử lại ở thanh bên rồi chạy lại.")
    elif provider == "ollama":
        st.info(f"Check xem app Ollama đã chạy chưa, và tên model '{model}' có đúng với một dòng "
                "trong kết quả `ollama list` không (ví dụ `gemma4`).")


# --- So sánh với bước 05 trên golden set ------------------------------------------------

def show_golden_eval(setup: dict):
    """Chạy golden set qua graph, chấm giống hệt trang 06, rồi lưu vào eval_runs/.
    Nhờ vậy phần "So sánh các lần chạy" của trang 06 so được agentic RAG với pipeline bước 05."""
    st.subheader("So sánh với bước 05 trên golden set")
    golden = rag_lib.load_golden_set()
    golden_warning(rag_lib.GOLDEN_SET_PATH)
    st.caption("Chạy các câu của golden set qua graph này, chấm bằng judge của bước 06, rồi lưu vào "
               "eval_runs/ với tên model là `agentic · <model>`. Sau đó mở trang 06, phần **So sánh các lần "
               "chạy**, rồi chọn một lần chạy của bước 05 có cùng số câu và cùng thiết lập retrieval để so.")
    cols = st.columns(2)
    max_questions = cols[0].slider("Số câu hỏi tối đa", 1, len(golden), min(4, len(golden)),
                                   help="Giống trang 06: luôn có câu không có đáp án. Chọn cùng con số với "
                                        "trang 06 thì bộ câu hỏi sẽ trùng nhau.")
    judge_model = cols[1].text_input("Model chấm điểm (judge)", setup["model"])
    # Chọn câu hỏi giống hệt trang 06 (có bật "Luôn có câu không có đáp án").
    answerable = [item for item in golden if item["evidence"]]
    unanswerable = [item for item in golden if not item["evidence"]]
    picked = answerable[:max(max_questions - len(unanswerable), 1)] + unanswerable
    st.caption(f"{len(picked)} câu. Mỗi câu cần khoảng 5 đến 8 lần gọi LLM (cả judge), "
               "nên với gemma4 trên CPU thì bắt đầu với vài câu thôi.")

    if st.button("Chạy golden set bằng agentic RAG"):
        ctx = make_context(setup)
        if ctx is None:
            return
        graph = build_graph(ctx)
        progress = st.progress(0.0)
        rows, start = [], time.perf_counter()
        for n, item in enumerate(picked, start=1):
            progress.progress((n - 1) / len(picked), text=f"Câu {n}/{len(picked)}: {item['question']}")
            try:
                rows.append(evaluate_agentic(graph, item, setup, judge_model))
            except Exception as error:
                progress.empty()
                show_llm_error(error, setup["provider"], setup["model"])
                return
        progress.empty()
        config = {key: setup[key] for key in ("scope", "strategy", "size", "overlap", "fixed_size", "k",
                                              "candidates", "rrf_k", "rerank", "embedding", "provider",
                                              "threshold", "max_retries", "max_queries",
                                              "grader", "hyde", "step_back", "decompose")}
        config.update(model=f"agentic · {setup['model']}", judge_model=judge_model,
                      questions=len(picked), pipeline="agentic")
        run = {"time": datetime.now().strftime("%Y%m%d-%H%M%S"), "config": config, "rows": rows,
               "totals": summarize(rows, time.perf_counter() - start)}
        try:
            json_path, _ = save_run(run)
            run["saved"] = json_path.name
        except OSError as error:
            st.warning(f"Không lưu được kết quả vào {EVAL_DIR}: {error}")
        st.session_state["agentic_eval"] = run

    run = st.session_state.get("agentic_eval")
    if run is None:
        return
    st.markdown(f"**Lần chạy {run['time']}** · {run['config']['model']}"
                + (f" · đã lưu eval_runs/{run['saved']}" if run.get("saved") else ""))
    show_totals(run["totals"], run["config"]["k"])
    st.caption("“generate TB” ở đây là thời gian của cả graph cho một câu (mọi node), "
               "không chỉ riêng bước generate.")
    st.dataframe([{"câu hỏi": r["question"], "đường đi": r["path"], "lượt thử lại": r["retries"],
                   "số lần gọi LLM": r["llm_calls"], "hạng chunk đúng": str(r["rank"] or "-"),
                   "faithfulness": r["faithfulness"], "relevance": r["relevance"],
                   "từ chối": "có" if r["refused"] else "", "thời gian (s)": r["generate_s"]}
                  for r in run["rows"]], hide_index=True)


