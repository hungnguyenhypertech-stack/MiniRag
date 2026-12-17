"""
Trang bonus "08 Logging và trace" của giao diện web.

Câu hỏi của trang: khi RAG trả lời sai, lỗi nằm ở tầng nào?
  * Mỗi câu hỏi được ghi thành một trace (rag_trace.py), mỗi tầng là một span.
  * Từ trace, hàm diagnose() đi lần lượt qua các tầng và tìm tầng ĐẦU TIÊN làm rơi mất
    bằng chứng. Các tầng được đặt tên theo 7 failure point trong paper của Barnett và cộng sự
    (Seven Failure Points When Engineering a RAG System, CAIN 2024).
  * Trace được ghi vào logs/traces.jsonl, nên xem lại được lịch sử, đo latency,
    và lọc ra các câu lỗi để đưa vào golden set.

Trang này dùng lại các khối của trang 02–05 (chunking, BM25, RRF, rerank, gọi LLM),
nhưng không sửa gì ở các trang đó.
"""

import json
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import rag_lib
import rag_trace
from rag_trace import Tracer, chunk_ref, mask_pii, normalize
from ui_help import HELP, embedding_model_picker
from app_02_chunking import (
    STRATEGIES,
    cached_documents,
    cached_store,
    example_picker,
    filter_docs,
    make_chunks,
    scope_options,
    step01,
)
from app_03_hybrid import cached_bm25, fuse_with_details, fused_units
from app_04_reranking import RERANKERS, cached_reranker, rerank_with_scores
from app_05_citations import REFUSAL, call_llm, support_score


# --- Nội dung tĩnh ----------------------------------------------------------------

# Sơ đồ: một trace gồm những span nào, mỗi span ghi gì.
TRACE_DOT = """
digraph {
  rankdir=LR; nodesep=0.25; ranksep=0.35;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, fillcolor="#eef4fb", color="#7a9cc6"];
  edge [color="#7a9cc6"];
  subgraph cluster_trace {
    label="1 trace = 1 câu hỏi  (trace_id, thời điểm, thiết lập, version của index và model)";
    fontname="Helvetica"; fontsize=11; style="rounded,dashed"; color="#999999";
    q   [label="query\\n─────────\\ncâu hỏi (đã che PII)\\nđộ dài"];
    b   [label="retrieve.bm25\\n─────────\\nid + điểm BM25\\ncủa từng ứng viên"];
    v   [label="retrieve.vector\\n─────────\\nid + cosine\\ncủa từng ứng viên"];
    f   [label="fuse.rrf\\n─────────\\nhạng sau khi gộp"];
    r   [label="rerank\\n─────────\\nđiểm cross-encoder\\ntrước / sau"];
    c   [label="context\\n─────────\\nchunk vào prompt\\nchunk bị cắt bớt"];
    g   [label="generate\\n─────────\\nmodel, token, latency\\ncâu trả lời, lỗi API"];
    q -> b; q -> v; b -> f; v -> f; f -> r -> c -> g;
  }
  log [shape=note, fillcolor="#fff7e0", color="#c9a227",
       label="logs/traces.jsonl\\nmỗi trace một dòng JSON"];
  g -> log [style=dashed, label=" save_trace() "];
}
"""

# 7 failure point của Barnett và cộng sự, kèm dấu hiệu nhận ra chúng trong trace.
FAILURE_POINTS = [
    ("FP1 Missing Content", "Tài liệu / ingest",
     "Không chunk nào chứa câu trả lời. Hệ thống nên nói \"không biết\", nhưng model lại bịa ra câu trả lời.",
     "Không chunk nào trong index có bằng chứng. Log ingest cho biết file có bị bỏ qua không."),
    ("FP2 Missed the Top Ranked", "Retrieve / rerank",
     "Câu trả lời có trong tài liệu nhưng chunk đó xếp dưới top k.",
     "Chunk đúng có trong span bm25 / vector / rrf nhưng không có trong top k của span rerank."),
    ("FP3 Not in Context", "Ghép context",
     "Chunk đúng đã được tìm thấy nhưng bị loại khi ghép prompt, ví dụ do vượt giới hạn độ dài.",
     "Chunk đúng nằm trong top k nhưng có tên trong danh sách dropped_chunks của span context."),
    ("FP4 Not Extracted", "Generate",
     "Câu trả lời nằm ngay trong context nhưng model không lấy ra được, thường vì context nhiều nhiễu.",
     "Span context có chunk đúng, nhưng span generate trả lời \"không có thông tin\" hoặc trả lời sai."),
    ("FP5 Wrong Format", "Generate",
     "Người dùng cần bảng hoặc danh sách nhưng model bỏ qua yêu cầu định dạng.",
     "Câu trả lời trong span generate không đúng định dạng đã yêu cầu."),
    ("FP6 Incorrect Specificity", "Generate",
     "Câu trả lời quá chung chung hoặc quá chi tiết so với điều người dùng cần.",
     "Cần người xem lại, hoặc đánh dấu bằng feedback 👍/👎 của người dùng."),
    ("FP7 Incomplete", "Generate",
     "Câu trả lời đúng nhưng thiếu ý, dù ý đó có trong context.",
     "So câu trả lời với các chunk trong span context, hoặc dùng LLM judge (trang 06)."),
]

# Các tầng mà hàm diagnose() kiểm tra, theo đúng thứ tự dữ liệu chảy qua pipeline.
# id: (tên tầng, câu hỏi kiểm tra, failure point nếu tầng này hỏng, gợi ý sửa)
STAGES = {
    "docs": ("Tài liệu", "Tài liệu gốc có chứa bằng chứng không?", "FP1 Missing Content",
             "Bổ sung tài liệu, hoặc để hệ thống trả lời \"không biết\". Mở tab **Log lúc ingest** xem "
             "file có bị bỏ qua khi nạp không."),
    "chunks": ("Chunking", "Có chunk nào chứa trọn bằng chứng không?", "Chunking cắt đôi bằng chứng",
               "Bằng chứng nằm vắt qua hai chunk. Tăng overlap, tăng chunk size, hoặc chunk theo tiêu đề "
               "(trang 02)."),
    "candidates": ("Tìm ứng viên", "Chunk đúng có trong danh sách ứng viên của hybrid không?",
                   "FP2 Missed the Top Ranked",
                   "Cả BM25 lẫn vector đều không tìm ra. Thử viết lại câu hỏi, tăng số ứng viên, đổi "
                   "embedding model, hoặc dùng chunking có ngữ cảnh (D, E ở trang 02)."),
    "topk": ("Rerank / top k", "Chunk đúng có lọt vào top k không?", "FP2 Missed the Top Ranked",
             "Chunk đúng có trong ứng viên nhưng bị xếp dưới top k. Bật rerank, đổi cross-encoder, "
             "hoặc tăng k."),
    "context": ("Ghép context", "Chunk đúng có thật sự vào prompt không?", "FP3 Not in Context",
                "Chunk đúng bị cắt vì vượt giới hạn context. Tăng giới hạn, giảm k, hoặc rút gọn chunk."),
    "generate": ("Sinh câu trả lời", "Câu trả lời có dùng bằng chứng không?", "FP4 Not Extracted",
                 "Context đã có câu trả lời mà model không lấy ra. Giảm nhiễu (k nhỏ hơn, rerank), "
                 "viết prompt rõ hơn, hoặc dùng model mạnh hơn."),
}

STATUS_ICON = {"pass": "✅", "fail": "❌", "warn": "⚠️", "skip": "⏭️"}
STATUS_COLOR = {"pass": "#d4edda", "fail": "#f8d7da", "warn": "#fff3cd", "skip": "#eeeeee"}

QUESTION_SETS = {
    "Câu hỏi chung (golden_set_vi.json)": rag_lib.GOLDEN_SET_PATH,
    "Câu hỏi hybrid (golden_set_hybrid_vi.json)": rag_lib.PAGE_QUESTION_SETS["03"],
    "Câu hỏi rerank (golden_set_rerank_vi.json)": rag_lib.PAGE_QUESTION_SETS["04"],
    "Câu hỏi trích dẫn (golden_set_citations_vi.json)": rag_lib.PAGE_QUESTION_SETS["05"],
}

# Nội dung icon ? riêng của trang bonus.
HELP_BUDGET = ("Tổng số ký tự tối đa của các chunk được ghép vào prompt. Chunk được thêm lần lượt theo hạng. "
               "Tới chunk đầu tiên làm vượt giới hạn thì dừng: chunk đó và mọi chunk sau nó bị bỏ "
               "(hàm rag_lib.build_context).\n\nHạ con số này xuống (ví dụ 1500) để tự tạo ra lỗi "
               "FP3 Not in Context rồi xem trace ghi lại lỗi đó ra sao.")
HELP_USE_LLM = ("Tắt: trace dừng ở tầng context, chạy nhanh và không tốn gì.\n\nBật: gọi LLM thật, trace có thêm "
                "span generate (model, token, thời gian, câu trả lời). Nếu gọi lỗi, ví dụ Ollama chưa chạy, "
                "span đó sẽ ghi lại lỗi thay vì làm dừng trang.")


# --- Chạy pipeline có ghi trace ------------------------------------------------------

def run_traced(question: str, expected: str, cfg: dict, store, index, reranker, all_chunks, docs,
               mode: str = "single") -> dict:
    """Chạy một câu hỏi qua pipeline, mỗi tầng ghi một span. Trả về trace đã chẩn đoán.
    Trace cũng giữ các chunk trong context (khoá "_context_docs") để trang hiển thị; khoá này
    bị bỏ đi trước khi ghi file."""
    tracer = Tracer("rag_query", mode=mode, scope=cfg["scope"], strategy=cfg["strategy"],
                    chunk_size=cfg["size"], overlap=cfg["overlap"], k=cfg["k"],
                    candidates=cfg["candidates"], rrf_k=cfg["rrf_k"],
                    reranker=cfg["reranker"] if reranker else None, budget_chars=cfg["budget"],
                    embedding_model=cfg["embedding"], index_size=len(all_chunks),
                    llm=f"{cfg['provider']}:{cfg['model']}" if cfg["use_llm"] else None)

    with tracer.span("query") as out:
        out["question"] = mask_pii(question)
        out["length"] = len(question)
        out["has_expected"] = bool(expected)

    # F (parent-child): tìm trên chunk con nên lấy nhiều hơn, rồi đổi sang chunk cha ở bước fuse.
    first_k = rag_lib.first_stage_size(all_chunks, cfg["candidates"])
    with tracer.span("retrieve.bm25", k=first_k) as out:
        bm25 = index.search_with_scores(question, k=first_k)
        out["results"] = [chunk_ref(d, r, s, expected) for r, (d, s) in enumerate(bm25, 1)]

    with tracer.span("retrieve.vector", k=first_k) as out:
        vector = store.similarity_search_with_score(question, k=first_k)
        out["results"] = [chunk_ref(d, r, s, expected) for r, (d, s) in enumerate(vector, 1)]

    with tracer.span("fuse.rrf", rrf_k=cfg["rrf_k"]) as out:
        fused = fused_units(fuse_with_details(vector, bm25, cfg["rrf_k"]), all_chunks)[:cfg["candidates"]]
        out["results"] = [chunk_ref(row["doc"], r, row["rrf"], expected) for r, row in enumerate(fused, 1)]

    if reranker is not None:
        with tracer.span("rerank", model=cfg["reranker"], top_n=cfg["k"]) as out:
            reranked = rerank_with_scores(reranker, question, [row["doc"] for row in fused])
            top = [doc for doc, _ in reranked[:cfg["k"]]]
            out["results"] = [chunk_ref(d, r, s, expected) for r, (d, s) in enumerate(reranked[:cfg["k"]], 1)]
    else:
        top = [row["doc"] for row in fused[:cfg["k"]]]

    with tracer.span("context", budget_chars=cfg["budget"]) as out:
        # count_tokens=len: ở trang này giới hạn tính bằng ký tự, để dễ thử tay.
        kept, dropped, used = rag_lib.build_context(top, cfg["budget"], count_tokens=len)
        out["kept"] = [chunk_ref(d, r, None, expected) for r, d in enumerate(kept, 1)]
        out["dropped_chunks"] = [chunk_ref(d, r, None, expected)
                                 for r, d in enumerate(dropped, len(kept) + 1)]
        out["chars"] = used
        if dropped:
            rag_trace.logger.warning("trace=%s context: bỏ %d chunk vì vượt %d ký tự",
                                     tracer.trace["trace_id"], len(dropped), cfg["budget"])

    if cfg["use_llm"]:
        try:
            with tracer.span("generate", provider=cfg["provider"], model=cfg["model"]) as out:
                llm = call_llm(cfg["provider"], cfg["model"], question, kept)
                out["answer"] = llm["raw"]
                out["tokens_in"] = llm["tokens_in"]
                out["tokens_out"] = llm["tokens_out"]
                # Ollama: số token thật sự đã đọc, và num_ctx. Hai số gần nhau là dấu hiệu prompt bị cắt.
                out["prompt_tokens"] = llm["prompt_tokens"]
                out["num_ctx"] = llm["num_ctx"]
                out["near_num_ctx"] = llm["near_limit"]
                # Chunk bị bỏ thêm ở bước này cho vừa num_ctx (ngoài giới hạn ký tự ở span context).
                out["dropped_chunks"] = [chunk_ref(d, None, None, expected) for d in llm["dropped_chunks"]]
                if llm["near_limit"] or llm["dropped_chunks"]:
                    rag_trace.logger.warning("trace=%s generate: prompt %s token, num_ctx=%s, bỏ %d chunk",
                                             tracer.trace["trace_id"], llm["prompt_tokens"], llm["num_ctx"],
                                             len(llm["dropped_chunks"]))
        except Exception:
            pass  # span "generate" đã ghi lỗi; trang vẫn hiện trace để bạn thấy lỗi nằm ở đâu

    trace = tracer.finish(question=mask_pii(question), expected=expected)
    trace["diagnosis"] = diagnose(trace, expected, docs, all_chunks)
    rag_trace.save_trace(trace)
    trace["_context_docs"] = kept
    return trace


def span(trace: dict, name: str) -> dict | None:
    return next((s for s in trace["spans"] if s["name"] == name), None)


def first_hit(results: list[dict]):
    """Hạng của chunk đầu tiên có bằng chứng, hoặc None."""
    return next((r["rank"] for r in results if r.get("has_evidence")), None)


def diagnose(trace: dict, expected: str, docs, chunks) -> dict:
    """Đi qua các tầng theo thứ tự, ghi kết quả từng tầng, và chỉ ra tầng đầu tiên bị hỏng."""
    rows = []

    def add(stage: str, status: str, detail: str):
        rows.append({"stage": stage, "status": status, "detail": detail})

    gen = span(trace, "generate")
    answer = (gen or {}).get("outputs", {}).get("answer", "")
    refused = REFUSAL in answer.lower()

    if not expected:  # câu cố ý không có trong tài liệu: chỉ cần xem model có từ chối không
        add("docs", "pass", "Câu này cố ý nằm ngoài tài liệu, nên không có bằng chứng để tìm.")
        if gen is None:
            add("generate", "skip", "Chưa gọi LLM. Bật \"Gọi LLM\" để xem model có từ chối đúng không.")
        elif gen["status"] == "error":
            add("generate", "fail", f"Gọi LLM bị lỗi: {gen['error']}")
        elif refused:
            add("generate", "pass", "Model từ chối trả lời, đúng như mong đợi.")
        else:
            add("generate", "fail", "Tài liệu không có câu trả lời nhưng model vẫn trả lời. Đây là FP1: "
                                    "model bịa thay vì nói không biết.")
        return finish_diagnosis(rows)

    key = normalize(expected)
    in_docs = sum(key in normalize(d.page_content) for d in docs)
    in_chunks = sum(key in normalize(c.page_content) for c in chunks)
    add("docs", "pass" if in_docs else "fail",
        f"{in_docs} tài liệu chứa bằng chứng." if in_docs else "Không tài liệu nào chứa đoạn bằng chứng.")
    if in_docs:
        add("chunks", "pass" if in_chunks else "fail",
            f"{in_chunks} chunk chứa trọn bằng chứng." if in_chunks
            else "Tài liệu có bằng chứng nhưng không chunk nào chứa trọn: chunking đã cắt đôi nó.")

    bm25 = first_hit(span(trace, "retrieve.bm25")["outputs"]["results"])
    vector = first_hit(span(trace, "retrieve.vector")["outputs"]["results"])
    fused = first_hit(span(trace, "fuse.rrf")["outputs"]["results"])
    n = trace["attributes"]["candidates"]
    if in_chunks:
        detail = f"BM25: hạng {bm25 or '—'} · vector: hạng {vector or '—'} · sau RRF: hạng {fused or '—'} (trên {n} ứng viên)."
        add("candidates", "pass" if fused else "fail", detail)

    k = trace["attributes"]["k"]
    rerank = span(trace, "rerank")
    if fused:
        top_rank = first_hit(rerank["outputs"]["results"]) if rerank else (fused if fused <= k else None)
        where = "sau rerank" if rerank else "theo RRF (không rerank)"
        add("topk", "pass" if top_rank else "fail",
            f"Hạng {top_rank} {where}, nằm trong top {k}." if top_rank
            else f"Có trong ứng viên (RRF hạng {fused}) nhưng rơi khỏi top {k} {where}.")
        if top_rank:
            ctx = span(trace, "context")["outputs"]
            in_ctx = first_hit(ctx["kept"])
            add("context", "pass" if in_ctx else "fail",
                f"Chunk đúng vào prompt ({ctx['chars']} ký tự)." if in_ctx
                else f"Chunk đúng bị bỏ vì vượt giới hạn {trace['attributes']['budget_chars']} ký tự.")
            if in_ctx:
                if gen is None:
                    add("generate", "skip", "Chưa gọi LLM. Bật \"Gọi LLM\" ở thanh bên để kiểm tra tầng cuối.")
                elif gen["status"] == "error":
                    add("generate", "fail", f"Gọi LLM bị lỗi (hạ tầng, không phải chất lượng): {gen['error']}")
                elif refused:
                    add("generate", "fail", "Context có bằng chứng nhưng model trả lời là không có thông tin.")
                else:
                    score, _ = support_score(expected, answer)
                    if score >= 0.6:
                        add("generate", "pass", f"{score:.0%} từ của bằng chứng có trong câu trả lời.")
                    else:
                        add("generate", "warn", f"Chỉ {score:.0%} từ của bằng chứng có trong câu trả lời. "
                                                "Model có thể diễn đạt khác nên cần đọc lại, hoặc chấm bằng "
                                                "LLM judge như trang 06.")
    return finish_diagnosis(rows)


def finish_diagnosis(rows: list[dict]) -> dict:
    failed = next((r for r in rows if r["status"] == "fail"), None)
    if failed:
        verdict = STAGES[failed["stage"]][0]
        fp = STAGES[failed["stage"]][2]
    elif any(r["status"] == "warn" for r in rows):
        verdict, fp = "Cần đọc lại câu trả lời", ""
    else:
        last = rows[-1]["stage"] if rows else ""
        verdict = "Không lỗi" if last == "generate" and rows[-1]["status"] == "pass" else "Không lỗi tới context"
        fp = ""
    return {"rows": rows, "verdict": verdict, "failure_point": fp}


# --- Hiển thị một trace -------------------------------------------------------------

def funnel_dot(rows: list[dict]) -> str:
    """Các tầng nối nhau từ trái sang phải, tô màu theo kết quả. Tầng chưa chạy tới thì mờ."""
    seen = {r["stage"]: r for r in rows}
    lines = ['digraph { rankdir=LR; nodesep=0.2;',
             'node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];']
    ids = list(STAGES)
    for stage in ids:
        name = STAGES[stage][0]
        row = seen.get(stage)
        if row:
            lines.append(f'{stage} [label="{name}\\n{STATUS_ICON[row["status"]]}", '
                         f'fillcolor="{STATUS_COLOR[row["status"]]}"];')
        else:
            lines.append(f'{stage} [label="{name}\\n—", fillcolor="#fafafa", style="rounded,dashed", '
                         f'fontcolor="#aaaaaa", color="#cccccc"];')
    lines.append(" -> ".join(ids) + ";")
    lines.append("}")
    return "\n".join(lines)


def show_diagnosis(trace: dict, key: str):
    diag = trace["diagnosis"]
    st.graphviz_chart(funnel_dot(diag["rows"]))
    failed = next((r for r in diag["rows"] if r["status"] == "fail"), None)
    if failed:
        name, _, fp, fix = STAGES[failed["stage"]]
        st.error(f"**Tầng đầu tiên bị hỏng: {name}** ({fp}). {failed['detail']}\n\n**Hướng sửa:** {fix}")
    elif diag["verdict"] == "Cần đọc lại câu trả lời":
        st.warning("Retrieval và context đều ổn. Riêng câu trả lời chưa chắc đúng, cần người đọc lại.")
    elif diag["verdict"] == "Không lỗi tới context":
        st.success("Chunk đúng đã đi tới tận prompt. Bật **Gọi LLM** để kiểm tra nốt tầng sinh câu trả lời.")
    else:
        st.success("Không tầng nào làm rơi bằng chứng.")
    st.dataframe(
        [{"": STATUS_ICON[r["status"]], "tầng": STAGES[r["stage"]][0], "kiểm tra": STAGES[r["stage"]][1],
          "kết quả trong trace": r["detail"]} for r in diag["rows"]],
        hide_index=True, width="stretch", key=f"{key}_diag",
    )


def timeline_chart(trace: dict, key: str):
    """Biểu đồ Gantt: span nào bắt đầu lúc nào, chạy bao lâu."""
    df = pd.DataFrame([{"span": s["name"], "bắt đầu (ms)": s["start_ms"],
                        "kết thúc (ms)": s["start_ms"] + s.get("duration_ms", 0),
                        "thời gian (ms)": s.get("duration_ms", 0), "trạng thái": s["status"]}
                       for s in trace["spans"]])
    chart = alt.Chart(df).mark_bar(cornerRadius=3, height=16).encode(
        x=alt.X("bắt đầu (ms):Q", title="thời gian từ lúc nhận câu hỏi (ms)"),
        x2="kết thúc (ms):Q",
        y=alt.Y("span:N", sort=None, title=None),
        color=alt.Color("trạng thái:N", scale=alt.Scale(domain=["ok", "error"], range=["#5b8def", "#e45756"]),
                        legend=None),
        tooltip=["span", "thời gian (ms)", "trạng thái"],
    ).properties(height=34 * len(df) + 20)
    st.altair_chart(chart, width="stretch", key=f"{key}_timeline")


def show_trace(trace: dict, key: str):
    """Toàn bộ một trace: số liệu chính, chẩn đoán, timeline, từng span, dòng JSON thô."""
    a, b, c, d = st.columns(4)
    a.metric("trace_id", trace["trace_id"])
    b.metric("Tổng thời gian", f"{trace['total_ms']:.0f} ms")
    c.metric("Trạng thái", trace["status"])
    d.metric("Chẩn đoán", trace["diagnosis"]["verdict"])
    st.caption(f"Câu hỏi: {trace['question']}" + (f" · Bằng chứng cần có: \"{trace['expected']}\""
                                                  if trace.get("expected") else " · Câu không có đáp án trong tài liệu"))

    st.markdown("##### Chẩn đoán: dữ liệu đã đi qua những tầng nào")
    show_diagnosis(trace, key)

    gen = span(trace, "generate")
    if gen and gen["status"] == "ok":
        st.markdown("##### Câu trả lời của LLM")
        st.markdown(gen["outputs"]["answer"])
        outputs = gen["outputs"]
        if outputs.get("dropped_chunks"):
            st.warning(f"Đã bỏ {len(outputs['dropped_chunks'])} chunk xếp cuối để prompt vừa "
                       f"num_ctx={outputs.get('num_ctx')} của Ollama.")
        if outputs.get("near_num_ctx"):
            st.warning(f"Ollama đã đọc {outputs.get('prompt_tokens')} token, gần chạm num_ctx="
                       f"{outputs.get('num_ctx')}. Phần đầu prompt có thể đã bị cắt. "
                       "Tăng ANSWER_NUM_CTX trong .env.")

    st.markdown("##### Timeline: tầng nào tốn thời gian")
    timeline_chart(trace, key)

    st.markdown("##### Từng span")
    st.caption("Mở một span để xem đầu vào và đầu ra đã ghi. Cột `has_evidence` chỉ có khi chạy với "
               "golden set: chunk đó có chứa bằng chứng hay không.")
    for s in trace["spans"]:
        icon = "🔴" if s["status"] == "error" else "🟢"
        with st.expander(f"{icon} {s['name']} · {s.get('duration_ms', 0):.0f} ms"):
            if "error" in s:
                st.error(s["error"])
            st.json(s, expanded=2)

    clean = {key: value for key, value in trace.items() if not key.startswith("_")}
    line = json.dumps(clean, ensure_ascii=False, default=str)
    with st.expander(f"Dòng JSON được ghi vào logs/traces.jsonl ({len(line):,} ký tự)"):
        st.code(line[:3000] + (" …" if len(line) > 3000 else ""), language="json", wrap_lines=True)
        st.download_button("Tải trace này (.json)", json.dumps(clean, ensure_ascii=False, indent=2, default=str),
                           file_name=f"trace_{trace['trace_id']}.json", mime="application/json",
                           key=f"{key}_download")


# --- Log lúc ingest ----------------------------------------------------------------

def scan_ingest() -> tuple[list[dict], dict]:
    """Quét data/ giống loader của bước 01, nhưng ghi lại MỌI quyết định thay vì bỏ qua trong im lặng."""
    tracer = Tracer("ingest", data_dir=str(step01.DATA_DIR))
    rows = []
    with tracer.span("ingest.scan") as out:
        for path in sorted(step01.DATA_DIR.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(step01.DATA_DIR).as_posix()
            suffix = path.suffix.lower() or "(không đuôi)"
            row = {"file": rel, "loại": suffix, "KB": round(path.stat().st_size / 1024, 1)}
            if path.suffix.lower() not in step01.SUPPORTED_TYPES:
                row.update({"mức": "WARNING", "quyết định": "bỏ qua", "lý do": f"loader không hỗ trợ {suffix}"})
            else:
                raw = path.read_bytes()
                text = raw.decode("utf-8", errors="replace")
                broken = text.count("\ufffd")  # ký tự thay thế: byte không đọc được bằng UTF-8
                if suffix in {".html", ".htm"}:
                    text = step01.html_to_text(text)
                row["số ký tự"] = len(text)
                if broken:
                    row.update({"mức": "ERROR", "quyết định": "nạp, nhưng hỏng chữ",
                                "lý do": f"{broken} byte không đọc được bằng UTF-8; errors=\"ignore\" sẽ xoá chúng đi"})
                elif len(text.strip()) < 50:
                    row.update({"mức": "WARNING", "quyết định": "nạp", "lý do": "gần như rỗng sau khi bỏ HTML"})
                else:
                    row.update({"mức": "INFO", "quyết định": "nạp", "lý do": ""})
            rows.append(row)
        counts = {level: sum(r["mức"] == level for r in rows) for level in ("INFO", "WARNING", "ERROR")}
        out.update(files=len(rows), **counts,
                   skipped=[r["file"] for r in rows if r["quyết định"] == "bỏ qua"])
    trace = tracer.finish()
    rag_trace.save_trace(trace)
    return rows, trace


LOADER_BEFORE = '''# 01_minimal_rag.py: file không hỗ trợ bị bỏ qua, không ai biết
for path in sorted(DATA_DIR.rglob("*")):
    if not path.is_file() or path.suffix.lower() not in SUPPORTED_TYPES:
        continue                                   # ảnh, PDF, .docx... biến mất
    text = path.read_text(encoding="utf-8", errors="ignore")   # byte hỏng bị xoá
'''

LOADER_AFTER = '''import logging
log = logging.getLogger("minirag.ingest")

for path in sorted(DATA_DIR.rglob("*")):
    if not path.is_file():
        continue
    if path.suffix.lower() not in SUPPORTED_TYPES:
        log.warning("skip file=%s reason=unsupported_type", path)   # ghi lại, không im lặng
        continue
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    if (broken := text.count("\\ufffd")):
        log.error("decode file=%s broken_bytes=%d", path, broken)
    log.info("load file=%s chars=%d", path, len(text))
'''


# --- Trang -------------------------------------------------------------------------

def page_08_logging():
    st.title("08 · Bonus · Logging và trace")
    st.markdown(
        "**Định nghĩa.** *Logging* là ghi lại những gì hệ thống đã làm. Với RAG, một dòng log kiểu "
        "\"đã trả lời xong\" không đủ dùng. Bạn cần một **trace** cho mỗi câu hỏi. Trace gồm nhiều **span**, "
        "mỗi span là một tầng của pipeline (BM25, vector, RRF, rerank, ghép context, gọi LLM) và ghi lại "
        "tầng đó nhận gì, trả gì, chạy bao lâu, có lỗi không."
    )
    st.markdown(
        "**Vì sao cần.** Một câu trả lời sai có thể đến từ năm sáu tầng khác nhau. Nếu chỉ nhìn câu trả lời "
        "cuối cùng, bạn sẽ đoán mò rồi đi sửa prompt, trong khi lỗi thật có khi nằm ở chunking. Có trace thì "
        "bạn lần theo chunk đúng qua từng tầng và thấy nó rơi mất ở đâu."
    )
    st.graphviz_chart(TRACE_DOT)

    with st.expander("📌 7 failure point của RAG và dấu hiệu nhận ra trong trace", expanded=False):
        st.markdown(
            "Barnett và cộng sự đúc kết 7 điểm hỏng từ ba hệ thống RAG thật (nghiên cứu, giáo dục, y sinh) "
            "trong paper *Seven Failure Points When Engineering a Retrieval Augmented Generation System* "
            "(CAIN 2024). Cột cuối là cách mình nhận ra từng điểm hỏng khi đọc trace của trang này."
        )
        st.dataframe([{"failure point": fp, "tầng": stage, "nghĩa là": meaning, "thấy trong trace ở đâu": sign}
                      for fp, stage, meaning, sign in FAILURE_POINTS], hide_index=True, width="stretch")
        st.caption("Trang này tự chẩn đoán được FP1 đến FP4 vì có golden set (biết trước bằng chứng). "
                   "FP5 đến FP7 liên quan tới chất lượng câu trả lời, nên cần người đọc hoặc LLM judge.")

    st.markdown(
        "**Nội dung demo.**\n\n"
        "1. **Một câu hỏi:** chạy pipeline có ghi trace, rồi xem chẩn đoán tầng lỗi, timeline và từng span.\n"
        "2. **Cả bộ câu hỏi:** chạy cả golden set, đếm xem mỗi tầng làm hỏng bao nhiêu câu.\n"
        "3. **Log lúc ingest:** xem loader của bước 01 đang bỏ qua những gì mà không báo.\n"
        "4. **Lịch sử trace:** đọc lại file `logs/traces.jsonl`, lọc trace lỗi, đo latency.\n"
        "5. **Best practice:** ghi gì, không ghi gì, và khi nào chuyển sang công cụ như Langfuse, Phoenix."
    )

    all_docs = cached_documents()

    # ---------- Thiết lập ở thanh bên ----------
    with st.sidebar:
        st.subheader("Thiết lập")
        scope = st.selectbox("Tài liệu", scope_options(all_docs), index=1, help=HELP["scope"])
        strategy = st.selectbox("Chiến lược chunking (từ bước 02)", list(STRATEGIES), index=2,
                                help=HELP["strategy"])
        size = st.number_input("Kích thước chunk (ký tự)", 100, 3000, 800, step=100, help=HELP["chunk_size"])
        overlap = st.number_input("Chunk overlap (số ký tự lặp lại giữa hai chunk liền nhau)", 0, 1000, 100,
                                  step=50, help=HELP["overlap"])
        fixed_size = 300
        if strategy.startswith("A"):
            fixed_size = st.number_input("Kích thước chunk cho A (cố định)", 50, 3000, 300, step=50,
                                         help=HELP["fixed_size"])
        k = st.slider("Số chunk đưa cho LLM (k)", 1, 10, 4, help=HELP["k_05"])
        candidates = st.slider("Số ứng viên của hybrid", 5, 50, 20, help=HELP["candidates_rerank"])
        rrf_k = st.number_input("Hằng số RRF (từ bước 03)", 1, 200, 60, help=HELP["rrf_k"])
        use_rerank = st.checkbox("Rerank bằng cross-encoder (bước 04)", value=True, help=HELP["use_rerank"])
        reranker_name = st.selectbox("Cross-encoder (reranker)", list(RERANKERS), disabled=not use_rerank,
                                     help=HELP["reranker"])
        budget = st.number_input("Giới hạn context (ký tự)", 300, 20000, 6000, step=300, help=HELP_BUDGET)
        embedding = embedding_model_picker()
        st.subheader("LLM")
        use_llm = st.checkbox("Gọi LLM (thêm span generate)", value=False, help=HELP_USE_LLM)
        providers = ["ollama", "anthropic"]
        default = providers.index(step01.LLM_PROVIDER) if step01.LLM_PROVIDER in providers else 0
        provider = st.radio("Provider", providers, index=default, disabled=not use_llm, help=HELP["provider"])
        if provider == "ollama":
            model = st.text_input("Model Ollama (xem `ollama list`)", step01.OLLAMA_MODEL, disabled=not use_llm,
                                  help=HELP["model_ollama"])
        else:
            model = st.text_input("Model Claude", step01.CLAUDE_MODEL, disabled=not use_llm,
                                  help=HELP["model_claude"])

    if overlap >= size:
        st.error("Overlap phải nhỏ hơn kích thước chunk.")
        return
    docs = filter_docs(all_docs, scope)
    if not docs:
        st.warning("Không có tài liệu nào trong phạm vi này.")
        return
    cfg = {"scope": scope, "strategy": strategy, "size": size, "overlap": overlap, "k": k,
           "candidates": candidates, "rrf_k": rrf_k, "reranker": reranker_name, "budget": budget,
           "embedding": embedding, "use_llm": use_llm, "provider": provider, "model": model}

    def load_pipeline():
        """Nạp các phần chậm (đã cache ở trang 02–04). Trả về None nếu không tải được reranker."""
        chunks = make_chunks(strategy, docs, size, overlap, fixed_size)
        index, _ = cached_bm25(strategy, scope, size, overlap, fixed_size)
        with st.spinner("Đang chuẩn bị vector store (chỉ chunk chưa có trong vector DB mới phải embed)..."):
            store, _ = cached_store(strategy, scope, size, overlap, fixed_size, embedding)
        reranker = None
        if use_rerank:
            with st.spinner(f"Đang tải {reranker_name} (lần đầu phải download)..."):
                reranker, _ = cached_reranker(reranker_name)
        return chunks, index, store, reranker

    tab_one, tab_batch, tab_ingest, tab_history, tab_best = st.tabs(
        ["① Một câu hỏi", "② Cả bộ câu hỏi", "③ Log lúc ingest", "④ Lịch sử trace", "⑤ Best practice"])

    # ---------- ① Một câu hỏi ----------
    with tab_one:
        st.markdown(
            "Chọn một câu mẫu rồi bấm **Chạy và ghi trace**. Mỗi câu mẫu có sẵn đoạn bằng chứng, nên trang "
            "biết chunk nào là chunk đúng và lần theo nó qua từng tầng.\n\n"
            "**Thử tạo lỗi để xem trace bắt được không:**\n"
            "- Hạ **Giới hạn context** xuống 900: chỉ chunk hạng 1 còn vừa prompt. Câu nào có chunk đúng ở "
            "hạng 2 trở xuống sẽ bị báo FP3. Chạy tab ② để xem đó là những câu nào.\n"
            "- Đặt **k = 1** và tắt rerank, nhiều câu sẽ rơi vào FP2.\n"
            "- Chọn chiến lược **A** với kích thước 100: bằng chứng dài bị cắt đôi, trace báo lỗi ở tầng Chunking.\n"
            "- Chọn câu về giá vé máy bay (không có trong tài liệu), bật **Gọi LLM**, xem model có từ chối không."
        )
        unanswerable = [item for item in rag_lib.load_golden_set() if not item["evidence"]]
        question, expected = example_picker(extra=unanswerable)
        if st.button("Chạy và ghi trace", type="primary"):
            try:
                chunks, index, store, reranker = load_pipeline()
            except Exception as error:
                st.error(f"Không chuẩn bị được pipeline: {error}")
                return
            with st.spinner("Đang chạy pipeline" + (" và gọi LLM..." if use_llm else "...")):
                st.session_state["trace_run"] = run_traced(question, expected, cfg, store, index, reranker,
                                                           chunks, docs)
        run = st.session_state.get("trace_run")
        if run is None:
            st.info("Bấm **Chạy và ghi trace** để bắt đầu. Lần đầu có thể mất một lúc vì phải embed và tải reranker.")
        else:
            if normalize(run["question"]) != normalize(mask_pii(question)):
                st.info("Trace bên dưới là của câu hỏi trước. Bấm **Chạy và ghi trace** để chạy câu mới.")
            show_trace(run, key="one")

    # ---------- ② Cả bộ câu hỏi ----------
    with tab_batch:
        st.markdown(
            "Chạy lần lượt mọi câu trong một bộ câu hỏi, **không gọi LLM**, rồi đếm xem mỗi câu hỏng ở tầng nào. "
            "Đây là cách dùng log để trả lời câu hỏi \"nên sửa tầng nào trước\": tầng nào làm hỏng nhiều câu "
            "nhất thì sửa trước."
        )
        set_name = st.selectbox("Bộ câu hỏi", list(QUESTION_SETS))
        if st.button("Chạy cả bộ và ghi trace"):
            items = [item for item in rag_lib.load_golden_set(QUESTION_SETS[set_name]) if item["evidence"]]
            try:
                chunks, index, store, reranker = load_pipeline()
            except Exception as error:
                st.error(f"Không chuẩn bị được pipeline: {error}")
                return
            batch_cfg = dict(cfg, use_llm=False)
            progress = st.progress(0.0, text="Đang chạy...")
            results = []
            for i, item in enumerate(items, 1):
                trace = run_traced(item["question"], item["evidence"], batch_cfg, store, index, reranker,
                                   chunks, docs, mode="batch")
                results.append({"câu hỏi": item["question"], "evidence": item["evidence"],
                                "tầng lỗi đầu tiên": trace["diagnosis"]["verdict"],
                                "failure point": trace["diagnosis"]["failure_point"],
                                "chi tiết": next((r["detail"] for r in trace["diagnosis"]["rows"]
                                                  if r["status"] == "fail"), ""),
                                "ms": trace["total_ms"], "trace_id": trace["trace_id"]})
                progress.progress(i / len(items), text=f"{i}/{len(items)} câu")
            progress.empty()
            st.session_state["trace_batch"] = {"set": set_name, "results": results}

        batch = st.session_state.get("trace_batch")
        if batch:
            df = pd.DataFrame(batch["results"])
            st.caption(f"Bộ câu hỏi: {batch['set']} · {len(df)} câu có đáp án")
            counts = df["tầng lỗi đầu tiên"].value_counts().reset_index()
            counts.columns = ["tầng", "số câu"]
            order = ["Không lỗi tới context"] + [STAGES[s][0] for s in STAGES]
            chart = alt.Chart(counts).mark_bar(cornerRadius=3).encode(
                x=alt.X("số câu:Q", title="số câu", axis=alt.Axis(tickMinStep=1, format="d")),
                y=alt.Y("tầng:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.condition(alt.datum["tầng"] == "Không lỗi tới context",
                                    alt.value("#59a14f"), alt.value("#e45756")),
                tooltip=["tầng", "số câu"],
            ).properties(height=40 * len(counts) + 20)
            text = chart.mark_text(align="left", dx=4).encode(text="số câu:Q", color=alt.value("#333"))
            st.altair_chart(chart + text, width="stretch")
            st.dataframe(df.drop(columns=["evidence"]), hide_index=True, width="stretch")

            failed = df[df["tầng lỗi đầu tiên"] != "Không lỗi tới context"]
            if len(failed):
                st.markdown(
                    f"**Đưa câu lỗi trở lại golden set.** {len(failed)} câu hỏng ở trên là ứng viên tốt cho bộ "
                    "câu hỏi kiểm thử: lần sau sửa pipeline, bạn chạy lại để chắc chắn chúng đã hết lỗi. File tải "
                    "về có cùng định dạng với các file `golden_set_*.json`."
                )
                export = [{"category": f"Từ log: {row['tầng lỗi đầu tiên']}", "question": row["câu hỏi"],
                           "evidence": row["evidence"], "reference_answer": "",
                           "why": f"trace {row['trace_id']}: {row['chi tiết']}"}
                          for _, row in failed.iterrows()]
                st.download_button("Tải các câu lỗi (.json)", json.dumps(export, ensure_ascii=False, indent=1),
                                   file_name="golden_set_from_logs.json", mime="application/json")

    # ---------- ③ Log lúc ingest ----------
    with tab_ingest:
        st.markdown(
            "Lỗi không chỉ xảy ra lúc hỏi. Nhiều lỗi xảy ra từ lúc **nạp tài liệu**, và nếu loader im lặng "
            "thì về sau bạn chỉ thấy triệu chứng FP1: \"tài liệu không có câu trả lời\", trong khi thật ra "
            "file có tồn tại nhưng chưa bao giờ được nạp."
        )
        left, right = st.columns(2)
        with left:
            st.markdown("**Trước: bỏ qua trong im lặng**")
            st.code(LOADER_BEFORE, language="python")
        with right:
            st.markdown("**Sau: mọi quyết định đều có log**")
            st.code(LOADER_AFTER, language="python")

        rows, ingest_trace = scan_ingest()
        out = ingest_trace["spans"][0]["outputs"]
        a, b, c, d = st.columns(4)
        a.metric("File trong data/", out["files"])
        b.metric("INFO (nạp bình thường)", out["INFO"])
        c.metric("WARNING", out["WARNING"])
        d.metric("ERROR", out["ERROR"])
        level = st.multiselect("Lọc theo mức log", ["INFO", "WARNING", "ERROR"], default=["WARNING", "ERROR"])
        shown = [r for r in rows if r["mức"] in level]
        if shown:
            st.dataframe(shown, hide_index=True, width="stretch")
        else:
            st.caption("Không có dòng nào ở mức đã chọn.")
        st.caption("Ở dữ liệu hiện tại, các file `.DS_Store` của macOS bị bỏ qua, điều này vô hại. Nhưng nếu "
                   "bạn thả một file PDF hay ảnh vào `data/`, nó cũng bị bỏ qua y như vậy, và không có log thì "
                   "không ai biết. Cách xử lý từng loại file nằm ở trang 09.")

    # ---------- ④ Lịch sử trace ----------
    with tab_history:
        traces = [t for t in rag_trace.load_traces() if t["name"] == "rag_query"]
        st.markdown(
            f"File `logs/traces.jsonl` đang có **{len(traces)} trace câu hỏi** (tính 500 dòng mới nhất). "
            "Mỗi lần bạn bấm chạy ở tab ① hoặc ②, file có thêm dòng mới."
        )
        if not traces:
            st.info("Chưa có trace nào. Chạy thử ở tab ① hoặc ② trước.")
        else:
            table = pd.DataFrame([{
                "thời điểm": t["time"], "trace_id": t["trace_id"], "chế độ": t["attributes"].get("mode"),
                "câu hỏi": t["question"], "trạng thái": t["status"],
                "chẩn đoán": t.get("diagnosis", {}).get("verdict", ""),
                "rerank": t["attributes"].get("reranker") or "không", "k": t["attributes"].get("k"),
                "tổng ms": t["total_ms"],
            } for t in traces])
            only_bad = st.checkbox("Chỉ hiện trace có lỗi hoặc chẩn đoán xấu")
            if only_bad:
                table = table[(table["trạng thái"] == "error") |
                              (~table["chẩn đoán"].isin(["Không lỗi", "Không lỗi tới context"]))]
            st.dataframe(table, hide_index=True, width="stretch")

            st.markdown("##### Latency theo từng span")
            st.caption("p50 là thời gian mà một nửa số lần chạy nhanh hơn. p95 là thời gian mà 95% số lần chạy "
                       "nhanh hơn, nó cho thấy những lần chạy chậm bất thường mà con số trung bình che mất.")
            spans = pd.DataFrame([{"span": s["name"], "ms": s.get("duration_ms", 0)}
                                  for t in traces for s in t["spans"]])
            stats = (spans.groupby("span")["ms"].quantile([0.5, 0.95]).unstack()
                     .rename(columns={0.5: "p50", 0.95: "p95"}).reset_index()
                     .melt(id_vars="span", var_name="mức", value_name="ms"))
            chart = alt.Chart(stats).mark_bar().encode(
                y=alt.Y("span:N", title=None, sort="-x"),
                x=alt.X("ms:Q", title="mili giây"),
                yOffset="mức:N",
                color=alt.Color("mức:N", scale=alt.Scale(range=["#5b8def", "#f28e2b"])),
                tooltip=["span", "mức", alt.Tooltip("ms:Q", format=".1f")],
            )
            st.altair_chart(chart, width="stretch")

            picked = st.selectbox("Xem lại một trace", [t["trace_id"] for t in traces],
                                  format_func=lambda tid: next(f"{t['time']} · {t['question'][:70]}"
                                                               for t in traces if t["trace_id"] == tid))
            with st.container(border=True):
                show_trace(next(t for t in traces if t["trace_id"] == picked), key="history")

        if st.button("🗑️ Xoá toàn bộ file log"):
            rag_trace.clear_traces()
            st.session_state.pop("trace_run", None)
            st.session_state.pop("trace_batch", None)
            st.success("Đã xoá logs/traces.jsonl.")

    # ---------- ⑤ Best practice ----------
    with tab_best:
        show_best_practices()


def show_best_practices():
    st.markdown("##### 1. Ghi gì ở mỗi tầng")
    st.dataframe([
        {"tầng": "Ingest", "nên ghi": "file đã nạp / bỏ qua / lỗi kèm lý do, parser đã dùng, số ký tự, hash file",
         "dùng để": "phát hiện FP1 do file chưa bao giờ được nạp"},
        {"tầng": "Query", "nên ghi": "câu hỏi (đã che PII), câu hỏi sau khi rewrite, user/tenant id",
         "dùng để": "tái hiện lỗi, gom câu hỏi hay gặp để làm cache"},
        {"tầng": "Retrieve", "nên ghi": "chunk_id + điểm ở BM25, vector, RRF; số ứng viên; filter đã áp",
         "dùng để": "phát hiện FP2, so sánh hai phương pháp tìm"},
        {"tầng": "Rerank", "nên ghi": "chunk_id + điểm trước và sau rerank, tên model", "dùng để": "xem rerank giúp hay hại"},
        {"tầng": "Context", "nên ghi": "chunk thật sự vào prompt, chunk bị cắt, số token", "dùng để": "phát hiện FP3"},
        {"tầng": "Generate", "nên ghi": "model, token vào/ra, latency, câu trả lời, citations, lỗi API",
         "dùng để": "phát hiện FP4–FP7, tính chi phí"},
        {"tầng": "Feedback", "nên ghi": "👍/👎 và ghi chú của người dùng, gắn vào trace_id",
         "dùng để": "tìm câu lỗi mà golden set chưa có"},
    ], hide_index=True, width="stretch")
    st.markdown(
        "Ngoài ra, trace nào cũng cần **version**: version của index (dữ liệu nào, chunk kiểu gì), embedding "
        "model, prompt, LLM. Thiếu version thì khi chất lượng tụt, bạn không biết là do dữ liệu đổi hay do "
        "ai đó vừa sửa prompt."
    )

    st.markdown("##### 2. Không ghi gì, và che những gì")
    st.markdown(
        "- **Không ghi API key, token, mật khẩu.** Lỗi gọi API hay in kèm header, nên lọc trước khi ghi.\n"
        "- **Che thông tin cá nhân (PII)** trong câu hỏi và câu trả lời. File log thường được nhiều người đọc "
        "hơn dữ liệu gốc, và hay bị chép sang công cụ khác.\n"
        "- **Không ghi cả nội dung chunk** nếu tài liệu có phân quyền. Ghi `chunk_id` là đủ để tra lại, mà "
        "người đọc log không xem được tài liệu họ không có quyền xem.\n"
        "- **Đặt thời hạn lưu** (ví dụ 30 ngày cho trace đầy đủ, lâu hơn cho số liệu tổng hợp)."
    )
    sample = st.text_input("Thử che PII", "Mình là An, email an.nguyen@example.com, sđt 0912 345 678, "
                                         "hỏi về định lý Bayes")
    st.code(mask_pii(sample), language=None)
    st.caption("Hàm `mask_pii` trong `rag_trace.py` chỉ dùng regex để minh hoạ. Hệ thống thật nên dùng thư viện "
               "chuyên dụng như Microsoft Presidio, vì regex bỏ sót tên người và địa chỉ.")

    st.markdown("##### 3. Mức log và lấy mẫu")
    st.markdown(
        "- `INFO`: mỗi span một dòng ngắn (tên, thời gian, trạng thái). Đây là những gì terminal đang in ra "
        "khi bạn chạy trang này.\n"
        "- `WARNING`: hệ thống vẫn chạy nhưng có gì đó không ổn: bỏ qua file, kết quả rỗng, context bị cắt.\n"
        "- `ERROR`: một tầng hỏng hẳn, ví dụ LLM timeout, vector DB không kết nối được.\n"
        "- Trace đầy đủ thì nặng. Khi lưu lượng lớn, bạn có thể lưu 100% trace lỗi và trace có 👎, còn trace "
        "bình thường chỉ lấy mẫu khoảng 5–10%."
    )

    st.markdown("##### 4. Vòng lặp: từ log về golden set")
    st.graphviz_chart("""
digraph { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef4fb", color="#7a9cc6",
          fontname="Helvetica", fontsize=11]; edge [color="#7a9cc6"];
  a [label="Người dùng hỏi"]; b [label="Ghi trace\\n+ feedback 👍/👎"]; c [label="Lọc trace lỗi\\n(tab ②, ④)"];
  d [label="Người xem lại,\\nghi bằng chứng đúng"]; e [label="Thêm vào\\ngolden set"];
  f [label="Chạy eval\\n(trang 06)"]; g [label="Sửa đúng tầng hỏng"];
  a -> b -> c -> d -> e -> f -> g; g -> a [style=dashed, label=" deploy "]; }
""")
    st.markdown(
        "Paper của Barnett và cộng sự có một kết luận đáng nhớ: chỉ kiểm chứng được hệ thống RAG khi nó đang "
        "chạy thật, vì không ai đoán trước được người dùng sẽ hỏi gì. Log chính là nguồn câu hỏi thật đó."
    )

    st.markdown("##### 5. Khi nào chuyển sang công cụ chuyên dụng")
    st.markdown(
        "File JSONL đủ dùng khi học và khi chỉ có một người dùng. Khi có nhiều người dùng, nhiều server, bạn "
        "cần chỗ lưu chung, giao diện tìm kiếm và dashboard. Các công cụ hay gặp:\n\n"
        "| Công cụ | Hợp với |\n|---|---|\n"
        "| **Langfuse** | Tự host được, không phụ thuộc framework, có sẵn phần chấm điểm và quản lý prompt |\n"
        "| **Arize Phoenix** | Chạy trên máy để debug, có sẵn các chỉ số RAG (context relevance, groundedness) |\n"
        "| **LangSmith** | Pipeline viết bằng LangChain / LangGraph như project này |\n"
        "| **MLflow Tracing** | Team đã dùng MLflow để quản lý model |\n\n"
        "Cả Langfuse và Phoenix đều nhận dữ liệu qua **OpenTelemetry**, chuẩn mở cho trace. Vì vậy, nếu viết "
        "trace theo OpenTelemetry, sau này đổi công cụ chỉ cần đổi chỗ gửi. Mỗi span trong `rag_trace.py` ứng "
        "với một span OpenTelemetry như đoạn code dưới đây (đoạn này chỉ để minh hoạ, app không chạy nó)."
    )
    st.code('''from opentelemetry import trace
tracer = trace.get_tracer("minirag")

with tracer.start_as_current_span("rag_query") as root:
    root.set_attribute("rag.k", 4)
    root.set_attribute("rag.embedding_model", "intfloat/multilingual-e5-small")

    with tracer.start_as_current_span("retrieve.bm25") as span:
        results = index.search_with_scores(question, k=20)
        span.set_attribute("retrieval.chunk_ids", [chunk_id(d) for d, _ in results])

    with tracer.start_as_current_span("generate") as span:
        answer = llm.invoke(prompt)
        span.set_attribute("llm.tokens_out", answer.usage_metadata["output_tokens"])
# Gửi tới Langfuse / Phoenix: cấu hình OTLP exporter trỏ tới địa chỉ của công cụ đó.''', language="python")
