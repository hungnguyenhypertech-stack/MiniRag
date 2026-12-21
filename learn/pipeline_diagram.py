"""Sơ đồ pipeline RAG ở đầu mỗi trang (01 đến 07, và 11).

Mỗi trang gọi một dòng:   show_pipeline("03")
Sơ đồ vẽ toàn bộ pipeline, rồi tô màu theo những gì bước đó làm:

    MỚI         bước này thêm khối này vào pipeline       (xanh lá)
    THAY ĐỔI    khối đã có, bước này sửa cách nó chạy     (cam)
    GIỮ NGUYÊN  khối đã có, dùng lại như bước trước      (xám)
    KHÔNG CHẠY  chưa học tới, hoặc trang này bỏ qua       (nét đứt, mờ)

Muốn sửa nội dung một bước: chỉ cần sửa dict STEPS bên dưới.
Sơ đồ viết bằng DOT (ngôn ngữ của Graphviz). st.graphviz_chart vẽ ngay trên
trình duyệt, không cần cài thêm thư viện nào.
"""

import streamlit as st

# --- 1. Các khối của pipeline ----------------------------------------------------
# id: (tên hiển thị, mô tả ngắn mặc định)
STAGES = {
    "load":     ("LOAD", "đọc file trong data/"),
    "chunk":    ("CHUNK", "cắt thành chunk"),
    "embed":    ("EMBED", "chunk → vector"),
    "store":    ("STORE", "vector DB (Qdrant)"),
    "bm25":     ("BM25 index", "chỉ mục từ khoá"),
    "question": ("Câu hỏi", ""),
    "retrieve": ("RETRIEVE", "tìm top k chunk"),
    "rerank":   ("RERANK", "chấm lại top k"),
    "generate": ("GENERATE", "LLM trả lời"),
    "check":    ("CHECK", "kiểm tra trích dẫn"),
    "evaluate": ("EVALUATE", "chấm điểm golden set"),
    "agent":    ("AGENT", "LLM tự điều phối"),
    "extract":  ("EXTRACT", "LLM: chunk → entity, quan hệ"),
    "graph":    ("GRAPH", "networkx"),
}

# Hai khối của bài 11 chỉ được vẽ trên trang dùng chúng, để sơ đồ các trang 01–07 không rối thêm.
OPTIONAL_STAGES = {"extract", "graph"}

# Các mũi tên: (từ, tới, nhãn)
EDGES = [
    ("load", "chunk", ""),
    ("chunk", "embed", ""),
    ("embed", "store", ""),
    ("chunk", "bm25", ""),
    ("store", "retrieve", ""),
    ("bm25", "retrieve", ""),
    ("question", "retrieve", ""),
    ("retrieve", "rerank", ""),
    ("rerank", "generate", ""),
    ("generate", "check", ""),
    ("check", "evaluate", ""),
    ("chunk", "extract", ""),
    ("extract", "graph", ""),
    ("graph", "retrieve", ""),
]

# Vòng lặp của agent (bước 07): mũi tên hai chiều, nét đứt
AGENT_EDGES = [
    ("agent", "retrieve", "rewrite_query\ntìm lại"),
    ("agent", "generate", "grade, check_grounding\ngenerate lại"),
]

# --- 2. Mỗi bước thêm gì, sửa gì ---------------------------------------------------
# "new" / "changed" / "same". Khối nào không ghi = KHÔNG CHẠY ở trang đó.
# Có thể ghi đè mô tả ngắn: "chunk": ("changed", "A, B, C, D, E")
STEPS = {
    "01": {
        "nodes": {
            "load": "new", "chunk": "new", "embed": "new", "store": "new",
            "retrieve": ("new", "vector, top k"), "generate": "new",
        },
        "summary": "Dựng khung tối giản: load, chunk, embed, store, retrieve bằng vector, rồi LLM trả lời.",
    },
    "02": {
        "nodes": {
            "load": "same", "chunk": ("changed", "A fixed · B recursive\nC theo tiêu đề · D/E thêm ngữ cảnh\nF parent-child"),
            "embed": "same", "store": "same", "retrieve": ("same", "vector, top k"),
        },
        "summary": "Chỉ sửa khối CHUNK: so sánh nhiều cách cắt. Trang này không gọi LLM để trả lời.",
    },
    "03": {
        "nodes": {
            "load": "same", "chunk": "same", "embed": "same", "store": "same",
            "bm25": "new", "retrieve": ("changed", "hybrid: BM25 + vector\ngộp bằng RRF"),
        },
        "summary": "Thêm BM25 index và đổi RETRIEVE thành hybrid search. Vẫn chưa gọi LLM.",
    },
    "04": {
        "nodes": {
            "load": "same", "chunk": "same", "embed": "same", "store": "same",
            "bm25": "same", "retrieve": ("same", "hybrid, lấy ~20 ứng viên"),
            "rerank": ("new", "cross-encoder\ngiữ top k"),
        },
        "summary": "Chèn RERANK sau RETRIEVE: cross-encoder chấm lại ứng viên. Vẫn chưa gọi LLM.",
    },
    "05": {
        "nodes": {
            "load": "same", "chunk": "same", "embed": "same", "store": "same",
            "bm25": "same", "retrieve": ("same", "hybrid"), "rerank": "same",
            "generate": ("changed", "đánh số nguồn [n]\nLLM ghi [n] cuối câu"),
            "check": ("new", "code kiểm tra\ntừng trích dẫn"),
        },
        "summary": "Sửa GENERATE để trả lời kèm [n], và thêm CHECK để code kiểm tra lại từng trích dẫn.",
    },
    "06": {
        "nodes": {
            "load": "same", "chunk": "same", "embed": "same", "store": "same",
            "bm25": "same", "retrieve": ("same", "hybrid"), "rerank": "same",
            "generate": ("same", "kèm [n]"), "check": "same",
            "evaluate": ("new", "hit@k, MRR\nLLM-as-judge"),
        },
        "summary": "Pipeline giữ nguyên. Thêm EVALUATE ở cuối: chạy cả golden set và chấm điểm.",
    },
    "07": {
        "nodes": {
            "load": "same", "chunk": "same", "embed": "same", "store": "same",
            "bm25": "same", "retrieve": ("changed", "theo truy vấn\nagent viết lại"),
            "rerank": "same", "generate": ("changed", "chỉ dùng chunk đạt\ncó thể generate lại"),
            "check": "same", "evaluate": ("same", "so với bước 05"),
            "agent": ("new", "route · rewrite_query\ngrade · check_grounding"),
        },
        "summary": "Thêm AGENT (LangGraph): LLM quyết định có tìm không, chấm chunk, và quay lại "
                   "RETRIEVE hoặc GENERATE khi chưa đạt.",
    },
    "11": {
        "nodes": {
            "load": "same", "chunk": ("same", "C, 800/100"), "embed": "same", "store": "same", "bm25": "same",
            "extract": ("new", "LLM đọc từng chunk\n→ entity, quan hệ"),
            "graph": ("new", "networkx\ncộng đồng (Louvain)"),
            "retrieve": ("changed", "vector + BM25 + graph\ngộp bằng RRF"),
            "rerank": "same", "generate": "same",
        },
        "summary": "Thêm EXTRACT và GRAPH lúc index, rồi đổi RETRIEVE: graph search thành danh sách thứ ba, "
                   "gộp với vector và BM25 trước khi rerank. Lúc hỏi không gọi thêm LLM nào.",
    },
}

# --- 3. Màu cho từng trạng thái ------------------------------------------------------
STYLE = {
    #           màu nền,    màu viền,   kiểu viền
    "new":     ("#d3f9d8", "#2b8a3e", "filled,rounded,bold"),
    "changed": ("#ffe8cc", "#e8590c", "filled,rounded,bold"),
    "same":    ("#f1f3f5", "#868e96", "filled,rounded"),
    "off":     ("#ffffff", "#ced4da", "dashed,rounded"),
}
LEGEND = ("🟩 **Mới** ở bước này · 🟧 **Thay đổi** · ⬜ **Giữ nguyên** · "
          "┄ nét đứt: chưa học tới hoặc trang này không chạy")


def pipeline_dot(step: str) -> str:
    """Trả về sơ đồ pipeline của một bước, dạng DOT."""
    marks = STEPS[step]["nodes"]
    lines = [
        "digraph pipeline {",
        '  rankdir=LR; nodesep=0.25; ranksep=0.35;',
        '  node [shape=box, fontname="Helvetica", fontsize=11, margin="0.12,0.06"];',
        '  edge [color="#868e96", arrowsize=0.7, fontname="Helvetica", fontsize=9];',
    ]

    def node(sid: str) -> str:
        title, note = STAGES[sid]
        mark = marks.get(sid, "off")
        if isinstance(mark, tuple):          # ("changed", "mô tả riêng")
            mark, note = mark
        fill, border, style = STYLE[mark]
        font = "#adb5bd" if mark == "off" else "#212529"
        if sid == "question":                # câu hỏi luôn có, vẽ hình bầu dục
            return f'  question [label="Câu hỏi", shape=ellipse, style=filled, fillcolor="#e7f5ff", color="#1c7ed6"];'
        label = f"<<b>{title}</b>" + (f"<br/><font point-size='9'>{note.replace(chr(10), '<br/>')}</font>" if note else "") + ">"
        return f'  {sid} [label={label}, style="{style}", fillcolor="{fill}", color="{border}", fontcolor="{font}"];'

    # Hàng trên: indexing (chạy một lần). Hàng dưới: truy vấn (mỗi câu hỏi).
    lines.append('  subgraph cluster_index { label="Indexing (chạy một lần)"; fontsize=10; fontcolor="#868e96"; color="#dee2e6"; style=rounded;')
    for sid in ["load", "chunk", "embed", "store", "bm25", "extract", "graph"]:
        if sid in OPTIONAL_STAGES and sid not in marks:
            continue
        lines.append("  " + node(sid))
    lines.append("  }")
    lines.append('  subgraph cluster_query { label="Truy vấn (mỗi câu hỏi)"; fontsize=10; fontcolor="#868e96"; color="#dee2e6"; style=rounded;')
    for sid in ["question", "retrieve", "rerank", "generate", "check", "evaluate", "agent"]:
        lines.append("  " + node(sid))
    lines.append("  }")

    def on(sid: str) -> bool:
        return sid == "question" or sid in marks

    for a, b, label in EDGES:
        if (a in OPTIONAL_STAGES and a not in marks) or (b in OPTIONAL_STAGES and b not in marks):
            continue
        # Mũi tên nối với khối không chạy thì vẽ mờ
        color = "#868e96" if on(a) and on(b) else "#e9ecef"
        lines.append(f'  {a} -> {b} [label="{label}", color="{color}"];')
    if on("generate") and not on("rerank"):
        # Bước 01 chưa có RERANK: RETRIEVE đưa thẳng chunk cho GENERATE
        lines.append('  retrieve -> generate [color="#868e96", constraint=false];')
    agent_on = marks.get("agent") is not None
    for a, b, label in AGENT_EDGES:
        color = "#2b8a3e" if agent_on else "#dee2e6"
        lines.append(f'  {a} -> {b} [dir=both, style=dashed, color="{color}", '
                     f'fontcolor="{color}", label="{label if agent_on else ""}", constraint=false];')
    lines.append("}")
    return "\n".join(lines)


def show_pipeline(step: str) -> None:
    """Vẽ sơ đồ pipeline + chú thích màu + tóm tắt bước này thêm/sửa gì."""
    st.markdown("**Vị trí trong pipeline.** " + STEPS[step]["summary"])
    st.graphviz_chart(pipeline_dot(step))
    st.caption(LEGEND)
