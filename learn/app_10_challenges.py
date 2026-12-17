"""
Trang bonus "10 Thách thức khi làm RAG" của giao diện web.

Tổng hợp những khó khăn hay gặp khi đưa RAG từ demo lên hệ thống thật, và cách xử lý.
Nguồn chính:
  * Barnett và cộng sự, "Seven Failure Points When Engineering a Retrieval Augmented
    Generation System", CAIN 2024 (arXiv 2401.05856): 7 failure point và các bài học rút ra.
  * Các nghiên cứu phỏng vấn người làm RAG (arXiv 2506.20869, 2504.13587).
  * Bài viết kinh nghiệm của các nhóm làm RAG production (danh sách ở cuối trang).

Trang này không chạy model nào. Phần tương tác gồm: lọc thách thức theo nhóm, tự chẩn đoán
từ triệu chứng, và checklist trước khi lên production.
"""

import altair as alt
import pandas as pd
import streamlit as st


# --- 7 failure point trên pipeline ----------------------------------------------------

FP_DOT = """
digraph { rankdir=LR; nodesep=0.3; ranksep=0.45;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fillcolor="#eef4fb", color="#7a9cc6"];
  edge [color="#7a9cc6"];
  idx [label="Index\\n(nạp, chunk, embed)"]; q [label="Câu hỏi"]; r [label="Retrieve\\n+ rerank"];
  c [label="Ghép context\\n(consolidate)"]; g [label="Generate"]; a [label="Câu trả lời", shape=ellipse, fillcolor="#ffffff"];
  idx -> r; q -> r -> c -> g -> a;
  node [shape=note, fillcolor="#f8d7da", color="#e45756", fontsize=10];
  fp1 [label="FP1 Missing Content\\ntài liệu không có câu trả lời"];
  fp2 [label="FP2 Missed the Top Ranked\\nchunk đúng xếp dưới top k"];
  fp3 [label="FP3 Not in Context\\nchunk đúng bị loại khi ghép"];
  fp4 [label="FP4 Not Extracted\\ncó trong context, không lấy ra"];
  fp5 [label="FP5 Wrong Format\\nsai định dạng yêu cầu"];
  fp6 [label="FP6 Incorrect Specificity\\nquá chung / quá chi tiết"];
  fp7 [label="FP7 Incomplete\\nđúng nhưng thiếu ý"];
  edge [style=dashed, color="#e45756", arrowhead=none];
  idx -> fp1; r -> fp2; c -> fp3; g -> fp4; a -> fp5; a -> fp6; a -> fp7;
}
"""

# Các bài học trong phần 6 của paper (diễn đạt lại, không dịch nguyên văn).
LESSONS = [
    ("Context dài hơn cho câu trả lời chính xác hơn", "FP4",
     "Trong case study trợ giảng AI, context 8K cho kết quả tốt hơn 4K."),
    ("Semantic cache giảm chi phí và độ trễ", "FP1",
     "Nạp sẵn vào cache các câu hỏi hay gặp cùng câu trả lời đã duyệt."),
    ("Jailbreak có thể vượt qua RAG", "FP5–7",
     "Model đã fine-tune có thể mất phần huấn luyện an toàn, nên phải test model đó ngay trong hệ thống RAG."),
    ("Thêm metadata vào context giúp model đọc tốt hơn", "FP2, FP4",
     "Ghi tên file và số thứ tự chunk cạnh nội dung chunk."),
    ("Embedding model mã nguồn mở đủ tốt với văn bản ngắn", "FP2, FP4–7",
     "Không nhất thiết phải dùng model trả phí."),
    ("RAG cần hiệu chỉnh liên tục", "FP2–7",
     "Hệ thống nhận câu hỏi chưa ai lường trước, nên phải theo dõi liên tục."),
    ("Mọi tham số đều phải chỉnh", "FP1, FP2",
     "Chunk size, cách chunk, embedding, cách retrieve, cách ghép context, độ dài context, prompt."),
    ("Chỉ kiểm chứng được khi hệ thống chạy thật", "FP2–7",
     "Đánh giá offline cần bộ câu hỏi có đáp án, mà bộ đó lấy từ câu hỏi thật là tốt nhất."),
]


# --- Danh sách thách thức --------------------------------------------------------------
# effort / impact: ước lượng định tính (1 thấp, 3 cao) cho một project cỡ bài học này,
# chỉ để gợi ý thứ tự làm. Đây không phải số đo.

CHALLENGES = [
    {"id": "parse", "group": "Dữ liệu", "title": "Parse tài liệu kém: PDF, bảng, biểu đồ, bản scan",
     "symptom": "Chunk có chữ rác, bảng thành dãy số rời, file scan không có chữ nào.",
     "cause": "PDF lưu vị trí ký tự chứ không lưu đoạn văn; bảng và biểu đồ mất cấu trúc khi chuyển thành text.",
     "fixes": ["Dùng parser hiểu bố cục và bảng (Docling, Unstructured, pdfplumber)",
               "Kiểm tra số ký tự mỗi trang để phát hiện bản scan, rồi OCR",
               "Mở 20 chunk ngẫu nhiên ra đọc trước khi tối ưu bất cứ thứ gì khác"],
     "measure": "Tỉ lệ chunk đọc được khi lấy mẫu ngẫu nhiên; số file bị bỏ qua trong log ingest.",
     "pages": "09", "effort": 2, "impact": 3},
    {"id": "chunk", "group": "Dữ liệu", "title": "Không có chunk size nào hợp với mọi bộ tài liệu",
     "symptom": "Đổi bộ tài liệu là chất lượng tụt, dù pipeline không đổi.",
     "cause": "Tài liệu khác nhau có cấu trúc khác nhau: FAQ ngắn, hợp đồng dài, slide rời rạc.",
     "fixes": ["Chunk theo cấu trúc (tiêu đề, slide, lượt nói) thay vì theo số ký tự",
               "Đo nhiều cấu hình trên golden set của chính bộ tài liệu đó",
               "Thêm ngữ cảnh cho chunk (contextual retrieval)"],
     "measure": "Hit rate và MRR trên golden set, so giữa các cấu hình chunk.",
     "pages": "02", "effort": 1, "impact": 3},
    {"id": "stale", "group": "Dữ liệu", "title": "Tài liệu trùng, cũ, mâu thuẫn nhau",
     "symptom": "Hai chunk nói hai con số khác nhau; câu trả lời dựa trên quy định đã hết hiệu lực.",
     "cause": "Nhiều bản của cùng một tài liệu cùng nằm trong index; không có cơ chế index lại khi tài liệu đổi.",
     "fixes": ["Bỏ trùng bằng hash nội dung", "Gắn ngày hiệu lực vào metadata, ưu tiên bản mới khi retrieve",
               "Ingest tăng dần: chỉ index lại file có hash thay đổi, xoá chunk của file đã bị xoá"],
     "measure": "Số cặp chunk gần trùng nhau; tuổi trung bình của tài liệu được trích dẫn.",
     "pages": "09", "effort": 2, "impact": 2},
    {"id": "retrieval", "group": "Retrieval", "title": "Retrieval trượt chunk đúng (FP2)",
     "symptom": "Tài liệu có câu trả lời nhưng hệ thống nói không biết, hoặc trả lời từ chunk khác.",
     "cause": "Vector bỏ lỡ từ khoá hiếm, mã số, tên riêng; BM25 bỏ lỡ cách diễn đạt khác; k quá nhỏ.",
     "fixes": ["Hybrid search: BM25 + vector, gộp bằng RRF", "Rerank bằng cross-encoder trên 20–50 ứng viên",
               "Viết lại câu hỏi trước khi tìm", "Dùng embedding model hiểu tiếng Việt"],
     "measure": "Hit rate @k, MRR; trong trace: chunk đúng nằm ở hạng mấy ở mỗi tầng.",
     "pages": "03, 04, 07, 08", "effort": 1, "impact": 3},
    {"id": "multihop", "group": "Retrieval", "title": "Câu hỏi cần nhiều bước (multi-hop)",
     "symptom": "Câu hỏi kiểu \"cái nào lớn nhất, rồi thông số X của nó là gì\" luôn trả lời thiếu.",
     "cause": "Một lần tìm chỉ lấy được thông tin cho một ý; ý thứ hai phụ thuộc vào kết quả ý thứ nhất.",
     "fixes": ["Agentic RAG: để LLM tự quyết định tìm thêm", "Tách câu hỏi thành các câu con",
               "Luôn giới hạn số vòng lặp để không chạy mãi và tốn tiền"],
     "measure": "Golden set riêng cho câu nhiều bước; số lần tìm trung bình mỗi câu.",
     "pages": "07", "effort": 3, "impact": 2},
    {"id": "missing", "group": "Generation", "title": "Tài liệu không có câu trả lời nhưng model vẫn trả lời (FP1)",
     "symptom": "Hỏi chuyện ngoài phạm vi, model trả lời trơn tru bằng kiến thức của nó hoặc bịa ra.",
     "cause": "Prompt không cho phép từ chối; retrieval luôn trả về k chunk dù không chunk nào liên quan.",
     "fixes": ["Prompt nói rõ: không có trong nguồn thì trả lời là không biết",
               "Ngưỡng điểm rerank: dưới ngưỡng thì coi như không tìm thấy",
               "Kiểm tra grounding: từng câu trả lời phải có nguồn chứa ý đó"],
     "measure": "Tỉ lệ từ chối đúng trên các câu cố ý nằm ngoài tài liệu trong golden set.",
     "pages": "05, 06", "effort": 1, "impact": 3},
    {"id": "extract", "group": "Generation", "title": "Có trong context nhưng model không lấy ra, hoặc trả lời thiếu (FP4, FP7)",
     "symptom": "Trace cho thấy chunk đúng đã vào prompt, nhưng câu trả lời sai hoặc thiếu ý.",
     "cause": "Context nhiều nhiễu hoặc mâu thuẫn; câu hỏi có nhiều phần; model nhỏ.",
     "fixes": ["Giảm nhiễu: k nhỏ hơn sau khi đã rerank", "Ghi tên file và số chunk cạnh nội dung (bài học của Barnett)",
               "Tách câu hỏi nhiều phần thành nhiều câu", "Dùng model mạnh hơn cho bước sinh câu trả lời"],
     "measure": "LLM judge chấm độ đúng và độ đủ; tỉ lệ câu có chunk đúng trong context mà vẫn sai.",
     "pages": "05, 06, 08", "effort": 2, "impact": 2},
    {"id": "eval", "group": "Đánh giá", "title": "Đánh giá theo cảm tính",
     "symptom": "Sửa xong thấy \"có vẻ tốt hơn\", nhưng không biết có làm hỏng câu nào khác không.",
     "cause": "Không có bộ câu hỏi có đáp án; chạy thử một cấu hình mất quá lâu nên không ai muốn thử nhiều.",
     "fixes": ["Golden set nhỏ nhưng đủ loại câu, kể cả câu không có đáp án",
               "Tách số đo retrieval (hit rate, MRR) khỏi số đo câu trả lời (LLM judge)",
               "Chạy eval mỗi khi đổi prompt, model hoặc index",
               "Đưa câu lỗi từ log vào golden set"],
     "measure": "Có số đo trước và sau cho mọi thay đổi.",
     "pages": "06, 08", "effort": 2, "impact": 3},
    {"id": "acl", "group": "Bảo mật", "title": "Phân quyền tài liệu",
     "symptom": "Nhân viên hỏi và nhận được trích đoạn từ tài liệu lương của phòng khác.",
     "cause": "Lọc quyền sau khi đã retrieve, hoặc không lọc; LLM đã đọc thì có thể nhắc lại.",
     "fixes": ["Lưu danh sách quyền (ACL) vào metadata của từng chunk",
               "Lọc theo quyền ngay trong câu truy vấn vector DB, trước khi lấy top k",
               "Log chỉ ghi chunk_id, không ghi nội dung chunk"],
     "measure": "Test với tài khoản ít quyền: không câu trả lời nào trích tài liệu ngoài quyền.",
     "pages": "chưa có trong app", "effort": 2, "impact": 3},
    {"id": "inject", "group": "Bảo mật", "title": "Prompt injection qua tài liệu",
     "symptom": "Câu trả lời làm theo một câu lệnh lạ nằm trong tài liệu.",
     "cause": "Text trong tài liệu được đưa vào prompt; model không phân biệt được dữ liệu với lệnh.",
     "fixes": ["Bọc tài liệu trong thẻ, system prompt nói rõ đó chỉ là dữ liệu",
               "Bỏ nội dung ẩn khi parse (chữ trắng, display:none)",
               "Không cho pipeline RAG tự gọi tool có tác dụng phụ"],
     "measure": "Bộ test có tài liệu cài sẵn câu lệnh; đếm số lần model làm theo.",
     "pages": "05, 09", "effort": 1, "impact": 2},
    {"id": "cost", "group": "Vận hành", "title": "Chi phí và độ trễ",
     "symptom": "Mỗi câu trả lời mất 10 giây; hoá đơn API tăng theo số người dùng.",
     "cause": "Context dài, rerank trên quá nhiều ứng viên, agent lặp nhiều vòng, không có cache.",
     "fixes": ["Semantic cache cho câu hỏi hay gặp (bài học của Barnett)", "Prompt caching cho phần prompt cố định",
               "Model nhỏ cho bước phụ (grade, rewrite), model lớn cho bước trả lời",
               "Rate limit và hàng đợi khi tải cao", "Streaming để người dùng thấy chữ sớm"],
     "measure": "Latency p50/p95 theo từng span; chi phí mỗi câu hỏi.",
     "pages": "08", "effort": 2, "impact": 2},
    {"id": "drift", "group": "Vận hành", "title": "Lệch version, chất lượng tụt mà không biết vì sao",
     "symptom": "Tuần trước còn tốt, tuần này tệ hơn, không ai nhớ đã đổi gì.",
     "cause": "Thư viện, embedding model, prompt hoặc dữ liệu đổi mà không ghi lại; index cũ dùng với model mới.",
     "fixes": ["Pin version thư viện", "Ghi version của index, model, prompt vào mỗi trace",
               "Đổi embedding model thì embed lại toàn bộ", "Eval tự động trong CI"],
     "measure": "Mọi trace đều có version; biểu đồ chất lượng theo thời gian.",
     "pages": "06, 08", "effort": 1, "impact": 2},
]

SYMPTOMS = {
    "Tài liệu có câu trả lời nhưng hệ thống nói không biết": ["retrieval", "parse", "chunk", "extract"],
    "Hỏi chuyện ngoài tài liệu mà model vẫn trả lời": ["missing", "inject"],
    "Câu trả lời đúng một nửa, thiếu ý": ["extract", "multihop", "chunk"],
    "Câu hỏi so sánh hoặc nhiều bước luôn sai": ["multihop", "retrieval"],
    "Trả lời sai số liệu trong bảng": ["parse", "chunk"],
    "Câu trả lời dựa trên thông tin cũ": ["stale", "drift"],
    "Người dùng thấy tài liệu không thuộc quyền của họ": ["acl"],
    "Câu trả lời làm theo một câu lệnh lạ": ["inject"],
    "Chậm hoặc tốn tiền": ["cost"],
    "Chất lượng tụt sau một lần cập nhật": ["drift", "eval"],
    "Sửa một chỗ thì hỏng chỗ khác": ["eval"],
}

GROUP_COLORS = {"Dữ liệu": "#5b8def", "Retrieval": "#59a14f", "Generation": "#f28e2b", "Đánh giá": "#b07aa1",
                "Bảo mật": "#e45756", "Vận hành": "#76b7b2"}

DEBUG_DOT = """
digraph { rankdir=TB; nodesep=0.35; ranksep=0.3;
  node [fontname="Helvetica", fontsize=10];
  edge [fontname="Helvetica", fontsize=9, color="#7a9cc6"];
  start [label="Câu trả lời sai", shape=box, style="rounded,filled", fillcolor="#f8d7da", color="#e45756"];
  d1 [label="Tài liệu gốc\\ncó câu trả lời?", shape=diamond, style=filled, fillcolor="#eef4fb", color="#7a9cc6"];
  d2 [label="Có chunk nào\\nchứa trọn?", shape=diamond, style=filled, fillcolor="#eef4fb", color="#7a9cc6"];
  d3 [label="Chunk đúng trong\\nứng viên hybrid?", shape=diamond, style=filled, fillcolor="#eef4fb", color="#7a9cc6"];
  d4 [label="Trong top k\\nsau rerank?", shape=diamond, style=filled, fillcolor="#eef4fb", color="#7a9cc6"];
  d5 [label="Có trong\\nprompt?", shape=diamond, style=filled, fillcolor="#eef4fb", color="#7a9cc6"];
  node [shape=box, style="rounded,filled", fillcolor="#fff3cd", color="#c9a227"];
  f1 [label="FP1: bổ sung tài liệu,\\nhoặc dạy model nói \\"không biết\\"\\n(kiểm tra log ingest trước)"];
  f2 [label="Sửa chunking:\\noverlap, theo tiêu đề"];
  f3 [label="FP2: hybrid, viết lại câu hỏi,\\ntăng ứng viên, đổi embedding"];
  f4 [label="FP2: rerank tốt hơn, tăng k"];
  f5 [label="FP3: tăng giới hạn context,\\ngiảm k"];
  f6 [label="FP4–7: giảm nhiễu, sửa prompt,\\ntách câu hỏi, model mạnh hơn"];
  start -> d1;
  d1 -> f1 [label=" không "]; d1 -> d2 [label=" có "];
  d2 -> f2 [label=" không "]; d2 -> d3 [label=" có "];
  d3 -> f3 [label=" không "]; d3 -> d4 [label=" có "];
  d4 -> f4 [label=" không "]; d4 -> d5 [label=" có "];
  d5 -> f5 [label=" không "]; d5 -> f6 [label=" có "];
}
"""

CHECKLIST = {
    "Dữ liệu": ["Nhận diện loại file bằng nội dung, có quarantine cho file lạ",
                "Ingest tăng dần theo hash, xoá chunk của file đã bị xoá",
                "Đã mở và đọc mẫu chunk của mỗi loại file"],
    "Retrieval": ["Hybrid search + rerank", "Metadata filter (sản phẩm, ngôn ngữ, ngày, quyền)",
                  "Vector DB lưu trên disk, không embed lại mỗi lần khởi động"],
    "Generation": ["Prompt cho phép trả lời \"không biết\"", "Câu trả lời có citation và được kiểm tra lại",
                   "Tài liệu được bọc trong thẻ, chống prompt injection"],
    "Đánh giá": ["Golden set có cả câu không có đáp án", "Eval chạy tự động khi đổi prompt, model, index",
                 "Câu lỗi từ log được đưa vào golden set"],
    "Vận hành": ["Trace theo từng tầng, có version", "Che PII trong log, có thời hạn lưu",
                 "Theo dõi latency p95 và chi phí mỗi câu", "Có cache và rate limit"],
}

SOURCES = [
    ("Barnett et al., Seven Failure Points When Engineering a RAG System (CAIN 2024)",
     "https://arxiv.org/html/2401.05856v1"),
    ("Engineering RAG Systems for Real-World Applications (arXiv 2506.20869)", "https://arxiv.org/pdf/2506.20869"),
    ("RAG Without the Lag: Interactive Debugging for RAG Pipelines (arXiv 2504.13587)",
     "https://arxiv.org/pdf/2504.13587"),
    ("Deploying LLMs With Retrieval Augmented Generation (arXiv 2411.11895)", "https://arxiv.org/pdf/2411.11895"),
    ("Atolio: Enterprise RAG guide", "https://www.atolio.com/blog/enterprise-rag-guide"),
    ("Radency: RAG integration pitfalls",
     "https://www.radency.com/post/the-challenges-of-rag-in-production-and-ways-to-address-them"),
    ("DEV Community: Inside a production RAG system",
     "https://dev.to/seasia_infotech_899dc2c59/inside-a-production-rag-system-architecture-stack-and-lessons-learned-28h7"),
    ("Langfuse: RAG observability and evals", "https://langfuse.com/blog/2025-10-28-rag-observability-and-evals"),
    ("obot.ai: Multimodal RAG",
     "https://obot.ai/resources/learning-center/multimodal-retrieval-augmented-generation-retrieving-beyond-text/"),
]


# --- Hiển thị -----------------------------------------------------------------------

def challenge_card(c: dict):
    with st.container(border=True):
        st.markdown(f"**{c['title']}**  ·  <span style='color:{GROUP_COLORS[c['group']]}'>{c['group']}</span>",
                    unsafe_allow_html=True)
        left, right = st.columns([1, 1])
        with left:
            st.markdown(f"**Triệu chứng.** {c['symptom']}\n\n**Nguyên nhân.** {c['cause']}")
            st.caption(f"Đo bằng: {c['measure']}")
        with right:
            st.markdown("**Cách xử lý**\n" + "\n".join(f"- {fix}" for fix in c["fixes"]))
            st.caption(f"Trong app: trang {c['pages']}" if c["pages"][0].isdigit() else f"Trong app: {c['pages']}")


def short_title(c: dict) -> str:
    """Tên ngắn của thách thức: bỏ phần sau dấu hai chấm và phần trong ngoặc."""
    return c["title"].split(":")[0].split(" (")[0]


def priority_matrix():
    """Ma trận công sức × tác động. Ô góc trên bên trái (ít công, nhiều tác động) nên làm trước."""
    efforts = {1: "Ít công sức", 2: "Công sức vừa", 3: "Nhiều công sức"}
    impacts = {3: "Tác động cao", 2: "Tác động vừa"}
    header = st.columns([1, 3, 3, 3])
    for col, effort in zip(header[1:], efforts.values()):
        col.markdown(f"<div style='text-align:center'><b>{effort}</b></div>", unsafe_allow_html=True)
    for impact, impact_label in impacts.items():
        row = st.columns([1, 3, 3, 3])
        row[0].markdown(f"<div style='padding-top:1.2em'><b>{impact_label}</b></div>", unsafe_allow_html=True)
        for col, effort in zip(row[1:], efforts):
            items = [c for c in CHALLENGES if c["effort"] == effort and c["impact"] == impact]
            text = "<br>".join(f"<span style='color:{GROUP_COLORS[c['group']]}'>●</span> {short_title(c)}"
                               for c in items) or "<span style='opacity:.4'>(trống)</span>"
            first = impact == 3 and effort == 1
            style = ("background:rgba(89,161,79,.18); border:1px solid #59a14f;" if first
                     else "border:1px solid rgba(128,128,128,.35);")
            badge = "<div style='font-size:.8em; color:#59a14f; margin-bottom:.3em'><b>LÀM TRƯỚC</b></div>" if first else ""
            col.markdown(f"<div style='{style} border-radius:8px; padding:.6em .8em; min-height:7.5em; "
                         f"font-size:.92em'>{badge}{text}</div>", unsafe_allow_html=True)
    st.markdown(" ".join(f"<span style='color:{color}'>●</span> {group}" for group, color in GROUP_COLORS.items()),
                unsafe_allow_html=True)


# --- Trang -------------------------------------------------------------------------

def page_10_challenges():
    st.title("10 · Bonus · Thách thức khi làm RAG và cách xử lý")
    st.markdown(
        "**Bối cảnh.** Một demo RAG chạy được chỉ sau một buổi chiều. Đưa nó thành hệ thống mà người dùng tin "
        "được thì mất nhiều tháng. Trang này tổng hợp những khó khăn mà các nhóm làm RAG thật hay nhắc tới, và "
        "cách họ xử lý."
    )
    st.info(
        "**Nguồn tổng hợp.** Phần lớn lấy từ paper của Barnett và cộng sự (CAIN 2024), rút ra từ ba hệ thống RAG "
        "thật trong nghiên cứu, giáo dục và y sinh. Phần còn lại lấy từ các nghiên cứu phỏng vấn người làm RAG và "
        "bài viết kinh nghiệm của các nhóm. Lần tìm này không ra thread thảo luận nào trên Reddit. Bài viết của "
        "các công ty bán công cụ có thể thiên vị sản phẩm của họ. Danh sách nguồn nằm ở cuối trang."
    )

    tab_fp, tab_list, tab_diag, tab_debug, tab_lessons, tab_check = st.tabs(
        ["① 7 failure point", "② 12 thách thức", "③ Tự chẩn đoán", "④ Lần theo lỗi", "⑤ Bài học", "⑥ Checklist"])

    with tab_fp:
        st.markdown(
            "Barnett và cộng sự chỉ ra **7 điểm mà một hệ thống RAG có thể hỏng**. Mỗi điểm gắn với một tầng của "
            "pipeline. Biết lỗi thuộc điểm nào thì biết phải sửa tầng nào, thay vì sửa prompt cho mọi lỗi."
        )
        st.graphviz_chart(FP_DOT)
        st.dataframe([
            {"failure point": "FP1 Missing Content", "ví dụ với tài liệu của app này":
             "Hỏi giá vé máy bay; tài liệu chỉ có bài học toán, model vẫn đưa ra một con số."},
            {"failure point": "FP2 Missed the Top Ranked", "ví dụ với tài liệu của app này":
             "Hỏi \"Beta(2, 2)\"; chunk có phép tính đúng chỉ xếp hạng 6 khi chưa rerank (bộ câu hỏi trang 04)."},
            {"failure point": "FP3 Not in Context", "ví dụ với tài liệu của app này":
             "k = 8 nhưng giới hạn context chỉ chứa được 3 chunk; chunk đúng ở hạng 5 bị cắt."},
            {"failure point": "FP4 Not Extracted", "ví dụ với tài liệu của app này":
             "Chunk về MAP đã nằm trong prompt, nhưng model nhỏ trả lời \"tài liệu không có thông tin này\"."},
            {"failure point": "FP5 Wrong Format", "ví dụ với tài liệu của app này":
             "Người dùng xin bảng so sánh MLE và MAP, model trả về một đoạn văn."},
            {"failure point": "FP6 Incorrect Specificity", "ví dụ với tài liệu của app này":
             "Hỏi \"định lý Bayes dùng để làm gì\", model chép nguyên chứng minh dài hai trang."},
            {"failure point": "FP7 Incomplete", "ví dụ với tài liệu của app này":
             "Hỏi ba điểm khác nhau giữa MLE và MAP, model chỉ nêu một điểm dù context có đủ ba."},
        ], hide_index=True, width="stretch")
        st.caption("Các ví dụ do mình đặt theo tài liệu của app để dễ hình dung, không lấy từ paper. Trang 08 tự "
                   "chẩn đoán được FP1 đến FP4 từ trace.")

    with tab_list:
        st.markdown(
            "Mười hai thách thức hay gặp nhất, chia theo nhóm. Mỗi thẻ có triệu chứng để nhận ra, nguyên nhân, cách "
            "xử lý, cách đo xem đã sửa được chưa, và trang nào trong app có demo liên quan."
        )
        st.markdown("##### Nên xử lý cái nào trước")
        st.caption("Vị trí trong ma trận là ước lượng định tính của mình cho một project cỡ bài học này, chỉ để gợi ý "
                   "thứ tự làm. Đây không phải số đo. Với hệ thống của bạn, thứ tự nên dựa trên log: tầng nào làm "
                   "hỏng nhiều câu nhất thì sửa trước (tab ② của trang 08).")
        priority_matrix()
        groups = st.multiselect("Lọc theo nhóm", list(GROUP_COLORS), default=list(GROUP_COLORS))
        for c in CHALLENGES:
            if c["group"] in groups:
                challenge_card(c)

    with tab_diag:
        st.markdown("Chọn những triệu chứng bạn đang gặp. Trang sẽ xếp các thách thức theo số triệu chứng khớp.")
        picked = st.multiselect("Triệu chứng", list(SYMPTOMS),
                                default=["Tài liệu có câu trả lời nhưng hệ thống nói không biết"])
        if picked:
            score = {}
            for symptom in picked:
                for rank, cid in enumerate(SYMPTOMS[symptom]):
                    # Thách thức đứng đầu danh sách của một triệu chứng được cộng nhiều điểm hơn.
                    score[cid] = score.get(cid, 0) + (len(SYMPTOMS[symptom]) - rank)
            ranked = sorted(score, key=score.get, reverse=True)
            by_id = {c["id"]: c for c in CHALLENGES}
            chart_df = pd.DataFrame([{"thách thức": short_title(by_id[cid]),
                                      "điểm khớp": score[cid], "nhóm": by_id[cid]["group"]} for cid in ranked])
            st.altair_chart(alt.Chart(chart_df).mark_bar(cornerRadius=3).encode(
                x=alt.X("điểm khớp:Q", title="mức khớp với triệu chứng đã chọn"),
                y=alt.Y("thách thức:N", sort="-x", title=None),
                color=alt.Color("nhóm:N", scale=alt.Scale(domain=list(GROUP_COLORS),
                                                          range=list(GROUP_COLORS.values()))),
            ).properties(height=36 * len(chart_df) + 20), width="stretch")
            st.markdown("##### Nên xem trước")
            for cid in ranked[:3]:
                challenge_card(by_id[cid])
        else:
            st.info("Chọn ít nhất một triệu chứng.")

    with tab_debug:
        st.markdown(
            "Khi một câu trả lời sai, hãy kiểm tra **theo đúng thứ tự dữ liệu chảy qua pipeline**, bắt đầu từ tài "
            "liệu gốc. Lỗi ở tầng trước làm hỏng mọi tầng sau, nên sửa tầng sau trước là phí công. Ví dụ, sửa "
            "prompt không cứu được một chunk đã bị cắt đôi từ lúc chunking."
        )
        st.graphviz_chart(DEBUG_DOT)
        st.caption("Trang 08 chạy đúng chuỗi kiểm tra này một cách tự động, dựa trên trace của từng câu hỏi.")

    with tab_lessons:
        st.markdown(
            "Paper của Barnett và cộng sự kết thúc bằng các bài học rút ra từ ba case study. Dưới đây là phần diễn "
            "đạt lại ngắn gọn, kèm failure point mà mỗi bài học giúp xử lý."
        )
        st.dataframe([{"bài học": title, "liên quan": fp, "chi tiết": detail} for title, fp, detail in LESSONS],
                     hide_index=True, width="stretch")
        st.markdown(
            "**Hai kết luận chính của paper:**\n"
            "1. Chỉ kiểm chứng được một hệ thống RAG khi nó đang chạy thật.\n"
            "2. Độ ổn định của hệ thống được xây dần qua quá trình vận hành, không thể thiết kế xong ngay từ đầu.\n\n"
            "Hệ quả thực tế: hãy đưa một phiên bản đơn giản ra cho người dùng thật sớm, ghi log đầy đủ, rồi sửa "
            "dần theo dữ liệu từ log. Đừng cố tối ưu mọi tầng trước khi có câu hỏi thật."
        )

    with tab_check:
        st.markdown("Đánh dấu những gì hệ thống của bạn đã có. Biểu đồ cho biết nhóm nào còn thiếu nhiều nhất.")
        rows = []
        cols = st.columns(len(CHECKLIST))
        for col, (group, items) in zip(cols, CHECKLIST.items()):
            with col:
                st.markdown(f"**{group}**")
                done = sum(st.checkbox(item, key=f"chk10_{group}_{i}") for i, item in enumerate(items))
            rows.append({"nhóm": group, "đã có": done, "còn thiếu": len(items) - done})
        df = pd.DataFrame(rows).melt(id_vars="nhóm", var_name="trạng thái", value_name="số mục")
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("số mục:Q", stack="zero", title="số mục"),
            y=alt.Y("nhóm:N", sort=list(CHECKLIST), title=None),
            color=alt.Color("trạng thái:N", scale=alt.Scale(domain=["đã có", "còn thiếu"],
                                                           range=["#59a14f", "#e0e0e0"])),
        ).properties(height=200), width="stretch")
        total = sum(len(v) for v in CHECKLIST.values())
        have = sum(r["đã có"] for r in rows)
        st.progress(have / total, text=f"{have}/{total} mục")

    st.markdown("##### Nguồn")
    st.markdown("\n".join(f"- [{title}]({url})" for title, url in SOURCES))
