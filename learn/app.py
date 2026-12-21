"""
Giao diện web nhỏ cho bài hướng dẫn RAG, kèm nhật ký chi tiết của từng bước.

Chạy từ thư mục dự án (đã kích hoạt .venv):

    streamlit run app.py

Mỗi lần bạn bấm gì đó, Streamlit chạy lại cả file này từ trên xuống dưới.
Vì vậy các phần chậm (tải embedding model, build index) được bọc trong
@st.cache_resource: chúng chỉ chạy một lần, những lần sau dùng lại kết quả cũ.

Chạy từ thư mục gốc của project:

    ./start_learn.sh            (hoặc: cd learn && streamlit run app.py)

Các trang (chọn ở thanh bên):
  01 RAG tối giản   -> file này
  02 Chunking       -> app_02_chunking.py
  03 Hybrid search  -> app_03_hybrid.py
  04 Reranking      -> app_04_reranking.py
  05 Citations      -> app_05_citations.py
  06 Evaluation     -> app_06_evaluation.py
  07 Agentic RAG    -> app_07_agentic.py

Các trang bonus (học thêm, nằm ngoài lộ trình 01–07):
  08 Logging và trace         -> app_08_logging.py (+ rag_trace.py)
  09 Nhiều loại dữ liệu       -> app_09_data_types.py
  10 Thách thức khi làm RAG   -> app_10_challenges.py
  11 GraphRAG                 -> app_11_graphrag.py (+ 11_graphrag.py, docs/GRAPHRAG_GUIDE_vi.md)
"""

import time

import _root  # noqa: F401  (puts the project folder on sys.path, for minirag/)
import streamlit as st

import rag_lib
from pipeline_diagram import show_pipeline  # sơ đồ pipeline ở đầu trang
import vector_db  # vector DB Qdrant, xem vector_db.py
from ui_help import HELP, embedding_model_picker, show_glossary  # nội dung icon ? cạnh mỗi thiết lập, xem ui_help.py

# File bài học "01_minimal_rag.py" có bản sao dùng chung là minirag/basics.py. Giao diện dùng
# bản trong minirag (load_documents, chunk_documents, ...), giống API và eval_cli.
# tests/test_core_parity.py kiểm tra hai bản vẫn giống nhau.
from minirag import basics as step01

# Mỗi bước sau có file trang riêng, để file này không quá dài.
from app_02_chunking import page_02_chunking
from app_03_hybrid import page_03_hybrid
from app_04_reranking import page_04_reranking
from app_05_citations import page_05_citations
from app_06_evaluation import page_06_evaluation
from app_07_agentic import page_07_agentic
# Các trang bonus
from app_08_logging import page_08_logging
from app_09_data_types import page_09_data_types
from app_10_challenges import page_10_challenges
from app_11_graphrag import page_11_graphrag


# --- Các hàm hỗ trợ có cache -----------------------------------------------------
# @st.cache_resource ghi nhớ giá trị trả về. Lần gọi đầu thì chậm,
# các lần sau (cùng tham số) có kết quả ngay.

@st.cache_resource(show_spinner=False)
def cached_index(chunk_size: int, chunk_overlap: int, embedding_model: str):
    """Nạp, chia chunk và embed tài liệu một lần cho mỗi bộ thiết lập.
    Bấm "Tải lại dữ liệu" ở thanh bên để xoá cache này sau khi đổi data/.
    Trả về mọi thứ phần nhật ký cần hiển thị, kể cả thời gian của từng phần."""
    timings = {}

    t = time.perf_counter()
    docs = step01.load_documents()
    timings["load"] = time.perf_counter() - t

    t = time.perf_counter()
    # Thiết lập splitter giống step01.chunk_documents, nhưng dùng kích thước
    # lấy từ thanh bên để bạn tự thử nghiệm.
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(docs)
    timings["chunk"] = time.perf_counter() - t

    t = time.perf_counter()
    # Trước đây: step01.build_index() embed mọi chunk vào RAM mỗi lần app khởi động.
    # Bây giờ: vector nằm trong vector DB trên disk (vector_db.py). Cùng dữ liệu, cùng
    # thiết lập thì chỉ việc nạp lại; chỉ chunk mới hoặc đã sửa mới phải embed.
    embeddings = step01.get_embeddings(embedding_model)  # tải embedding model
    store = vector_db.get_or_build_store(chunks, embeddings, embedding_model,
                                         label=f"01 recursive | {chunk_size}/{chunk_overlap} | data/")
    timings["embed"] = time.perf_counter() - t

    return docs, chunks, store, timings


# --- Trang: 01 RAG tối giản -------------------------------------------------------

def page_01_minimal_rag():
    st.title("01 · RAG tối giản")
    # Mở đầu mỗi trang: định nghĩa kỹ thuật trước, rồi tới nội dung demo.
    st.markdown(
        "**Định nghĩa.** RAG (Retrieval-Augmented Generation) hiểu đơn giản là cho LLM đọc tài liệu "
        "của bạn trước khi trả lời. Khi có câu hỏi, hệ thống retrieve vài đoạn liên quan nhất rồi đưa "
        "vào prompt. LLM trả lời dựa trên các đoạn đó, không chỉ dựa vào những gì model đã học."
    )
    show_pipeline("01")  # bước này thêm/sửa gì trên pipeline
    st.markdown(
        "**Nội dung demo.** Trang này chạy một pipeline RAG tối giản, đủ 6 bước, trên các file trong "
        "`data/`.\n\n1. Chỉnh chunk, overlap, k, embedding model và LLM ở thanh bên.\n2. Chọn câu hỏi "
        "mẫu hoặc tự gõ, rồi bấm **Hỏi**.\n3. Mở từng ô nhật ký bên dưới để xem mỗi bước mất bao lâu, "
        "chunk nào được chọn và prompt gửi đi trông ra sao."
    )
    st.caption("load → chunk → embed → store → retrieve → generate")

    # Thiết lập ở thanh bên
    with st.sidebar:
        st.subheader("Thiết lập")
        chunk_size = st.number_input("Kích thước chunk (ký tự)", 100, 3000, 800, step=100,
                                     help=HELP["chunk_size"])
        chunk_overlap = st.number_input("Chunk overlap (số ký tự lặp lại giữa hai chunk liền nhau)",
                                        0, 1000, 100, step=50, help=HELP["overlap"])
        k = st.slider("Số chunk lấy về (k)", 1, 10, 4, help=HELP["k_01"])
        embedding_model = embedding_model_picker()
        # Đã thêm hoặc sửa file trong data/? Nút này xoá index đang cache,
        # câu hỏi tiếp theo sẽ load, chia chunk và embed lại từ đầu.
        if st.button("🔄 Tải lại dữ liệu", help=HELP["reload"]):
            cached_index.clear()
            st.success("Đã xoá cache. Câu hỏi tiếp theo sẽ build lại index.")
        st.subheader("LLM")
        # Giá trị mặc định lấy từ .env (LLM_PROVIDER, OLLAMA_MODEL, RAG_CLAUDE_MODEL).
        providers = ["ollama", "anthropic"]
        default = providers.index(step01.LLM_PROVIDER) if step01.LLM_PROVIDER in providers else 0
        provider = st.radio("Provider", providers, index=default,
                            help=HELP["provider"])
        if provider == "ollama":
            model = st.text_input("Model Ollama (xem `ollama list`)", step01.OLLAMA_MODEL,
                                  help=HELP["model_ollama"])
        else:
            model = st.text_input("Model Claude", step01.CLAUDE_MODEL, help=HELP["model_claude"])

    # Câu hỏi mẫu lấy từ golden_set_vi.json (những câu mà bài học trả lời được).
    # Câu cuối KHÔNG có trong bài học: RAG tốt thì phải trả lời là không biết.
    examples = [item["question"] for item in rag_lib.load_golden_set()]
    example = st.selectbox("Câu hỏi mẫu (từ bài học)", examples)
    # Khi chọn câu mẫu mới, Streamlit đặt lại ô này theo câu đó. Bạn vẫn có thể tự gõ.
    question = st.text_input("Câu hỏi của bạn", example)
    if not st.button("Hỏi", type="primary"):
        st.info("Gõ câu hỏi rồi bấm **Hỏi**, nhật ký của từng bước sẽ hiện ngay bên dưới.")
        return

    total_start = time.perf_counter()

    # ---------- Bước 1-4: nạp, chia chunk, embed, lưu ----------
    # Lần chạy đầu phải tải embedding model về, embed nhiều file cũng mất một lúc.
    # Sau đó index được cache cho tới khi bạn bấm Tải lại dữ liệu.
    with st.spinner("Đang build index (load, chia chunk, embed). Lần đầu có thể mất vài phút..."):
        docs, chunks, store, timings = cached_index(chunk_size, chunk_overlap, embedding_model)

    with st.expander(f"1 · LOAD: {len(docs)} tài liệu ({timings['load']*1000:.0f} ms)"):
        st.caption(f"Đọc từ {step01.DATA_DIR} và các thư mục con "
                   f"({', '.join(sorted(step01.SUPPORTED_TYPES))}). File HTML được chuyển thành text thường.")
        st.dataframe(
            [{"nguồn": d.metadata["source"], "số ký tự": len(d.page_content)} for d in docs],
            hide_index=True,
        )

    with st.expander(f"2 · CHUNK: {len(chunks)} chunk ({timings['chunk']*1000:.0f} ms)"):
        st.write(f"chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
        # Một bảng: mỗi chunk một dòng
        st.dataframe(
            [{"#": i, "nguồn": c.metadata["source"], "độ dài": len(c.page_content),
              "đoạn đầu": c.page_content[:80].replace("\n", " ")}
             for i, c in enumerate(chunks, start=1)],
            hide_index=True,
        )

    with st.expander(f"3+4 · EMBED và STORE ({timings['embed']:.2f} s): {vector_db.describe(store.info)}"):
        st.caption(f"Vector được lưu trong {vector_db.where()}. Khởi động lại app mà dữ liệu "
                   "và thiết lập chunk vẫn như cũ thì không phải embed lại.")
        # Embed lại chunk đầu tiên, chỉ để xem một vector trông ra sao.
        sample = store.embedding.embed_query(chunks[0].page_content)
        st.write(f"Model: `{embedding_model}`. Mỗi chunk trở thành một vector gồm "
                 f"**{len(sample)} con số**.")
        st.write("8 con số đầu tiên trong vector của chunk #1:")
        st.code(", ".join(f"{x:.4f}" for x in sample[:8]) + ", ...")

    # ---------- Bước 5: retrieve ----------
    t = time.perf_counter()
    # Giống step01.retrieve, nhưng "with_score" trả thêm điểm similarity của từng chunk.
    results = store.similarity_search_with_score(question, k=k)
    retrieve_ms = (time.perf_counter() - t) * 1000
    found = [doc for doc, score in results]  # chỉ giữ các chunk cho bước sau

    with st.expander(f"5 · RETRIEVE: top {k} chunk ({retrieve_ms:.0f} ms)", expanded=True):
        st.caption("Điểm là cosine similarity giữa câu hỏi và chunk. 1.0 nghĩa là hai bên giống hệt nhau "
                   "về nghĩa, điểm càng gần 1.0 thì càng sát.")
        for i, (doc, score) in enumerate(results, start=1):
            st.markdown(f"**{i}. {doc.metadata['source']}**, điểm `{score:.3f}`")
            st.text(doc.page_content)

    # ---------- Bước 6: generate ----------
    # Dựng prompt giống hệt step01.generate, để xem được trước khi gửi.
    context = "\n\n".join(f"[source: {c.metadata['source']}]\n{step01.escape_tags(c.page_content)}"
                          for c in found)
    human_message = f"<context>\n{context}\n</context>\n\nQuestion: {question}"

    with st.expander(f"6a · PROMPT gửi tới {provider} ({model})"):
        st.markdown("**System prompt**")
        st.text(step01.SYSTEM_PROMPT)
        st.markdown("**Tin nhắn của người dùng**")
        st.text(human_message)

    t = time.perf_counter()
    try:
        llm = step01.get_llm(provider, model)
        response = llm.invoke([("system", step01.SYSTEM_PROMPT), ("human", human_message)])
    except Exception as error:  # ví dụ: Ollama chưa chạy, sai tên model, API key không hợp lệ
        st.error(f"Gọi model {provider} '{model}' bị lỗi: {error}")
        if provider == "ollama":
            st.info("Check xem app Ollama đã chạy chưa, và tên model có đúng với một dòng "
                    "trong kết quả `ollama list` ở terminal không (ví dụ `gemma4`).")
        return
    generate_s = time.perf_counter() - t

    usage = response.usage_metadata or {}
    with st.expander(f"6b · GENERATE ({generate_s:.2f} s, "
                     f"{usage.get('input_tokens', '?')} token vào, "
                     f"{usage.get('output_tokens', '?')} token ra)"):
        st.json(response.response_metadata)

    # ---------- Kết quả ----------
    st.subheader("Câu trả lời")
    st.markdown(response.text)
    st.caption(f"Tổng thời gian cho câu hỏi này: {time.perf_counter() - total_start:.2f} s")


# --- Điều hướng --------------------------------------------------------------
# Menu bên trái chia ba nhóm: trang chủ, lộ trình chính (01 đến 07) và bonus (08 đến 10).
# Mỗi bài có đường dẫn riêng (ví dụ /hybrid-search), nút bài trước/bài sau ở cuối trang,
# và bảng thuật ngữ được vẽ SAU khi trang chạy xong: nhiều trang dừng sớm bằng "return"
# khi chưa bấm nút, nhưng bảng vẫn phải hiện.
LESSONS = [
    # (mã, tên, mô tả một dòng, hàm vẽ trang, icon, đường dẫn)
    ("01", "RAG tối giản", "Cả pipeline trong một file: nạp, chia chunk, embed, lưu, tìm, trả lời.",
     page_01_minimal_rag, ":material/looks_one:", "rag-toi-gian"),
    ("02", "Chunking", "So các cách chia chunk trên golden set, kể cả contextual và parent-child.",
     page_02_chunking, ":material/view_agenda:", "chunking"),
    ("03", "Hybrid search", "BM25 và vector search gộp bằng RRF, rồi làm việc đó ngay trong Qdrant.",
     page_03_hybrid, ":material/join_inner:", "hybrid-search"),
    ("04", "Reranking", "Tìm hai tầng: lấy ứng viên rộng rồi chấm lại bằng cross-encoder.",
     page_04_reranking, ":material/sort:", "reranking"),
    ("05", "Citations", "Câu trả lời có nguồn đánh số, và code kiểm tra từng trích dẫn.",
     page_05_citations, ":material/format_quote:", "citations"),
    ("06", "Evaluation", "Đo retrieval, dùng LLM làm judge, lưu và so các lần chạy.",
     page_06_evaluation, ":material/analytics:", "evaluation"),
    ("07", "Agentic RAG", "Graph LangGraph tự định tuyến, tìm, chấm nguồn và viết lại câu hỏi.",
     page_07_agentic, ":material/hub:", "agentic-rag"),
    ("08", "Logging và trace", "Ghi từng bước của pipeline để tìm bước làm mất bằng chứng.",
     page_08_logging, ":material/receipt_long:", "logging"),
    ("09", "Nhiều loại dữ liệu", "Nhận diện và đọc PDF, Word, Excel, ảnh, âm thanh, file zip.",
     page_09_data_types, ":material/folder_zip:", "data-types"),
    ("10", "Thách thức khi làm RAG", "Các điểm hay hỏng, cách chẩn đoán theo triệu chứng, checklist production.",
     page_10_challenges, ":material/warning:", "challenges"),
    ("11", "GraphRAG", "Graph khái niệm do LLM dựng, đi theo quan hệ để tìm chunk, tóm tắt theo cộng đồng.",
     page_11_graphrag, ":material/share:", "graphrag"),
]

STYLE = """
<style>
/* Học RAG: a few touches on top of the Streamlit theme in .streamlit/config.toml. */
.block-container {max-width: 1180px; padding-top: 2.2rem;}
h1 {letter-spacing: -0.03em; font-weight: 850 !important;}
h2, h3 {letter-spacing: -0.02em;}
[data-testid="stSidebarNav"] a {border-radius: 10px;}
[data-testid="stExpander"] details {border-radius: 14px;}
.lr-hero {padding: 28px 30px; border-radius: 24px; margin-bottom: 18px;
  background: radial-gradient(90% 120% at 0% 0%, rgba(106,87,242,.16), transparent 60%),
              radial-gradient(70% 120% at 100% 0%, rgba(31,184,154,.14), transparent 60%);
  border: 1px solid rgba(128,128,128,.18);}
.lr-hero h1 {margin: 0 0 6px 0; font-size: 2.3rem;}
.lr-hero p {margin: 0; opacity: .78; font-size: 1.02rem; line-height: 1.6;}
.lr-num {display: inline-block; font-weight: 900; font-size: 1.7rem; letter-spacing: -0.04em;
  background: linear-gradient(120deg,#7B61FF,#3D8BFF 55%,#1FB89A); -webkit-background-clip: text;
  background-clip: text; color: transparent;}
.lr-step {font-size: .8rem; font-weight: 700; opacity: .6; text-transform: uppercase; letter-spacing: .06em;}
</style>
"""


def home():
    st.markdown(
        '<div class="lr-hero"><h1>Học RAG từng bước</h1><p>Mười một bài, mỗi bài thêm một kỹ thuật vào pipeline: '
        "chunking, hybrid search, reranking, trích dẫn, đánh giá, agent, rồi tới graph. Bài nào cũng chạy thật trên "
        "các bài học toán và machine learning trong <code>data/</code>, và dùng chung lõi <code>minirag/</code> "
        "với app MiniRag.</p></div>", unsafe_allow_html=True)
    for group, codes in (("Lộ trình chính", [l for l in LESSONS if l[0] <= "07"]),
                         ("Bonus", [l for l in LESSONS if l[0] > "07"])):
        st.subheader(group)
        cols = st.columns(3)
        for n, (code, title, text, _, icon, _) in enumerate(codes):
            with cols[n % 3].container(border=True):
                st.markdown(f'<span class="lr-num">{code}</span>', unsafe_allow_html=True)
                st.markdown(f"**{title}**")
                st.caption(text)
                st.page_link(PAGES[code], label="Mở bài", icon=":material/arrow_forward:")


def lesson(code: str, draw):
    """Vẽ một bài, rồi nút bài trước/bài sau và bảng thuật ngữ."""
    def run():
        index = [l[0] for l in LESSONS].index(code)
        st.markdown(f'<div class="lr-step">Bài {index + 1} / {len(LESSONS)}</div>', unsafe_allow_html=True)
        try:
            draw()
        finally:
            st.divider()
            left, _, right = st.columns([1, 2, 1])
            if index > 0:
                prev = LESSONS[index - 1]
                left.page_link(PAGES[prev[0]], label=f"Bài {prev[0]}. {prev[1]}", icon=":material/arrow_back:")
            if index + 1 < len(LESSONS):
                nxt = LESSONS[index + 1]
                right.page_link(PAGES[nxt[0]], label=f"Bài {nxt[0]}. {nxt[1]}", icon=":material/arrow_forward:")
            show_glossary(code)
    return run


st.set_page_config(page_title="Học RAG", page_icon=":material/school:", layout="wide")
st.markdown(STYLE, unsafe_allow_html=True)
PAGES = {code: st.Page(lesson(code, draw), title=f"{code} · {title}", icon=icon, url_path=slug)
         for code, title, _, draw, icon, slug in LESSONS}
navigation = st.navigation({
    "": [st.Page(home, title="Trang chủ", icon=":material/home:", url_path="home", default=True)],
    "Lộ trình chính": [PAGES[c] for c in ("01", "02", "03", "04", "05", "06", "07")],
    "Bonus": [PAGES[c] for c in ("08", "09", "10", "11")],
})
navigation.run()
