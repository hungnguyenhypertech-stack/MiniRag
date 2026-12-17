"""
Giao diện web nhỏ cho bài hướng dẫn RAG, kèm nhật ký chi tiết của từng bước.

Chạy từ thư mục dự án (đã kích hoạt .venv):

    streamlit run app.py

Mỗi lần bạn bấm gì đó, Streamlit chạy lại cả file này từ trên xuống dưới.
Vì vậy các phần chậm (tải embedding model, build index) được bọc trong
@st.cache_resource: chúng chỉ chạy một lần, những lần sau dùng lại kết quả cũ.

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
"""

import time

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


# --- Menu thanh bên -------------------------------------------------------------
# Để thêm một bước sau này: viết hàm page_0X_... rồi thêm nó vào dict này.
PAGES = {
    "01 RAG tối giản": page_01_minimal_rag,
    "02 Chunking": page_02_chunking,
    "03 Hybrid search": page_03_hybrid,
    "04 Reranking": page_04_reranking,
    "05 Citations": page_05_citations,
    "06 Evaluation": page_06_evaluation,
    "07 Agentic RAG": page_07_agentic,
    "08 ⭐ Bonus: Logging và trace": page_08_logging,
    "09 ⭐ Bonus: Nhiều loại dữ liệu": page_09_data_types,
    "10 ⭐ Bonus: Thách thức RAG": page_10_challenges,
}

st.set_page_config(page_title="Học RAG", layout="wide")
# Khu Learn của app mới (web/) nhúng từng bài vào trang của nó bằng ?lesson=03&embed=true.
# Khi có ?lesson=..., trang đó tự có danh sách bài nên ở đây không vẽ menu chọn bài nữa.
_by_code = {name[:2]: name for name in PAGES}
_lesson = st.query_params.get("lesson")
if _lesson in _by_code:
    choice = _by_code[_lesson]
else:
    choice = st.sidebar.radio("Bước học", list(PAGES.keys()))
# Bảng thuật ngữ được vẽ SAU khi trang chạy xong, ở đây chứ không ở trong từng trang:
# nhiều trang dừng sớm bằng "return" khi chưa bấm nút, nhưng bảng vẫn phải hiện.
try:
    PAGES[choice]()
finally:
    show_glossary(choice[:2])  # "03 Hybrid search" -> "03"
