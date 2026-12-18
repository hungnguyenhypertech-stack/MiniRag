"""
Trang "02 Chunking" của giao diện web (app.py hiển thị nó trong menu thanh bên).

Cùng ý tưởng với 02_chunking.py chạy trong terminal, nhưng bạn tự bấm thử được:
  * chọn tài liệu nào và các chiến lược chunking nào để so sánh,
  * xem mỗi chiến lược cắt CÙNG MỘT tài liệu ra sao,
  * đặt câu hỏi và xem mỗi chiến lược retrieve được gì, đặt cạnh nhau,
  * chấm điểm từng chiến lược trên một golden set (hit rate và MRR):
    golden_set_vi.json cho các bài học tiếng Việt.

Các chiến lược A, B, C không gọi LLM. Chất lượng chunking đo được ngay ở bước
retrieve, nên vừa nhanh vừa không tốn phí.

Hai chiến lược D và E là "context-aware chunking" (Anthropic gọi là Contextual
Retrieval): trước khi embed, mình nhờ LLM (gemma4 trên Ollama) viết vài câu ngữ cảnh
rồi gắn vào đầu chunk. Phần ngữ cảnh này được lưu vào context_cache.json, nên chỉ
tốn thời gian ở lần tạo đầu tiên. Xem phần "Context-aware chunking" bên dưới.

Các hàm chia chunk nằm trong rag_lib.py (Phần 2), file này chỉ gọi chúng
rồi hiển thị kết quả.
"""

import time
from pathlib import Path

import streamlit as st

import rag_lib
from pipeline_diagram import show_pipeline  # sơ đồ pipeline ở đầu trang
from ui_help import HELP, embedding_model_picker, explain_retrieval_metrics, golden_warning  # nội dung icon ? cạnh mỗi thiết lập, xem ui_help.py
import vector_db  # vector DB Qdrant, xem vector_db.py

# minirag/basics.py (bản dùng chung của 01_minimal_rag.py) có sẵn hàm đọc thư mục data/
# (kể cả các bài học HTML) và phần thiết lập embedding model. File này dùng lại cả hai, giống app.py.
from minirag import basics as step01


# Phần không có giao diện đã chuyển vào package minirag/ (lõi dùng chung với API và eval_cli).
from minirag.chunking import (  # noqa: F401  (các trang khác import lại từ file này)
    STRATEGIES,
    DEFAULT_STRATEGIES,
    make_chunks,
    DOC,
    CHUNK,
    CONTEXT_CACHE,
    CONTEXT_MODEL,
    CONTEXT_NUM_CTX,
    CHUNK_PROMPT,
    DOC_PROMPT,
    cache_key,
    load_context_cache,
    save_context_cache,
    context_jobs,
    add_context,
    context_llm,
    ask_llm,
    ALL,
    TOP,
    FOLDER,
    scope_options,
    filter_docs,
)
from minirag.evaluation.metrics import (  # noqa: F401  (các trang khác import lại từ file này)
    category_mrr,
)
from minirag.retrieval.pipeline import (  # noqa: F401  (các trang khác import lại từ file này)
    search_units,
    first_rank_containing,
)


# --- Context-aware chunking (D và E) -------------------------------------------
# Ý tưởng: một chunk đứng một mình thường thiếu ngữ cảnh. Ví dụ chunk
#   "Với Beta(2, 2), sau 7 lần ngửa và 3 lần sấp, ta có ..."
# không nói rằng đây là bài Bayes, phần ước lượng MAP. Nếu gắn thêm một câu như
#   "Đoạn này thuộc bài Phương pháp Bayes, minh hoạ cách tính MAP với prior Beta."
# thì cả embedding model lẫn BM25 đều dễ tìm thấy chunk hơn.
#
# Cái giá phải trả: gọi LLM trước khi embed. Vì vậy phần này được tách làm hai bước:
#   1. generate_contexts(): gọi LLM, lưu kết quả vào context_cache.json (chậm, chạy một lần).
#   2. add_context(): chỉ ĐỌC file cache và gắn ngữ cảnh vào chunk (nhanh).
# Chunk nào chưa có ngữ cảnh trong cache thì giữ nguyên như chunk của C.
# Nhờ vậy các trang 03–07 cũng chọn được D và E mà không phải gọi LLM.


# --- Các hàm hỗ trợ có cache (phần chậm chỉ chạy một lần, xem app.py) ----------

@st.cache_resource(show_spinner=False)
def cached_documents():
    """Đọc data/ một lần. Nút "Tải lại dữ liệu" ở thanh bên sẽ xoá cache này."""
    return step01.load_documents()


@st.cache_resource(show_spinner=False)
def cached_embeddings(model_name: str):
    """Tải embedding model một lần và dùng chung cho mọi chiến lược."""
    return step01.get_embeddings(model_name)


@st.cache_resource(show_spinner=False)
def cached_store(strategy: str, scope: str, size: int, overlap: int, fixed_size: int, model_name: str,
                 f_header: bool = rag_lib.PARENT_CHILD_HEADER):
    """Chia chunk rồi lấy vector store cho một chiến lược.

    Trước đây: embed mọi chunk vào InMemoryVectorStore (chỉ nằm trong RAM), nên tắt app
    hay bấm "Tải lại dữ liệu" là phải embed lại từ đầu.
    Bây giờ: vector được lưu trong vector DB Qdrant (vector_db.py).
    Chia chunk thì nhanh nên vẫn làm lại, rồi tính "dấu vân tay" của tập chunk:
      - đã có trên disk  -> mở ra dùng ngay, không embed gì cả,
      - chưa có           -> chỉ embed những chunk chưa từng được embed.
    @st.cache_resource vẫn giữ lại để các lần chạy lại trong cùng phiên khỏi chia chunk lại.
    Trả về (store, số giây). store.info cho biết store được nạp lại hay vừa build."""
    docs = filter_docs(cached_documents(), scope)
    chunks = make_chunks(strategy, docs, size, overlap, fixed_size, f_header)
    if strategy.startswith("F"):
        setting = f"{rag_lib.PARENT_SIZE}/{rag_lib.CHILD_SIZE}" + ("" if f_header else " không header")
    else:
        setting = fixed_size if strategy.startswith("A") else f"{size}/{overlap}"
    label = f"{strategy} | {setting} | {scope}"
    store = vector_db.get_or_build_store(chunks, cached_embeddings(model_name), model_name, label)
    return store, store.info["seconds"]


def vector_db_panel():
    """Ô nhỏ ở thanh bên: xem vector DB đang lưu gì, hoặc xoá sạch để embed lại từ đầu."""
    with st.expander("🗄️ Vector DB (Qdrant)"):
        rows = vector_db.list_collections()
        sets = [r for r in rows if r["loại"] == "tập chunk"]
        st.caption(f"{vector_db.where()} · {len(sets)} tập chunk đã lưu. "
                   "Mỗi tổ hợp (dữ liệu, chiến lược, kích thước, overlap, phạm vi, embedding model) "
                   "được lưu thành một collection riêng. Collection \"cache embedding\" giữ vector "
                   "của từng chunk để các tập chunk dùng chung.")
        if rows:
            st.dataframe(rows, hide_index=True)
        if st.button("Xoá toàn bộ vector DB", help="Lần chạy sau sẽ embed lại mọi chunk."):
            vector_db.reset()
            cached_store.clear()
            st.success("Đã xoá. Lần so sánh tiếp theo sẽ embed lại từ đầu.")


# --- Câu hỏi mẫu -----------------------------------------------------------------

NONE = "(không chấm điểm)"

# Bộ câu hỏi được soạn riêng để làm lộ ra điểm mạnh, điểm yếu của từng chiến lược.
# Mỗi câu có thêm "category" (thuộc nhóm thử nghiệm nào) và "why" (vì sao câu này
# phân biệt được các chiến lược). Mở file JSON ra đọc là hiểu từng câu nhắm vào đâu.
CHUNKING_SET_PATH = rag_lib.GOLDEN_DIR / "golden_set_chunking_vi.json"
CHUNKING_SET = "Câu hỏi phân biệt chiến lược chunking (golden_set_chunking_vi.json)"
GENERAL_SET = "Câu hỏi chung về bài học (golden_set_vi.json)"


def example_picker(extra: list[dict] | None = None, items: list[dict] | None = None) -> tuple[str, str]:
    """Một ô chọn câu hỏi mẫu lấy từ golden_set_vi.json (cộng thêm các câu trong
    "extra" nếu có), hoặc từ danh sách "items" nếu được truyền vào.
    Chọn một câu sẽ điền sẵn câu hỏi VÀ đoạn chữ mà câu trả lời
    phải chứa. Sau đó bạn vẫn có thể tự gõ câu hỏi của mình.
    Trả về (câu hỏi, đoạn chữ cần có)."""
    if items is None:
        # Bộ chung: chỉ lấy câu có đáp án (trang nào cần câu không có đáp án thì truyền qua "extra").
        examples = [item for item in rag_lib.load_golden_set() if item["evidence"]]
    else:
        # Bộ riêng của một trang: giữ mọi câu, kể cả câu cố ý không có đáp án.
        examples = list(items)
    examples += extra or []  # "or []" biến None thành danh sách rỗng
    # Câu nào có nhóm thì hiện tên nhóm phía trước, ví dụ "[1. Câu trả lời dài] Vì sao ...".
    labels = [f"[{item['category']}] {item['question']}" if "category" in item else item["question"]
              for item in examples]
    picked = st.selectbox("Câu hỏi mẫu (từ bài học)", range(len(examples)),
                          format_func=lambda i: labels[i],
                          help="Mỗi câu mẫu đi kèm đoạn chữ mà chunk đúng phải chứa.")
    if "why" in examples[picked]:
        st.caption(f"🎯 Câu này thử điều gì: {examples[picked]['why']}")
    # Khi "value" thay đổi (chọn câu mẫu mới), Streamlit đặt lại ô này theo giá trị đó.
    question = st.text_input("Câu hỏi của bạn", examples[picked]["question"])
    expected = st.text_input("Đoạn chữ mà chunk đúng phải chứa (không bắt buộc)",
                             examples[picked]["evidence"],
                             help="Dùng để xem mỗi phương pháp tìm ra câu trả lời ở hạng mấy. "
                                  "Nếu tự gõ câu hỏi, bạn chép vài chữ trong câu trả lời vào đây, "
                                  "hoặc để trống.")
    return question, expected


def page_question_picker(page: str, label: str, help_text: str,
                         general_extra: list[dict] | None = None) -> tuple[str, str]:
    """Cho chọn giữa bộ câu hỏi riêng của trang (rag_lib.PAGE_QUESTION_SETS[page]) và
    bộ câu hỏi chung (golden_set_vi.json), rồi hiện ô chọn câu mẫu như example_picker.
    Các trang 03–07 dùng hàm này; trang 02 có ô chọn riêng của nó."""
    question_set = st.radio("Bộ câu hỏi mẫu", [label, GENERAL_SET], horizontal=True, help=help_text)
    if question_set == label:
        return example_picker(items=rag_lib.load_golden_set(rag_lib.PAGE_QUESTION_SETS[page]))
    return example_picker(extra=general_extra)


# Kiểm tra sơ bộ: chunk có dừng ở giữa một câu không? Hàm này đã chuyển sang rag_lib (Phần 2)
# để bước ghép chunk lân cận (rag_lib.add_neighbours) dùng chung; tên cũ giữ lại cho các trang khác.
ends_mid_sentence = rag_lib.ends_mid_sentence


# --- Phần "Context-aware chunking" trên trang -------------------------------------

def context_section(name: str, docs, size: int, overlap: int, chunks) -> None:
    """Cho biết bao nhiêu chunk đã có ngữ cảnh, và có nút để tạo phần còn thiếu."""
    mode = DOC if name.startswith("D") else CHUNK
    cache = load_context_cache()
    jobs = context_jobs(docs, size, overlap, mode)
    missing = [job for job in jobs if job[0] not in cache]
    with_context = sum(1 for c in chunks if c.metadata.get("has_context"))

    with st.expander(f"2c · CONTEXT cho {name}: {with_context}/{len(chunks)} chunk đã có ngữ cảnh",
                     expanded=bool(missing)):
        unit = "tài liệu" if mode == DOC else "chunk"
        st.markdown(f"Model: `{CONTEXT_MODEL}` trên Ollama, `num_ctx={CONTEXT_NUM_CTX}`. "
                    f"Cần **{len(jobs)} lần gọi** (mỗi {unit} một lần), "
                    f"**{len(jobs) - len(missing)}** đã có trong `context_cache.json`.")

        # Ước lượng token: tiếng Việt khoảng 3 ký tự / token. Báo trước nếu bài quá dài.
        longest = max(len(d.page_content) for d in docs)
        if longest / 3 > CONTEXT_NUM_CTX * 0.9:
            st.warning(f"Tài liệu dài nhất có {longest:,} ký tự (khoảng {longest // 3:,} token), "
                       f"có thể vượt num_ctx={CONTEXT_NUM_CTX}. Khi đó Ollama tự cắt bớt mà không báo lỗi, "
                       "nên cần tăng `CONTEXT_NUM_CTX` trong .env.")

        # Ví dụ một chunk trước và sau khi gắn ngữ cảnh.
        sample = next((c for c in chunks if c.metadata.get("has_context")), None)
        if sample:
            st.caption("Ví dụ một chunk sau khi gắn ngữ cảnh (dòng đầu do LLM viết):")
            st.text(sample.page_content[:600])

        if not missing:
            st.success("Đủ ngữ cảnh rồi. Bấm **So sánh** bên dưới để xem có retrieve tốt hơn C không.")
            return

        # Ước lượng thời gian: mỗi lần gọi khoảng 3 giây (đọc chunk + viết ~60 token).
        # Lần gọi đầu tiên của mỗi tài liệu chậm hơn vì phải đọc cả bài.
        st.info(f"Còn **{len(missing)} lần gọi**, ước tính khoảng {max(1, len(missing) * 3 // 60)} phút "
                "(tuỳ máy). Kết quả được lưu sau mỗi lần gọi, nên dừng giữa chừng cũng không mất "
                "phần đã làm. Muốn thử nhanh thì chọn một thư mục chương ở ô \"Tài liệu\".")
        if not st.button(f"Tạo ngữ cảnh cho {name} ({len(missing)} lần gọi LLM)", key=f"gen_{mode}"):
            return

        generate_contexts(missing, cache)
        cached_store.clear()  # chunk D/E đã đổi; chỉ chunk vừa có ngữ cảnh mới phải embed
        st.rerun()  # vẽ lại trang để thống kê và các chunk dùng ngữ cảnh mới


def generate_contexts(jobs, cache: dict) -> None:
    """Gọi LLM cho từng việc còn thiếu, có thanh tiến độ, lưu cache sau mỗi lần gọi."""
    llm = context_llm()
    progress = st.progress(0.0, text="Đang gọi LLM...")
    log = st.empty()  # một ô chữ được ghi đè sau mỗi lần gọi
    start = time.perf_counter()
    for i, (key, prompt, chunk, doc) in enumerate(jobs, start=1):
        try:
            try:
                answer = ask_llm(llm, prompt)
            except Exception as error:
                if "thinking" not in str(error):
                    raise  # lỗi khác: chuyển xuống except bên ngoài
                # Model không có chế độ thinking nên không nhận reasoning=False: bỏ tuỳ chọn đó.
                llm = context_llm(thinking_off=False)
                answer = ask_llm(llm, prompt)
            if not answer:
                raise ValueError("model trả về câu trả lời rỗng")
            cache[key] = answer
        except Exception as error:  # Ollama chưa mở, sai tên model, ...
            st.error(f"Gọi Ollama model '{CONTEXT_MODEL}' bị lỗi: {error}. "
                     "Check xem app Ollama đã chạy chưa và `ollama list` có model này không. "
                     f"Đã lưu {i - 1} kết quả trước đó.")
            return
        save_context_cache(cache)
        seconds = time.perf_counter() - start
        left = (len(jobs) - i) * seconds / i  # thời gian còn lại = số việc còn lại x trung bình mỗi việc
        progress.progress(i / len(jobs),
                          text=f"{i}/{len(jobs)} · {seconds / i:.1f} s mỗi lần · còn khoảng {left / 60:.0f} phút")
        log.caption(f"{doc.metadata['source']} → {cache[key][:200]}")


# --- Trang ---------------------------------------------------------------------

def page_02_chunking():
    st.title("02 · Chunking")
    # Mở đầu mỗi trang: định nghĩa kỹ thuật trước, rồi tới nội dung demo.
    st.markdown(
        "**Định nghĩa.** Chunking hiểu đơn giản là cắt tài liệu dài thành các đoạn nhỏ (chunk) trước "
        "khi embed. Retrieve trả về chunk chứ không trả về cả tài liệu, nên cắt thế nào thì LLM đọc "
        "được thế ấy. Chunk bị cắt giữa câu hoặc tách khỏi tiêu đề của nó thì dễ mất ngữ cảnh."
    )
    show_pipeline("02")  # bước này thêm/sửa gì trên pipeline
    st.markdown(
        "**Nội dung demo.** Cắt cùng một bộ tài liệu theo nhiều chiến lược, so sánh các chunk, rồi "
        "xem mỗi chiến lược retrieve được gì. Trang này không cần LLM, trừ D và E.\n\n1. Chọn tài liệu, "
        "chiến lược, kích thước chunk và overlap ở thanh bên.\n2. Xem mục LOAD và CHUNK để biết mỗi "
        "chiến lược cắt ra bao nhiêu chunk, cắt ở đâu. Nếu chọn D hoặc E thì bấm tạo ngữ cảnh ở mục "
        "CONTEXT trước, kết quả được lưu lại cho lần sau.\n3. Ở phần **So sánh kết quả retrieve**, "
        "chọn câu hỏi rồi bấm **So sánh** để xem top k của từng chiến lược cạnh nhau."
    )

    all_docs = cached_documents()

    # ---------- Thiết lập ở thanh bên ----------
    with st.sidebar:
        st.subheader("Thiết lập")
        scope = st.selectbox("Tài liệu", scope_options(all_docs), index=1,
                             help=HELP["scope"])
        chosen = st.multiselect("Các chiến lược cần so sánh", list(STRATEGIES), default=DEFAULT_STRATEGIES,
                                help=HELP["strategies"])
        size = st.number_input("Kích thước chunk cho B, C, D, E (ký tự)", 100, 3000, 800, step=100,
                               help=HELP["chunk_size_02"])
        overlap = st.number_input("Chunk overlap cho B, C, D, E", 0, 1000, 100, step=50,
                                  help=HELP["overlap"])
        fixed_size = st.number_input("Kích thước chunk cho A (cố định)", 50, 3000, 300, step=50,
                                     help=HELP["fixed_size"])
        f_header = st.checkbox("F: chunk con có dòng [file | mục]", value=rag_lib.PARENT_CHILD_HEADER,
                               help="Ô này chỉ có tác dụng với chiến lược F. Chunk cha luôn giữ dòng "
                                    "tiêu đề này. Nếu bỏ chọn, chunk con chỉ còn phần chữ, và bạn so được "
                                    "hai cách với nhau (số đo nằm trong docs/labs/04-chunking.md).")
        k = st.slider("Số chunk lấy về (k)", 1, 10, 3, help=HELP["k_02"])
        model_name = embedding_model_picker()
        if st.button("🔄 Tải lại dữ liệu", help=HELP["reload"]):
            cached_documents.clear()
            cached_store.clear()
            st.success("Đã đọc lại data/. Chỉ chunk mới hoặc đã sửa mới phải embed.")
        vector_db_panel()

    if not chosen:
        st.warning("Chọn ít nhất một chiến lược ở thanh bên để bắt đầu.")
        return
    if overlap >= size:
        st.error("Overlap phải nhỏ hơn kích thước chunk.")
        return

    for name in chosen:
        st.markdown(f"- **{name}**: {STRATEGIES[name]}")

    # ---------- 1 · LOAD ----------
    docs = filter_docs(all_docs, scope)
    if not docs:
        st.warning("Không có tài liệu nào trong phạm vi này.")
        return
    with st.expander(f"1 · LOAD: {len(docs)} tài liệu, "
                     f"{sum(len(d.page_content) for d in docs):,} ký tự"):
        st.dataframe([{"nguồn": d.metadata["source"], "số ký tự": len(d.page_content)} for d in docs],
                     hide_index=True)

    # ---------- 2 · CHUNK (nhanh, chưa embed) ----------
    # Một dict: tên chiến lược -> danh sách chunk của nó.
    chunks_by_strategy = {}
    stats = []
    too_long = {}  # tên chiến lược -> số chunk dài hơn giới hạn token của embedding model
    token_error = ""  # lỗi khi đếm token (nếu có), hiện dưới bảng
    for name in chosen:
        start = time.perf_counter()
        chunks = make_chunks(name, docs, size, overlap, fixed_size, f_header)
        ms = (time.perf_counter() - start) * 1000
        chunks_by_strategy[name] = chunks
        lengths = [len(c.page_content) for c in chunks]
        cut = sum(ends_mid_sentence(c.page_content) for c in chunks)  # True được tính là 1
        row = {
            "chiến lược": name,
            "số chunk": len(chunks),
            "độ dài trung bình": sum(lengths) // len(lengths),
            "ngắn nhất": min(lengths),
            "dài nhất": max(lengths),
            "dừng giữa câu (ước lượng)": f"{100 * cut // len(chunks)} %",
            "thời gian": f"{ms:.0f} ms",
        }
        if rag_lib.is_parent_child(chunks):
            row["số chunk cha (F)"] = len(rag_lib.reading_order(chunks))
        # Đếm token bằng tokenizer của chính embedding model. Chunk dài hơn giới hạn
        # (512 token với multilingual-e5-small) bị cắt phần cuối khi embed mà không báo lỗi.
        try:
            counts, limit = rag_lib.embedding_token_counts([c.page_content for c in chunks], model_name)
            over = sum(n > limit for n in counts)
            too_long[name] = (over, limit)
            row["token dài nhất"] = max(counts)
            row[f"vượt {limit} token"] = f"{over} ({100 * over // len(chunks)} %)"
        except Exception as error:  # ví dụ: chưa tải được tokenizer khi không có mạng
            token_error = f"{type(error).__name__}: {error}"
        stats.append(row)

    with st.expander("2 · CHUNK: thống kê theo từng chiến lược", expanded=True):
        st.dataframe(stats, hide_index=True)
        st.caption("Càng nhiều chunk thì càng nhiều vector phải embed và tìm. Chunk dừng giữa câu "
                   "thường cắt đôi một thông tin, nên cả hai nửa đều không khớp với câu hỏi. "
                   "Chunk của C có thể dài hơn kích thước đã đặt vì có thêm dòng tiêu đề. "
                   "D và E còn dài hơn nữa vì có thêm dòng \"Ngữ cảnh: ...\". Với F, bảng đếm chunk "
                   "con, tức phần được embed. Chunk con nhỏ nên hay dừng giữa câu hơn, nhưng LLM chỉ nhận chunk cha.")
        over_names = [f"{name} ({over} chunk)" for name, (over, _) in too_long.items() if over]
        if over_names:
            limit = next(iter(too_long.values()))[1]
            st.warning(f"Embedding model `{model_name}` chỉ đọc {limit} token. Các chunk vượt giới hạn bị cắt "
                       "phần cuối khi embed mà không báo lỗi, nên phần đó không bao giờ được tìm thấy bằng "
                       f"vector: {', '.join(over_names)}. Giảm kích thước chunk để hết cảnh báo này.")
        elif too_long:
            st.caption(f"Đếm bằng tokenizer của `{model_name}`: không chunk nào vượt giới hạn token.")
        if token_error:
            st.caption(f"Không đếm được token bằng tokenizer của `{model_name}`: {token_error}")

    with st.expander("2b · Cùng một tài liệu, nhiều cách cắt"):
        sources = [d.metadata["source"] for d in docs]
        picked = st.selectbox("Tài liệu", sources)
        columns = st.columns(len(chosen))  # mỗi chiến lược một cột, đặt cạnh nhau
        for column, name in zip(columns, chosen):
            mine = [c for c in chunks_by_strategy[name] if c.metadata["source"] == picked]
            with column:
                st.markdown(f"**{name}**: {len(mine)} chunk")
                with st.container(height=600):  # hộp có thanh cuộn
                    for i, chunk in enumerate(mine, start=1):
                        flag = " ✂️ dừng giữa câu" if ends_mid_sentence(chunk.page_content) else ""
                        parent = (f" · con số {chunk.metadata['child'] + 1} của cha "
                                  f"`{chunk.metadata['parent_id']}`" if "parent_id" in chunk.metadata else "")
                        st.caption(f"#{i} · {len(chunk.page_content)} ký tự{flag}{parent}")
                        st.text(chunk.page_content)

    # ---------- 2c · CONTEXT bằng LLM (chỉ khi chọn D hoặc E) ----------
    for name in chosen:
        if name[0] in "DE":
            context_section(name, docs, size, overlap, chunks_by_strategy[name])

    # ---------- Câu hỏi ----------
    st.subheader("So sánh kết quả retrieve")
    question_set = st.radio("Bộ câu hỏi mẫu", [CHUNKING_SET, GENERAL_SET], horizontal=True,
                            help="Bộ \"phân biệt chiến lược\" chia câu hỏi thành 4 nhóm, mỗi nhóm "
                                 "nhắm vào một điểm yếu của một kiểu chunking.")
    if question_set == CHUNKING_SET:
        question, expected = example_picker(items=rag_lib.load_golden_set(CHUNKING_SET_PATH))
    else:
        question, expected = example_picker()
    golden_options = [CHUNKING_SET] + list(rag_lib.GOLDEN_SETS) + [NONE]
    golden_name = st.selectbox("Chấm điểm thêm mọi chiến lược trên một golden set", golden_options,
                               help="Bộ \"phân biệt chiến lược\" có thêm bảng điểm theo từng nhóm câu hỏi.")
    if not st.button("So sánh", type="primary"):
        st.info("Bấm **So sánh** để embed chunk của từng chiến lược và lấy "
                f"top {k} chunk cho câu hỏi của bạn. Lần đầu với mỗi thiết lập có thể mất một lúc.")
        return

    # ---------- 3 · EMBED và STORE ----------
    stores = {}
    embed_rows = []
    for name in chosen:
        with st.spinner(f"Đang lấy vector cho {len(chunks_by_strategy[name])} chunk của {name} "
                        "(chunk nào chưa có trong vector DB mới phải embed)..."):
            store, seconds = cached_store(name, scope, size, overlap, fixed_size, model_name, f_header)
        stores[name] = store
        embed_rows.append({"chiến lược": name, "số chunk": store.info["chunks"],
                           "vector DB": vector_db.describe(store.info),
                           "collection": store.info["collection"]})
    built = sum(1 for name in chosen if stores[name].info["status"] == "built")
    with st.expander(f"3 · EMBED và STORE: {len(chosen) - built} nạp từ vector DB, {built} xây mới",
                     expanded=built > 0):
        st.dataframe(embed_rows, hide_index=True)
        st.caption(f"Vector được lưu trong {vector_db.where()}. Lần sau, kể cả đã tắt app, nếu dữ liệu "
                   "và thiết lập chunking không đổi thì chỉ việc nạp lại, không phải embed nữa. "
                   "Số giây ở đây là của lần chạy này. Nếu bảng ghi \"nạp từ Qdrant\" thì "
                   "đó là thời gian mở collection.")

    # ---------- 4 · RETRIEVE ----------
    results_by_strategy = {}
    summary = []
    for name in chosen:
        start = time.perf_counter()
        # F: tìm chunk con rồi đổi sang chunk cha (search_units); chiến lược khác tìm như thường.
        results = search_units(stores[name], chunks_by_strategy[name], question, k)
        ms = (time.perf_counter() - start) * 1000
        results_by_strategy[name] = results
        row = {"chiến lược": name, "điểm cao nhất": f"{results[0][1]:.3f}" if results else "-",
               "thời gian": f"{ms:.0f} ms"}
        if expected:
            rank = first_rank_containing(results, expected)
            row[f"hạng của '{expected}'"] = str(rank) if rank else f"không có trong top {k}"
        summary.append(row)

    with st.expander(f"4 · RETRIEVE: top {k} của mỗi chiến lược", expanded=True):
        st.dataframe(summary, hide_index=True)
        st.caption("Điểm = cosine similarity giữa câu hỏi và chunk. "
                   "✅ đánh dấu chunk có chứa đoạn chữ cần có. Với F, cột này hiện chunk cha, "
                   "còn điểm là điểm của chunk con khớp nhất trong chunk cha đó.")
        columns = st.columns(len(chosen))
        for column, name in zip(columns, chosen):
            with column:
                st.markdown(f"**{name}**")
                for i, (doc, score) in enumerate(results_by_strategy[name], start=1):
                    found = expected and expected.lower() in doc.page_content.lower()
                    mark = "✅ " if found else ""
                    st.markdown(f"{mark}**{i}.** `{score:.3f}` · {doc.metadata['source']}")
                    st.text(doc.page_content)

    # ---------- 5 · SCORE trên golden set ----------
    if golden_name != NONE:
        golden_path = CHUNKING_SET_PATH if golden_name == CHUNKING_SET else rag_lib.GOLDEN_SETS[golden_name]
        golden = rag_lib.load_golden_set(golden_path)
        golden_warning(golden_path)
        # Các nhóm câu hỏi (chỉ bộ "phân biệt chiến lược" có), giữ nguyên thứ tự trong file.
        categories = list(dict.fromkeys(item["category"] for item in golden if "category" in item))
        rows = []
        category_rows = []
        with st.spinner(f"Đang chấm điểm trên {golden_path.name}..."):
            for name in chosen:
                store = stores[name]
                # evaluate_retrieval cần một hàm (question, k) -> các chunk.
                # "store=store" gắn chặt store của CHÍNH chiến lược này vào trong lambda.
                # Với F, đoạn chữ cần có được tìm trong chunk cha, tức phần LLM thật sự đọc.
                search = lambda q, kk, store=store, chunks=chunks_by_strategy[name]: [
                    doc for doc, _ in search_units(store, chunks, q, kk)]
                metrics = rag_lib.evaluate_retrieval(search, golden, k=k)
                rows.append({"chiến lược": name,
                             f"hit rate @{k}": f"{metrics['hit_rate']:.2f}",
                             "MRR": f"{metrics['mrr']:.2f}",
                             "câu hỏi bị trượt": "; ".join(metrics["misses"]) or "không có"})
                # Chấm riêng từng nhóm: mỗi ô là MRR của chiến lược này trên nhóm câu hỏi đó.
                row = {"chiến lược": name}
                for category in categories:
                    subset = [item for item in golden if item.get("category") == category]
                    row[category] = round(rag_lib.evaluate_retrieval(search, subset, k=k)["mrr"], 2)
                category_rows.append(row)
        answerable = sum(1 for item in golden if item["evidence"])
        with st.expander(f"5 · SCORE trên {golden_path.name} ({answerable} câu hỏi có bằng chứng)",
                         expanded=True):
            st.dataframe(rows, hide_index=True)
            if categories:
                st.markdown("**MRR theo từng nhóm câu hỏi** (càng gần 1 càng tốt)")
                st.dataframe(category_rows, hide_index=True)
                st.caption("Cách đọc: nhóm 1 cho thấy A thua vì cắt đôi câu. Nhóm 2 cho thấy dòng "
                           "tiêu đề của C giúp phân biệt các mục trùng tên. Nhóm 3 và 4 là chỗ ngữ cảnh "
                           "do LLM viết (D, E) có cơ hội vượt C. Nếu ở nhóm 3–4 mà D, E không hơn C thì "
                           "với dữ liệu này, dòng tiêu đề của C là đủ, không đáng tốn thời gian gọi LLM.")
            explain_retrieval_metrics(k)
            st.caption("Câu hỏi nào thuộc bài học nằm ngoài tài liệu đã chọn thì chắc chắn trượt, "
                       "nên muốn so sánh công bằng thì chấm trên tất cả file.")

    st.success("Thử luôn: đổi kích thước chunk hoặc overlap ở thanh bên rồi bấm So sánh lại. "
               "Chỉ đổi một chút cũng có thể đẩy chunk đúng lên hoặc xuống.")
