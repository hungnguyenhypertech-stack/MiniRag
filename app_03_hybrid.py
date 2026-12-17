"""
Trang "03 Hybrid search" của giao diện web (app.py hiển thị nó trong menu thanh bên).

Cùng ý tưởng với 03_hybrid_search.py trong terminal, nhưng bạn xem được từng bước:
  * tìm theo từ khoá (BM25): câu hỏi được cắt thành các từ ra sao, và mỗi từ
    hiếm (tức là quan trọng) đến mức nào,
  * tìm theo vector: cosine similarity giữa các ý nghĩa, giống trang 01,
  * fusion (RRF): hai danh sách xếp hạng được gộp thành một như thế nào,
  * điểm của cả ba cách trên một golden set (hit rate và MRR).

Trang này không gọi LLM: chất lượng tìm kiếm đo được mà không cần tới nó.

Cấp 5 (docs/labs/05-hybrid-qdrant.md) thêm bước 7: cùng phép hybrid đó nhưng chạy ngay trong
Qdrant (sparse vector + Query API + RRF có trọng số), có thể lọc theo chương ngay trong query.
Bản Python ở bước 3 đến 5 được giữ lại để so sánh.

Code tìm kiếm nằm trong rag_lib.py (Phần 3: tokenize, BM25Index,
reciprocal_rank_fusion). Phần chia chunk và các vector store có cache được dùng
chung với trang 02 (app_02_chunking.py), nên index đã build ở trang đó được dùng lại ở đây.
"""

import math
import time

import streamlit as st

import rag_lib
from pipeline_diagram import show_pipeline  # sơ đồ pipeline ở đầu trang
from ui_help import HELP, embedding_model_picker, explain_retrieval_metrics  # nội dung icon ? cạnh mỗi thiết lập, xem ui_help.py
import vector_db
# Dùng lại các khối xây dựng của trang 02: chọn tài liệu nào, chia chunk thế nào,
# và các vector store có cache (để không phải embed hai lần với cùng thiết lập).
from app_02_chunking import (
    NONE,
    STRATEGIES,
    cached_documents,
    cached_embeddings,
    cached_store,
    category_mrr,
    filter_docs,
    make_chunks,
    page_question_picker,
    scope_options,
    step01,
)

# Bộ câu hỏi riêng của trang này (rag_lib.PAGE_QUESTION_SETS["03"]): 3 nhóm, mỗi câu
# có "why" ghi lại hạng đo thật của BM25 và vector.
HYBRID_SET = "Câu hỏi phân biệt BM25 / vector (golden_set_hybrid_vi.json)"


# --- Các hàm hỗ trợ có cache ------------------------------------------------------

@st.cache_resource(show_spinner=False)
def cached_hybrid_store(strategy: str, scope: str, size: int, overlap: int, fixed_size: int, model_name: str):
    """Collection hybrid_... của Qdrant cho một thiết lập (cấp 5): vector dense + sparse vector + chương.
    Dùng lại cache embedding của trang 02, nên thường không phải embed lại chunk nào."""
    docs = filter_docs(cached_documents(), scope)
    chunks = make_chunks(strategy, docs, size, overlap, fixed_size)
    label = f"{strategy} | {size}/{overlap} | {scope} | hybrid"
    return vector_db.get_or_build_hybrid_store(chunks, cached_embeddings(model_name), model_name,
                                               rag_lib.DEFAULT_TOKENIZER, label=label)


@st.cache_resource(show_spinner=False)
def cached_bm25(strategy: str, scope: str, size: int, overlap: int, fixed_size: int):
    """Build index từ khoá BM25 một lần cho mỗi thiết lập. Việc này nhanh (không cần model),
    nhưng cache giúp trang phản hồi mượt hơn."""
    docs = filter_docs(cached_documents(), scope)
    chunks = make_chunks(strategy, docs, size, overlap, fixed_size)
    start = time.perf_counter()
    index = rag_lib.BM25Index(chunks)  # tách từ (tokenize) mọi chunk và đếm số lần xuất hiện
    seconds = time.perf_counter() - start
    return index, seconds


# --- Fusion, từng bước một ------------------------------------------------------

def fuse_with_details(vector_results, bm25_results, rrf_k: int) -> list[dict]:
    """Reciprocal Rank Fusion, giữ lại mọi con số để trang có thể hiển thị.

    Chunk có mặt trong danh sách nào thì nhận 1 / (rrf_k + hạng) điểm từ danh sách đó.
    Kết quả giống rag_lib.reciprocal_rank_fusion, chỉ khác là hàm kia chỉ trả về các chunk.
    """
    rows = {}  # nội dung chunk -> một dòng gồm các hạng và điểm của nó
    for method, results in (("vector", vector_results), ("bm25", bm25_results)):
        for rank, (doc, score) in enumerate(results, start=1):
            # setdefault: lấy dòng của chunk này, hoặc tạo mới ở lần đầu gặp.
            row = rows.setdefault(doc.page_content, {
                "doc": doc,
                "vector rank": None, "vector score": None, "vector points": 0.0,
                "bm25 rank": None, "bm25 score": None, "bm25 points": 0.0,
            })
            row[f"{method} rank"] = rank
            row[f"{method} score"] = score
            row[f"{method} points"] = 1.0 / (rrf_k + rank)
    for row in rows.values():
        row["rrf"] = row["vector points"] + row["bm25 points"]
    # sorted(..., reverse=True): tổng điểm cao nhất đứng đầu.
    return sorted(rows.values(), key=lambda row: row["rrf"], reverse=True)


def fused_units(fused: list[dict], chunks) -> list[dict]:
    """Chiến lược F (parent-child): đổi mỗi dòng chunk con thành chunk cha của nó, bỏ chunk cha
    trùng, giữ các con số (hạng, điểm RRF) của chunk con xếp cao nhất. Chiến lược khác thì
    trả về nguyên danh sách."""
    if not rag_lib.is_parent_child(chunks):
        return fused
    out, seen = [], set()
    for row in fused:
        parent_id = row["doc"].metadata.get("parent_id")
        if parent_id in seen:
            continue
        seen.add(parent_id)
        out.append(dict(row, doc=rag_lib.parent_of(row["doc"])))
    return out


def has_expected(doc, expected: str) -> bool:
    return bool(expected) and expected.lower() in doc.page_content.lower()


def first_rank(docs, expected: str):
    """Vị trí (1, 2, ...) của chunk đầu tiên có chứa đoạn chữ cần có, hoặc None."""
    for rank, doc in enumerate(docs, start=1):
        if has_expected(doc, expected):
            return rank
    return None


def short(doc, length: int = 60) -> str:
    """Một dòng để gọi tên chunk trong bảng: tên file + mục (hoặc phần đầu đoạn văn)."""
    file_name = doc.metadata["source"].split("/")[-1]
    # Chunk theo tiêu đề (chiến lược C) biết mình thuộc mục nào; các chiến lược khác thì không.
    section = doc.metadata.get("section")
    if section:
        where = section.split(" > ")[-1]  # chỉ lấy tiêu đề sâu nhất, ví dụ "Phân kỳ KL"
    else:
        where = " ".join(doc.page_content.split())[:length]
    return f"{file_name} › {where}"


def show_results(title: str, rows: list[tuple], expected: str, score_label: str):
    """Một cột kết quả: hạng, điểm và nội dung chunk."""
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("Không có kết quả. (BM25 không tìm thấy gì nếu không chunk nào chứa từ nào của câu hỏi.)")
    for rank, (doc, score_text) in enumerate(rows, start=1):
        mark = "✅ " if has_expected(doc, expected) else ""
        st.markdown(f"{mark}**{rank}.** {score_label} `{score_text}` · {doc.metadata['source']}")
        with st.container(height=180):  # hộp nhỏ có thanh cuộn cho mỗi chunk
            st.text(doc.page_content)


ALL_CHAPTERS = "Tất cả các chương"
# Các cặp trọng số RRF (dense, sparse) để chọn ở thanh bên. None là RRF thường.
# Trọng số nhỏ làm danh sách đó "chỉ tin mấy hạng đầu" (xem HELP["rrf_weights"] và lab 05).
WEIGHT_CHOICES = {"1 / 1 (RRF thường)": None, "0,7 / 0,3": [0.7, 0.3], "0,3 / 0,7": [0.3, 0.7],
                  "1 / 0,5": [1.0, 0.5], "0,5 / 1": [0.5, 1.0]}


def show_qdrant_hybrid(question: str, expected: str, k: int, candidates: int, rrf_k: int,
                       weights, chapter, hybrid_store, vector_results, bm25_results):
    """Bước 7: hybrid chạy ngay trong Qdrant, đặt cạnh bản Python cùng trọng số."""
    with st.expander("7 · Hybrid ngay trong Qdrant: sparse vector, Query API và RRF có trọng số "
                     "(cấp 5)", expanded=True):
        st.markdown(
            "Bước 3 đến 5 chạy BM25 trong bộ nhớ Python (`rank_bm25`) rồi tự gộp hai danh sách. Ở bước "
            "này Qdrant làm cả hai việc trong **một lần gọi**:\n"
            "1. Mỗi chunk có thêm một **sparse vector** tên `keywords`, làm từ chính hàm `tokenize()` ở "
            "bước 3. Mỗi token (kể cả cặp từ) được băm thành một số nguyên. Giá trị là phần tần suất của "
            "BM25 (công thức ở bước 5a), tính sẵn từ số lần token xuất hiện và độ dài chunk.\n"
            "2. Collection bật **modifier IDF**, nên Qdrant tự đếm mỗi token nằm trong bao nhiêu chunk và "
            "nhân IDF vào điểm, giống phần IDF của BM25.\n"
            "3. **Query API** gửi một `prefetch` dense và một `prefetch` sparse, mỗi cái lấy "
            f"{candidates} ứng viên, rồi gộp bằng **RRF** ngay trên Qdrant.\n"
            "4. Nếu chọn một chương ở thanh bên, bộ lọc nằm **trong** cả hai prefetch."
        )
        info = hybrid_store.info
        st.caption(f"Collection `{info['collection']}`: {vector_db.describe(info)}.")

        sparse = hybrid_store.query_sparse(question)
        id_to_token = {}
        for token in hybrid_store.tokenizer(question):
            id_to_token.setdefault(vector_db.token_id(token), token)
        st.markdown(f"**Sparse vector của câu hỏi** ({len(sparse.indices)} token khác nhau). Với câu hỏi, "
                    "giá trị là số lần token xuất hiện. Qdrant chỉ lưu các cặp (id, giá trị), không lưu chữ:")
        st.dataframe([{"token": id_to_token.get(i, "?"), "id (băm 32 bit)": str(i), "giá trị": f"{v:g}"}
                      for i, v in zip(sparse.indices, sparse.values)][:30], hide_index=True)

        start = time.perf_counter()
        qdrant_hits = hybrid_store.hybrid_search(question, k=max(k, 10), candidates=candidates, rrf_k=rrf_k,
                                                 weights=weights, chapter=chapter)
        qdrant_ms = (time.perf_counter() - start) * 1000
        where = "ngay trong Qdrant" if hybrid_store.last_fusion == "qdrant" else "ở client (server cũ)"
        python_fused = rag_lib.reciprocal_rank_fusion(
            [[doc for doc, _ in vector_results], [doc for doc, _ in bm25_results]], k=rrf_k, weights=weights)

        left, right = st.columns(2)
        with left:
            show_results(f"Qdrant ({qdrant_ms:.0f} ms, RRF gộp {where})",
                         [(doc, f"{score:.4f}") for doc, score in qdrant_hits[:k]], expected, "RRF")
        with right:
            if chapter:
                # Lọc SAU: lấy top của bản Python trên mọi chương rồi mới bỏ chunk ngoài chương.
                after = [doc for doc in python_fused[:k]
                         if vector_db.chapter_of(doc.metadata.get("source", "")) == chapter]
                show_results(f"Python, lọc chương SAU khi đã có top {k}",
                             [(doc, "-") for doc in after], expected, "RRF")
                st.caption(f"Lọc sau chỉ còn {len(after)}/{k} chunk. Lọc trong query (cột trái) vẫn trả về "
                           f"đủ {len(qdrant_hits[:k])} chunk của chương đã chọn.")
            else:
                show_results("Python (rank_bm25 + RRF trong code, cùng trọng số)",
                             [(doc, "-") for doc in python_fused[:k]], expected, "RRF")
        if not chapter:
            same = [d.page_content for d, _ in qdrant_hits[:k]] == [d.page_content for d in python_fused[:k]]
            st.caption(("Hai cột cho cùng top k. " if same else "Hai cột lệch nhau một chút. ")
                       + "Phần dense giống hệt nhau. Phần từ khoá chỉ khác ở công thức IDF: Qdrant dùng "
                       "ln(1 + (N − n + 0,5) / (n + 0,5)), luôn dương, còn rank_bm25 lấy sàn cho IDF âm. "
                       "Vì vậy vài chunk có điểm sát nhau có thể đổi chỗ.")


# --- Trang -------------------------------------------------------------------------

def page_03_hybrid():
    st.title("03 · Hybrid search")
    # Mở đầu mỗi trang: định nghĩa kỹ thuật trước, rồi tới nội dung demo.
    st.markdown(
        "**Định nghĩa.** Hybrid search là tìm cùng lúc bằng hai cách: theo từ khoá (BM25) và theo "
        "vector. Sau đó gộp hai danh sách xếp hạng lại, ở đây bằng Reciprocal Rank Fusion (RRF). Hai "
        "cách này bù chỗ yếu cho nhau:"
    )
    st.markdown(
        "- **Tìm theo vector** so sánh *ý nghĩa*. Hỏi về “prior” nó vẫn tìm ra “tiên nghiệm”, kể cả "
        "khác ngôn ngữ, nhưng hay nhầm khi gặp tên riêng, công thức và con số chính xác.\n"
        "- **Tìm theo từ khoá BM25** so sánh *từ ngữ*. Nó bắt rất tốt thuật ngữ chính xác như "
        "“Beta(2, 2)”, “P(10, 3)” hay “weight decay”, nhưng bỏ sót từ đồng nghĩa và bản dịch.\n"
        "- **Khi gộp lại**, chunk chỉ cần được một trong hai cách xếp cao là vẫn có cơ hội lên đầu."
    )
    show_pipeline("03")  # bước này thêm/sửa gì trên pipeline
    st.markdown(
        "**Nội dung demo.** Chạy BM25, vector và hybrid trên cùng các chunk rồi đặt ba kết quả cạnh "
        "nhau. Trang này không cần LLM.\n\n1. Chọn tài liệu, chiến lược chunking, k, số ứng viên và "
        "hằng số RRF ở thanh bên.\n2. Chọn câu hỏi trong **Bộ câu hỏi mẫu** hoặc tự gõ, rồi bấm **Tìm "
        "kiếm**.\n3. Xem câu hỏi được tách thành từ khoá ra sao, top k của từng cách và RRF gộp điểm "
        "thế nào. Muốn chấm điểm cả ba cách thì chọn thêm một golden set."
    )

    all_docs = cached_documents()

    # ---------- Thiết lập ở thanh bên ----------
    with st.sidebar:
        st.subheader("Thiết lập")
        scope = st.selectbox("Tài liệu", scope_options(all_docs), index=1,
                             help=HELP["scope"])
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
        k = st.slider("Số kết quả hiển thị / chấm điểm (k)", 1, 10, 4, help=HELP["k_03"])
        candidates = st.slider("Số ứng viên mỗi phương pháp trước khi fusion", 5, 50, 20,
                               help=HELP["candidates_03"])
        rrf_k = st.number_input("Hằng số RRF (k trong 1 / (k + hạng))", 1, 200, 60,
                                help=HELP["rrf_k"])
        model_name = embedding_model_picker()
        st.subheader("Hybrid trong Qdrant (bước 7)")
        weight_label = st.selectbox("Trọng số RRF (dense / sparse)", list(WEIGHT_CHOICES),
                                    help=HELP["rrf_weights"])
        weights = WEIGHT_CHOICES[weight_label]
        chapters = sorted({vector_db.chapter_of(d.metadata["source"]) for d in filter_docs(all_docs, scope)} - {""})
        chapter_choice = st.selectbox("Chỉ tìm trong chương", [ALL_CHAPTERS] + chapters,
                                      help=HELP["chapter_filter"])
        chapter = None if chapter_choice == ALL_CHAPTERS else chapter_choice
        if st.button("🔄 Tải lại dữ liệu", help=HELP["reload"]):
            cached_documents.clear()
            cached_store.clear()
            cached_bm25.clear()
            cached_hybrid_store.clear()
            st.success("Đã xoá cache. Bấm R hoặc đổi một thiết lập để nạp lại.")

    if overlap >= size:
        st.error("Overlap phải nhỏ hơn kích thước chunk.")
        return

    # ---------- 1 · LOAD ----------
    docs = filter_docs(all_docs, scope)
    if not docs:
        st.warning("Không có tài liệu nào trong phạm vi này.")
        return
    with st.expander(f"1 · LOAD: {len(docs)} tài liệu, "
                     f"{sum(len(d.page_content) for d in docs):,} ký tự"):
        st.dataframe([{"nguồn": d.metadata["source"], "số ký tự": len(d.page_content)} for d in docs],
                     hide_index=True)

    # ---------- 2 · CHUNK ----------
    chunks = make_chunks(strategy, docs, size, overlap, fixed_size)
    with st.expander(f"2 · CHUNK: {len(chunks)} chunk theo {strategy}"):
        st.write(STRATEGIES[strategy])
        st.caption("Cả hai cách tìm đều tìm trên CÙNG các chunk, nên kết quả của chúng gộp lại được.")
        if rag_lib.is_parent_child(chunks):
            st.info("Với F, trang này tìm và hiện các chunk con, vì chỉ chunk con được embed và đưa vào "
                    "BM25. Bước đổi chunk con thành chunk cha diễn ra trước khi rerank, ở trang 04 trở đi.")

    # ---------- 3 · INDEX BM25 (tìm theo từ khoá) ----------
    index, bm25_seconds = cached_bm25(strategy, scope, size, overlap, fixed_size)
    bm25 = index.bm25  # đối tượng BM25Okapi từ gói rank_bm25
    with st.expander(f"3 · INDEX BM25: {len(bm25.idf):,} từ khác nhau "
                     f"({bm25_seconds * 1000:.0f} ms, không cần model)"):
        st.markdown(
            "BM25 không hiểu ý nghĩa. Nó cắt mỗi chunk thành các từ "
            "(`rag_lib.tokenize`) rồi đếm. Với tiếng Việt, hàm tokenize:\n"
            "1. chuyển về chữ thường và chuẩn hoá dấu (NFC), để chữ “ệ” gõ theo hai cách "
            "khác nhau vẫn khớp,\n"
            "2. tách thành từ bằng `\\w+`, biểu thức này nhận chữ cái của mọi ngôn ngữ "
            "(ă, ơ, đ, λ ...),\n"
            "3. thêm các cặp từ đứng cạnh nhau, vì tiếng Việt đặt dấu cách giữa các "
            "âm tiết: nếu không, “xác suất” chỉ còn là “xác” + “suất”."
        )
        sample = chunks[min(5, len(chunks) - 1)]
        tokens = rag_lib.tokenize(sample.page_content)
        st.markdown(f"Ví dụ: những từ đầu tiên của chunk #{min(6, len(chunks))} "
                    f"({sample.metadata['source']}) trở thành:")
        st.code(" | ".join(tokens[:30]) + " | ...")
        st.write(f"Độ dài chunk trung bình: **{bm25.avgdl:.0f} từ** (từ đơn + cặp từ).")

    # ---------- Câu hỏi ----------
    st.subheader("So sánh tìm theo từ khoá, theo vector và hybrid")
    question, expected = page_question_picker(
        "03", HYBRID_SET,
        "Bộ \"phân biệt BM25 / vector\" có 3 nhóm: câu BM25 thắng, câu vector thắng, "
        "và câu dễ mà cả hai đều tìm thấy.",
        general_extra=rag_lib.KEYWORD_QUERIES_VI)
    golden_name = st.selectbox("Chấm điểm thêm cả ba phương pháp trên một golden set",
                               [HYBRID_SET] + list(rag_lib.GOLDEN_SETS) + [NONE],
                               help="Bộ \"phân biệt BM25 / vector\" có thêm bảng MRR theo từng nhóm câu hỏi.")
    if not st.button("Tìm kiếm", type="primary"):
        st.info("Bấm **Tìm kiếm** để chạy cả ba phương pháp. Lần đầu với mỗi thiết lập "
                "sẽ embed mọi chunk, có thể mất một hai phút.")
        return

    # ---------- 4 · EMBED và STORE (tìm theo vector) ----------
    with st.spinner(f"Đang embed {len(chunks)} chunk (chỉ chunk chưa có trong vector DB mới phải embed)..."):
        store, embed_seconds = cached_store(strategy, scope, size, overlap, fixed_size, model_name)
    with st.expander(f"4 · EMBED và STORE: {len(chunks)} vector "
                     f"({vector_db.describe(store.info)}, dùng chung với trang 02)"):
        st.write(f"Model: `{model_name}`. Giống trang 01 và 02.")

    # ---------- 5 · RETRIEVE, tách thành 3 bước con ----------
    st.markdown(
        "**Bước 5 · RETRIEVE được tách thành 3 bước con** để bạn xem từng phần (bước 1 đến 4 ở trên là "
        "LOAD, CHUNK, INDEX BM25, EMBED):\n"
        "- **5a · BM25 đọc câu hỏi**: tách câu hỏi thành từ, mỗi từ có một trọng số IDF. Từ đó tính ra "
        "điểm BM25 của từng chunk.\n"
        f"- **5b · Tìm riêng từng cách**: BM25 và vector mỗi bên tự lấy top {k}, cột thứ ba là kết quả "
        "hybrid. Ba cột đặt cạnh nhau để so.\n"
        "- **5c · Gộp bằng RRF**: xem từng con số của phép gộp hai danh sách thành danh sách hybrid."
    )

    # ---------- 5a · BM25 nhìn câu hỏi như thế nào ----------
    query_tokens = rag_lib.tokenize(question)
    times_in_query = {}  # từ -> số lần xuất hiện trong câu hỏi (BM25 cộng điểm cho mỗi lần)
    for token in query_tokens:
        times_in_query[token] = times_in_query.get(token, 0) + 1
    n_chunks = bm25.corpus_size                       # N trong công thức IDF
    idf_floor = bm25.epsilon * bm25.average_idf       # sàn cho các từ có IDF âm
    token_rows = []
    for token in times_in_query:
        # doc_freqs có một dict {từ: số lần} cho mỗi chunk.
        in_chunks = sum(1 for counts in bm25.doc_freqs if token in counts)
        if in_chunks == 0:
            how, idf_text = "không có trong chunk nào → BM25 bỏ qua từ này", "-"
        else:
            raw = math.log(n_chunks - in_chunks + 0.5) - math.log(in_chunks + 0.5)
            how = f"ln(({n_chunks} − {in_chunks} + 0,5) / ({in_chunks} + 0,5)) = {raw:.2f}"
            if raw < 0:
                how += f" < 0 → lấy sàn {idf_floor:.2f}"
            idf_text = f"{bm25.idf[token]:.2f}"
        token_rows.append({"từ": token, "n: số chunk chứa từ": in_chunks,
                           "IDF (trọng số)": idf_text, "cách tính IDF": how})

    with st.expander(f"5a · BM25 đọc câu hỏi: tách thành {len(token_rows)} từ, tính trọng số IDF",
                     expanded=True):
        st.markdown(
            "**IDF (Inverse Document Frequency) là gì?** Là trọng số cho biết một từ *hiếm* cỡ nào trong "
            "kho chunk. Từ hiếm như “beta” hay “kl” chỉ nằm trong vài chunk, nên chunk nào có nó thì rất "
            "có thể là chunk cần tìm. Từ phổ biến như “là”, “của” nằm ở gần như mọi chunk, gặp nó chẳng "
            "nói lên điều gì. Công thức (thư viện `rank_bm25`, lớp `BM25Okapi`):"
        )
        st.latex(r"\text{IDF}(t) = \ln \frac{N - n(t) + 0.5}{n(t) + 0.5}")
        st.markdown(
            f"- **N = {n_chunks}**: tổng số chunk trong index BM25.\n"
            "- **n(t)**: số chunk có chứa từ t. Mỗi chunk chỉ đếm một lần, dù từ lặp lại bao nhiêu lần.\n"
            "- n càng nhỏ thì phân số càng lớn, IDF càng cao. Ví dụ với N = "
            f"{n_chunks}: từ chỉ có trong 1 chunk được IDF = "
            f"{math.log(n_chunks - 1 + 0.5) - math.log(1.5):.2f}, từ có trong một nửa số chunk được IDF ≈ 0.\n"
            "- Từ có trong **hơn nửa** số chunk sẽ ra IDF âm. `rank_bm25` không để âm mà thay bằng "
            f"sàn = 0,25 × IDF trung bình của mọi từ = 0,25 × {bm25.average_idf:.2f} = **{idf_floor:.2f}**."
        )
        st.markdown("**IDF của từng từ trong câu hỏi** (tính trên đúng index đang dùng):")
        st.dataframe(token_rows, hide_index=True)

        st.markdown("**Từ IDF tới điểm BM25 của một chunk.** Cộng đóng góp của từng từ trong câu hỏi:")
        st.latex(r"\text{BM25}(D, Q) = \sum_{t \in Q} \text{IDF}(t) \cdot "
                 r"\frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1 \left(1 - b + b \, \frac{|D|}{\text{avgdl}}\right)}")
        st.markdown(
            "- **f(t, D)**: số lần từ t xuất hiện trong chunk D. Phần phân số tăng theo f nhưng chậm dần: "
            "lặp 10 lần không được gấp 10 lần lặp 1 lần (bão hoà).\n"
            f"- **|D| / avgdl**: độ dài chunk so với độ dài trung bình (avgdl = {bm25.avgdl:.0f} token). "
            "Chunk dài hơn trung bình bị trừ điểm nhẹ, vì chunk dài tự nhiên chứa nhiều từ hơn.\n"
            f"- **k1 = {bm25.k1}** (f bão hoà nhanh hay chậm) và **b = {bm25.b}** (phạt độ dài nặng hay nhẹ): "
            "giá trị mặc định của `rank_bm25`.\n"
            "- Từ không có trong chunk thì f = 0, không cộng gì. Từ lặp lại trong câu hỏi được cộng mỗi lần."
        )
        scores = bm25.get_scores(query_tokens)
        best = int(scores.argmax()) if len(scores) else 0
        if len(scores) and scores[best] > 0:
            doc_len = bm25.doc_len[best]
            length_part = bm25.k1 * (1 - bm25.b + bm25.b * doc_len / bm25.avgdl)
            work_rows = []
            for token, times in times_in_query.items():
                f = bm25.doc_freqs[best].get(token, 0)
                if f == 0:
                    continue
                idf = bm25.idf[token]
                tf_part = f * (bm25.k1 + 1) / (f + length_part)
                prefix = f"{times} × " if times > 1 else ""
                work_rows.append({
                    "từ": token, "f: số lần trong chunk": f, "IDF": f"{idf:.2f}",
                    "phần tần suất": f"{f} × {bm25.k1 + 1:.1f} / ({f} + {length_part:.2f}) = {tf_part:.2f}",
                    "đóng góp": f"{prefix}{idf:.2f} × {tf_part:.2f} = {times * idf * tf_part:.2f}",
                })
            st.markdown(
                f"**Ví dụ tính tay cho chunk đứng đầu BM25** ({short(index.chunks[best])}): chunk dài "
                f"|D| = {doc_len} token, nên k1 × (1 − b + b × |D| / avgdl) = {bm25.k1} × (1 − {bm25.b} + "
                f"{bm25.b} × {doc_len} / {bm25.avgdl:.0f}) = **{length_part:.2f}**."
            )
            st.dataframe(work_rows, hide_index=True)
            st.markdown(f"Cộng cột đóng góp: điểm BM25 = **{scores[best]:.2f}**, đúng bằng điểm của hạng 1 "
                        "ở cột BM25 bước 5b.")
        else:
            st.caption("Không chunk nào chứa từ nào của câu hỏi, nên mọi chunk đều 0 điểm BM25.")

    # ---------- 5b · RETRIEVE bằng từng phương pháp ----------
    start = time.perf_counter()
    bm25_results = index.search_with_scores(question, k=candidates)
    bm25_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    vector_results = store.similarity_search_with_score(question, k=candidates)
    vector_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    fused = fuse_with_details(vector_results, bm25_results, rrf_k)
    fuse_ms = (time.perf_counter() - start) * 1000

    summary = []
    for name, docs_in_order, ms in (
        ("BM25 (từ khoá)", [doc for doc, s in bm25_results], bm25_ms),
        ("Vector (ý nghĩa)", [doc for doc, s in vector_results], vector_ms),
        ("Hybrid (RRF)", [row["doc"] for row in fused], fuse_ms),
    ):
        row = {"phương pháp": name, "thời gian": f"{ms:.0f} ms"}
        if expected:
            rank = first_rank(docs_in_order[:k], expected)
            rank_in_candidates = first_rank(docs_in_order, expected)
            if rank:
                row[f"hạng của '{expected}'"] = str(rank)
            elif rank_in_candidates:
                row[f"hạng của '{expected}'"] = f"{rank_in_candidates} (ngoài top {k})"
            else:
                row[f"hạng của '{expected}'"] = f"không có trong top {candidates}"
        summary.append(row)

    with st.expander(f"5b · Tìm riêng từng cách: top {k} của BM25, vector và hybrid, đặt cạnh nhau",
                     expanded=True):
        st.dataframe(summary, hide_index=True)
        st.caption("✅ đánh dấu chunk có chứa đoạn chữ cần có. "
                   "Hai loại điểm dùng thang đo khác nhau: BM25 không có giới hạn trên, cosine "
                   "similarity tối đa là 1. Vì vậy bước fusion dùng hạng chứ không dùng điểm.")
        left, middle, right = st.columns(3)
        with left:
            show_results("BM25 (từ khoá)",
                         [(doc, f"{score:.2f}") for doc, score in bm25_results[:k]],
                         expected, "BM25")
        with middle:
            show_results("Vector (ý nghĩa)",
                         [(doc, f"{score:.3f}") for doc, score in vector_results[:k]],
                         expected, "cosine")
        with right:
            show_results("Hybrid (RRF)",
                         [(row["doc"], f"{row['rrf']:.4f}") for row in fused[:k]],
                         expected, "RRF")

    # ---------- 5c · FUSE: RRF gộp hai danh sách thế nào ----------
    def rank_text(rank):
        return str(rank) if rank else "-"

    fusion_rows = []
    for position, row in enumerate(fused[:max(k, 10)], start=1):
        fusion_rows.append({
            "hạng hybrid": position,
            "chứa câu trả lời": "✅" if has_expected(row["doc"], expected) else "",
            "chunk": short(row["doc"]),
            "hạng BM25": rank_text(row["bm25 rank"]),
            "hạng vector": rank_text(row["vector rank"]),
            f"1/({rrf_k}+hạng BM25)": f"{row['bm25 points']:.4f}",
            f"1/({rrf_k}+hạng vector)": f"{row['vector points']:.4f}",
            "tổng RRF": f"{row['rrf']:.4f}",
        })
    with st.expander("5c · Gộp bằng RRF: điểm hybrid được tính thế nào", expanded=True):
        st.markdown(
            f"Mỗi phương pháp trả về top **{candidates}** chunk. Chunk có mặt trong danh sách nào thì "
            f"nhận **1 / ({rrf_k} + hạng)** điểm từ danh sách đó, rồi cộng lại. RRF chỉ dùng *hạng*, "
            "không dùng điểm gốc, nên điểm BM25 12.3 và cosine 0.86 vẫn gộp được công bằng. "
            "Chunk được **cả hai** phương pháp tìm thấy sẽ nhận điểm hai lần, nên thường thắng."
        )
        st.dataframe(fusion_rows, hide_index=True)
        if fused:
            top = fused[0]
            parts = []
            if top["bm25 rank"]:
                parts.append(f"1/({rrf_k}+{top['bm25 rank']}) = {top['bm25 points']:.4f} từ BM25")
            if top["vector rank"]:
                parts.append(f"1/({rrf_k}+{top['vector rank']}) = {top['vector points']:.4f} từ vector")
            st.markdown("**Ví dụ tính cho hybrid #1:** " + " + ".join(parts)
                        + f" = **{top['rrf']:.4f}**.")
            only_one = sum(1 for row in fused if not (row["bm25 rank"] and row["vector rank"]))
            st.caption(f"{len(fused)} chunk khác nhau trong hai danh sách; "
                       f"{len(fused) - only_one} chunk được cả hai phương pháp tìm thấy.")

    # ---------- 7 · Hybrid ngay trong Qdrant (cấp 5) ----------
    with st.spinner("Đang mở collection hybrid trong Qdrant (lần đầu sẽ xây sparse vector)..."):
        hybrid_store = cached_hybrid_store(strategy, scope, size, overlap, fixed_size, model_name)
    show_qdrant_hybrid(question, expected, k, candidates, rrf_k, weights, chapter, hybrid_store,
                       vector_results, bm25_results)

    # ---------- 6 · SCORE trên golden set ----------
    if golden_name == NONE:
        return
    if golden_name == HYBRID_SET:
        golden_path = rag_lib.PAGE_QUESTION_SETS["03"]
    else:
        golden_path = rag_lib.GOLDEN_SETS[golden_name]
    test_sets = {f"{golden_path.name}": rag_lib.load_golden_set(golden_path)}
    if golden_path.name == "golden_set_vi.json":
        test_sets["câu hỏi kiểu từ khoá (rag_lib.KEYWORD_QUERIES_VI)"] = rag_lib.KEYWORD_QUERIES_VI

    # Mỗi phương pháp dưới dạng một hàm (question, k) -> các chunk, đúng kiểu mà
    # rag_lib.evaluate_retrieval cần.
    def bm25_search(q, kk):
        return index.search(q, k=kk)

    def vector_search(q, kk):
        return store.similarity_search(q, k=kk)

    def hybrid_search(q, kk):
        merged = rag_lib.reciprocal_rank_fusion(
            [vector_search(q, candidates), bm25_search(q, candidates)], k=rrf_k)
        return merged[:kk]

    def qdrant_search(q, kk):
        # Không lọc theo chương ở đây: golden set hỏi về mọi chương.
        return [doc for doc, _ in hybrid_store.hybrid_search(q, k=kk, candidates=candidates, rrf_k=rrf_k,
                                                             weights=weights)]

    rows = []
    category_rows = []
    with st.spinner("Đang chấm điểm..."):
        for set_name, items in test_sets.items():
            for method, search in (("chỉ BM25", bm25_search), ("chỉ vector", vector_search),
                                   ("hybrid (RRF)", hybrid_search),
                                   (f"hybrid trong Qdrant ({weight_label.split(' (')[0]})", qdrant_search)):
                metrics = rag_lib.evaluate_retrieval(search, items, k=k)
                rows.append({"bộ kiểm thử": set_name, "phương pháp": method,
                             f"hit rate @{k}": f"{metrics['hit_rate']:.2f}",
                             "MRR": f"{metrics['mrr']:.2f}",
                             "câu hỏi bị trượt": "; ".join(metrics["misses"]) or "không có"})
                # Chỉ bộ riêng của trang có "category": thêm một dòng MRR theo từng nhóm.
                by_group = category_mrr(search, items, k)
                if by_group:
                    category_rows.append({"phương pháp": method, **by_group})
    with st.expander("6 · SCORE: BM25, vector và hybrid", expanded=True):
        st.dataframe(rows, hide_index=True)
        if category_rows:
            st.markdown("**MRR theo từng nhóm câu hỏi** (càng gần 1 càng tốt)")
            st.dataframe(category_rows, hide_index=True)
            st.caption("Cách đọc: ở nhóm 1, BM25 phải hơn vector; ở nhóm 2 thì ngược lại; nhóm 3 là "
                       "câu đối chứng, cả ba cách đều cao. Hybrid hiếm khi đứng nhất ở một nhóm, nhưng "
                       "thường cũng không tệ như cách kém nhất. Đó là lý do nên dùng hybrid khi không biết "
                       "trước người dùng sẽ hỏi kiểu nào.")
        explain_retrieval_metrics(k)
        st.caption("Câu hỏi viết đầy đủ thường hợp với tìm theo vector, còn truy vấn từ khoá ngắn hợp với "
                   "BM25. Kỳ vọng là hybrid đạt gần bằng cách tốt nhất trên mỗi bộ.")

    st.success("Thử luôn: chọn câu “Beta(2, 2)” ở nhóm 1, rồi câu “phan ky KL co doi xung khong” ở nhóm 2. "
               "Xem cột nào tìm ra chunk ✅ trước. Sau đó đổi hằng số RRF hoặc số ứng viên.")
