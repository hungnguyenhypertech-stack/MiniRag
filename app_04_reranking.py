"""
Trang "04 Reranking" của giao diện web (app.py hiển thị nó trong menu thanh bên).

Cùng ý tưởng với 04_reranking.py trong terminal: retrieve hai tầng.
  * Tầng 1, recall: hybrid search (BM25 + vector, gộp bằng RRF) lấy nhanh khoảng 20
    chunk ứng viên. Tầng này cần nhanh và không được bỏ sót.
  * Tầng 2, precision: một cross-encoder đọc câu hỏi và từng chunk CÙNG LÚC rồi chấm
    điểm lại. Cách này chậm hơn nhiều nhưng chính xác hơn, nên chỉ chạy trên vài chục ứng viên.

Trang này cho bạn xem bốn thứ:
  * thứ hạng trước và sau rerank, đặt cạnh nhau,
  * chunk nào được kéo lên, chunk nào bị đẩy xuống,
  * rerank tốn bao nhiêu thời gian,
  * hit rate / MRR trên golden set, trước và sau rerank.
Trang này không gọi LLM.

Phần chia chunk, vector store và BM25 index có cache được dùng chung với trang 02 và 03.
Index đã build ở hai trang đó sẽ được dùng lại ở đây.
"""

import time

import streamlit as st

import rag_lib
from pipeline_diagram import show_pipeline  # sơ đồ pipeline ở đầu trang
from ui_help import (HELP, embedding_model_picker, encoder_button, explain_retrieval_metrics,
                     rerank_threshold_controls)  # nội dung icon ? cạnh mỗi thiết lập, xem ui_help.py
import vector_db
# Dùng lại các khối xây dựng của trang 02: chọn tài liệu, chia chunk, vector store có cache.
from app_02_chunking import (
    NONE,
    STRATEGIES,
    cached_documents,
    cached_store,
    category_mrr,
    filter_docs,
    make_chunks,
    page_question_picker,
    scope_options,
    step01,
)
# Dùng lại hybrid search của trang 03: BM25 index có cache, RRF giữ lại các con số,
# và vài hàm nhỏ để hiển thị kết quả.
from app_03_hybrid import (
    cached_bm25,
    first_rank,
    fuse_with_details,
    fused_units,
    has_expected,
    short,
    show_results,
)

# Bộ câu hỏi riêng của trang này (rag_lib.PAGE_QUESTION_SETS["04"]): câu rerank kéo lên,
# câu rerank làm hại, và câu mà rerank không cứu được vì tầng 1 đã bỏ sót.
RERANK_SET = "Câu hỏi về rerank (golden_set_rerank_vi.json)"


# --- Các cross-encoder để chọn ----------------------------------------------------
# Tên model trên Hugging Face -> một dòng giải thích. Model được tải về ở lần dùng đầu tiên,
# sau đó nằm trong cache của Hugging Face trên máy (~/.cache/huggingface).
# Model đầu tiên trong dict là lựa chọn mặc định của các trang 04 đến 08.
RERANKERS = {
    "BAAI/bge-reranker-v2-m3":
        "Đây là reranker mặc định, một model đa ngôn ngữ lớn (tải về khoảng 2,3 GB, điểm từ 0 đến 1). "
        "Trên golden set 60 câu, "
        "model này xếp chunk đúng lên cao hơn mmarco với cả bốn embedding model đã thử. Khi máy có GPU, "
        "model chạy bằng float16 nên mỗi câu hỏi mất khoảng 0,4 s; chạy trên CPU thì khoảng 2,4 s.",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1":
        "Đây là reranker mặc định cũ, một model đa ngôn ngữ nhỏ train trên mMARCO (bản dịch của MS MARCO, "
        "có tiếng Việt), tải về khoảng 470 MB. Model này nhanh hơn bge-reranker khoảng 3 lần, nên hợp với "
        "máy ít RAM.",
    "cross-encoder/ms-marco-MiniLM-L-6-v2":
        "Chỉ train trên tiếng Anh (mặc định cũ trong rag_lib.py). Khoảng 90 MB. "
        "Chọn model này để xem rerank bằng một model không hiểu tiếng Việt thì kết quả ra sao.",
}


# --- Các hàm hỗ trợ có cache ------------------------------------------------------

@st.cache_resource(show_spinner=False)
def cached_reranker(model_name: str):
    """Tải cross-encoder một lần cho mỗi tên model. Lần đầu phải download từ Hugging Face."""
    start = time.perf_counter()
    # max_length=512: câu hỏi + chunk dài hơn 512 token sẽ bị cắt bớt phần cuối của chunk.
    # rag_lib.load_cross_encoder nạp bge-reranker-v2-m3 bằng float16 khi máy có GPU (nhẹ và nhanh hơn).
    model = rag_lib.load_cross_encoder(model_name, max_length=512)
    seconds = time.perf_counter() - start
    return model, seconds


# --- Rerank, từng bước một --------------------------------------------------------

def rerank_with_scores(model, question: str, docs) -> list[tuple]:
    """Chấm điểm từng cặp (câu hỏi, chunk) rồi sắp xếp lại, điểm cao nhất đứng đầu.

    Giống rag_lib.Reranker.rerank, nhưng trả về cả điểm để trang hiển thị.
    Trả về danh sách (chunk, điểm rerank).
    """
    if not docs:
        return []
    pairs = [(question, doc.page_content) for doc in docs]
    scores = model.predict(pairs, batch_size=16)  # một con số cho mỗi cặp
    # zip ghép từng chunk với điểm của nó; sorted xếp theo điểm (phần tử thứ 2) giảm dần.
    return sorted(zip(docs, (float(s) for s in scores)), key=lambda pair: pair[1], reverse=True)


def rank_change(before: int, after: int) -> str:
    """Mũi tên cho biết chunk được kéo lên (▲) hay bị đẩy xuống (▼) bao nhiêu hạng."""
    if before == after:
        return "="
    if after < before:
        return f"▲ {before - after}"
    return f"▼ {after - before}"


# --- Trang -------------------------------------------------------------------------

def page_04_reranking():
    st.title("04 · Reranking")
    # Mở đầu mỗi trang: định nghĩa kỹ thuật trước, rồi tới nội dung demo.
    st.markdown(
        "**Định nghĩa.** Reranking là chấm điểm lại danh sách ứng viên vừa tìm được, rồi chỉ giữ top "
        "k. Model chấm lại (ở đây là cross-encoder) chính xác hơn nhưng chậm hơn model dùng để tìm. "
        "Khác với embedding ở chỗ:"
    )
    st.markdown(
        "- **Embedding (bi-encoder)**, dùng ở trang 01 đến 03, embed câu hỏi và chunk *riêng rẽ*, "
        "rồi so hai vector. Nhanh, vì vector của chunk được tính sẵn một lần. Nhưng model không bao giờ "
        "nhìn câu hỏi và chunk cùng lúc. Vì vậy nó hay nhầm giữa “nói về cùng chủ đề” và “trả lời đúng câu hỏi”.\n"
        "- **Cross-encoder** nhận *cả cặp* (câu hỏi, chunk) làm một input và trả về một điểm liên quan. "
        "Nó thấy từng chữ của câu hỏi tương ứng với chữ nào trong chunk, nên chấm chính xác hơn. "
        "Đổi lại, không tính sẵn được gì: mỗi câu hỏi phải chạy model lại trên từng chunk.\n"
        "- Nên mình ghép hai cách. Hybrid search lọc nhanh còn khoảng 20 ứng viên. "
        "Cross-encoder chỉ rerank 20 chunk đó, rồi giữ top k đưa cho LLM."
    )
    # Popup: cơ chế cosine similarity và attention, kèm ví dụ "cùng chủ đề" và "trả lời đúng".
    encoder_button("enc_main", "❓ Xem giải thích chi tiết: bi-encoder (cosine) và cross-encoder (attention), "
                               "kèm ví dụ")
    show_pipeline("04")  # bước này thêm/sửa gì trên pipeline
    st.markdown(
        "**Nội dung demo.** Tầng 1, hybrid search (trang 03) lấy nhiều ứng viên. Tầng 2, "
        "cross-encoder chấm lại và giữ top k. Kết quả trước và sau rerank được đặt cạnh nhau. Trang "
        "này không cần LLM.\n\n1. Chọn chiến lược chunking, số ứng viên đưa vào rerank, k và "
        "cross-encoder ở thanh bên.\n2. Chọn câu hỏi trong **Bộ câu hỏi mẫu** rồi bấm **Tìm và "
        "rerank**.\n3. Xem điểm của từng cặp (câu hỏi, chunk) và chunk nào được kéo lên ▲ hay bị đẩy "
        "xuống ▼. Muốn chấm điểm trước và sau rerank thì chọn thêm một golden set."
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
        k = st.slider("Số kết quả giữ lại sau rerank (k)", 1, 10, 4, help=HELP["k_04"])
        candidates = st.slider("Số ứng viên đưa vào rerank", 5, 50, 20,
                               help=HELP["candidates_rerank"])
        rrf_k = st.number_input("Hằng số RRF (từ bước 03)", 1, 200, 60, help=HELP["rrf_k"])
        reranker_name = st.selectbox("Cross-encoder (reranker)", list(RERANKERS),
                                     help=HELP["reranker"])
        st.caption(RERANKERS[reranker_name])
        threshold, floor = rerank_threshold_controls(reranker_name)
        model_name = embedding_model_picker()
        if st.button("🔄 Tải lại dữ liệu", help=HELP["reload"]):
            cached_documents.clear()
            cached_store.clear()
            cached_bm25.clear()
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
        st.caption("Với cross-encoder, chunk có dòng tiêu đề (chiến lược C) thường được chấm điểm tốt hơn, "
                   "vì model đọc được chunk đó thuộc mục nào.")

    # ---------- Câu hỏi ----------
    st.subheader("So sánh trước và sau rerank")
    question, expected = page_question_picker(
        "04", RERANK_SET,
        "Bộ \"về rerank\" có 3 nhóm: rerank kéo chunk đúng lên hạng 1, rerank làm hại, "
        "và câu mà rerank chỉ sắp lại được những gì tầng 1 đưa cho nó.",
        general_extra=rag_lib.KEYWORD_QUERIES_VI)
    golden_name = st.selectbox("Chấm điểm thêm trên một golden set (trước và sau rerank)",
                               [RERANK_SET] + list(rag_lib.GOLDEN_SETS) + [NONE],
                               help="Bộ \"về rerank\" có thêm bảng MRR theo từng nhóm câu hỏi.")
    if not st.button("Tìm và rerank", type="primary"):
        st.info("Bấm **Tìm và rerank** để chạy. Lần đầu sẽ embed mọi chunk và tải cross-encoder về, "
                "có thể mất vài phút.")
        return

    # ---------- 3 · INDEX: BM25 + EMBED (dùng chung với trang 02 và 03) ----------
    index, bm25_seconds = cached_bm25(strategy, scope, size, overlap, fixed_size)
    with st.spinner(f"Đang embed {len(chunks)} chunk (chỉ chunk chưa có trong vector DB mới phải embed)..."):
        store, embed_seconds = cached_store(strategy, scope, size, overlap, fixed_size, model_name)
    with st.expander(f"3 · INDEX: BM25 ({bm25_seconds * 1000:.0f} ms) + {len(chunks)} vector "
                     f"({vector_db.describe(store.info)}, dùng chung với trang 02)"):
        st.write(f"Embedding model: `{model_name}`. Giống trang 03, dùng chung cache.")

    # ---------- 4 · RETRIEVE: tầng 1, hybrid search lấy ứng viên ----------
    start = time.perf_counter()
    first_k = rag_lib.first_stage_size(chunks, candidates)  # F: lấy nhiều chunk con hơn
    bm25_results = index.search_with_scores(question, k=first_k)
    vector_results = store.similarity_search_with_score(question, k=first_k)
    # F: chunk con -> chunk cha, bỏ trùng, rồi mới rerank. Chiến lược khác giữ nguyên.
    fused = fused_units(fuse_with_details(vector_results, bm25_results, rrf_k), chunks)[:candidates]
    hybrid_ms = (time.perf_counter() - start) * 1000
    hybrid_docs = [row["doc"] for row in fused]  # thứ tự trước rerank

    candidate_rows = []
    for position, row in enumerate(fused, start=1):
        candidate_rows.append({
            "hạng hybrid": position,
            "chứa câu trả lời": "✅" if has_expected(row["doc"], expected) else "",
            "chunk": short(row["doc"]),
            # str(...) để cả cột là chữ: bảng của Streamlit không thích cột trộn số và chữ.
            "hạng BM25": str(row["bm25 rank"] or "-"),
            "hạng vector": str(row["vector rank"] or "-"),
            "điểm RRF": f"{row['rrf']:.4f}",
        })
    with st.expander(f"4 · RETRIEVE (tầng 1, recall): {len(fused)} ứng viên từ hybrid search "
                     f"({hybrid_ms:.0f} ms)"):
        st.caption("Giống cột Hybrid (RRF) ở trang 03, nhưng lấy nhiều hơn: đây là danh sách "
                   "cross-encoder sẽ đọc. Nếu chunk ✅ không nằm trong đây thì rerank cũng không cứu được.")
        st.dataframe(candidate_rows, hide_index=True)

    # ---------- 5 · RERANK, tách thành 3 bước con ----------
    st.markdown(
        "**Bước 5 · RERANK được tách thành 3 bước con** (bước 1 đến 4 ở trên là LOAD, CHUNK, INDEX "
        "và tầng 1 RETRIEVE):\n"
        "- **5a · Nạp cross-encoder**: tải model (lần đầu phải download) và xem input của nó trông ra "
        "sao: một cặp chữ, không phải vector.\n"
        f"- **5b · Chấm lại**: cross-encoder chấm từng cặp (câu hỏi, chunk) cho cả {len(hybrid_docs)} ứng "
        "viên, rồi xếp lại theo điểm mới.\n"
        f"- **5c · So sánh**: top {k} trước và sau rerank đặt cạnh nhau, chunk đúng ✅ lên hay xuống."
    )

    # ---------- 5a · Tải cross-encoder ----------
    with st.spinner(f"Đang tải {reranker_name} (lần đầu phải download)..."):
        try:
            reranker, load_seconds = cached_reranker(reranker_name)
        except Exception as error:  # ví dụ: mất mạng ở lần tải đầu, sai tên model
            st.error(f"Không tải được cross-encoder '{reranker_name}': {error}")
            return
    with st.expander(f"5a · Nạp cross-encoder: {reranker_name} ({load_seconds:.1f} s ở lần đầu)"):
        st.write(RERANKERS[reranker_name])
        st.markdown("Input của cross-encoder là **một cặp** chữ, không phải một vector. "
                    "Ví dụ cặp đầu tiên gửi vào model:")
        if hybrid_docs:
            st.code(f"câu hỏi: {question}\n\nchunk:   {hybrid_docs[0].page_content[:300]} ...")
        st.caption("Khác với e5, cross-encoder không cần tiền tố “query:” hay “passage:”. "
                   "Output là một con số: càng cao thì chunk càng liên quan tới câu hỏi. "
                   "Điểm này chỉ dùng để so các chunk với nhau khi chấm bằng cùng một model.")

    # ---------- 5b · RERANK: tầng 2, chấm điểm lại ----------
    start = time.perf_counter()
    reranked = rerank_with_scores(reranker, question, hybrid_docs)
    rerank_ms = (time.perf_counter() - start) * 1000

    # Vị trí của mỗi chunk trước rerank, để tính nó lên hay xuống bao nhiêu hạng.
    before_rank = {doc.page_content: rank for rank, doc in enumerate(hybrid_docs, start=1)}
    rerank_rows = []
    for after, (doc, score) in enumerate(reranked, start=1):
        before = before_rank[doc.page_content]
        rerank_rows.append({
            "hạng sau rerank": after,
            "hạng trước (hybrid)": before,
            "thay đổi": rank_change(before, after),
            "chứa câu trả lời": "✅" if has_expected(doc, expected) else "",
            "chunk": short(doc),
            "điểm rerank": f"{score:.4f}",
            "giữ lại": "✔ top k" if after <= k else "",
        })
    # Ngưỡng điểm rerank (bước 3.3 trong docs/UPGRADE_PLAN_vi.md): chunk nào trong top k được giữ,
    # và câu hỏi có bị từ chối luôn mà không cần gọi LLM không.
    if threshold is not None:
        kept, refused = rag_lib.apply_rerank_threshold(reranked[:k], threshold, floor)
        for row in rerank_rows[:k]:
            row["qua ngưỡng"] = "✔" if row["điểm rerank"] and float(row["điểm rerank"]) >= threshold else ""
    per_chunk = rerank_ms / max(len(hybrid_docs), 1)
    with st.expander(f"5b · Chấm lại (tầng 2, precision): {len(hybrid_docs)} cặp (câu hỏi, chunk) trong "
                     f"{rerank_ms:.0f} ms (~{per_chunk:.0f} ms mỗi chunk)", expanded=True):
        st.markdown(f"So sánh: hybrid search mất **{hybrid_ms:.0f} ms** cho cả kho {len(chunks)} chunk, "
                    f"còn cross-encoder mất **{rerank_ms:.0f} ms** chỉ cho {len(hybrid_docs)} chunk. "
                    "Đó là lý do không rerank toàn bộ kho.")
        st.dataframe(rerank_rows, hide_index=True)
        st.caption("▲ = được kéo lên, ▼ = bị đẩy xuống. Chỉ k dòng đầu được giữ lại để đưa cho LLM.")
        if threshold is not None:
            if refused:
                st.warning(f"Chunk đầu có điểm {reranked[0][1]:.4f}, thấp hơn mức sàn {floor:.4f}. Ở trang 05 "
                           f"và 06, app sẽ trả lời “{rag_lib.NO_ANSWER}” mà không gọi LLM.")
            else:
                st.info(f"Có {len(kept)}/{min(k, len(reranked))} chunk trong top {k} được giữ lại để đưa cho "
                        f"LLM (ngưỡng {threshold:.4f}, mức sàn {floor:.4f}).")

    # ---------- 5c · Top k trước và sau, đặt cạnh nhau ----------
    summary = []
    if expected:
        reranked_docs = [doc for doc, score in reranked]
        for name, docs_in_order in (("Trước rerank (hybrid)", hybrid_docs),
                                    ("Sau rerank", reranked_docs)):
            rank = first_rank(docs_in_order, expected)
            if rank is None:
                text = f"không có trong {len(docs_in_order)} ứng viên"
            elif rank > k:
                text = f"{rank} (ngoài top {k})"
            else:
                text = str(rank)
            summary.append({"thứ tự": name, f"hạng của '{expected}'": text})

    with st.expander(f"5c · So sánh: top {k} trước và sau rerank, đặt cạnh nhau", expanded=True):
        if summary:
            st.dataframe(summary, hide_index=True)
        left, right = st.columns(2)
        with left:
            show_results("Trước rerank (hybrid, RRF)",
                         [(row["doc"], f"{row['rrf']:.4f}") for row in fused[:k]],
                         expected, "RRF")
        with right:
            show_results(f"Sau rerank ({reranker_name.split('/')[-1]})",
                         [(doc, f"{score:.4f}") for doc, score in reranked[:k]],
                         expected, "rerank")

    # ---------- 6 · SCORE trên golden set ----------
    if golden_name == NONE:
        return
    if golden_name == RERANK_SET:
        golden_path = rag_lib.PAGE_QUESTION_SETS["04"]
    else:
        golden_path = rag_lib.GOLDEN_SETS[golden_name]
    test_sets = {golden_path.name: rag_lib.load_golden_set(golden_path)}
    if golden_path.name == "golden_set_vi.json":
        test_sets["câu hỏi kiểu từ khoá (rag_lib.KEYWORD_QUERIES_VI)"] = rag_lib.KEYWORD_QUERIES_VI

    # Mỗi câu hỏi chỉ hybrid search và rerank MỘT lần, rồi lưu lại trong dict này.
    # Nhờ vậy chấm điểm ở top 1 và top k không phải chạy cross-encoder thêm lần nữa.
    hybrid_cache, rerank_cache = {}, {}
    seconds = {"hybrid": 0.0, "rerank": 0.0}

    def hybrid_search(q, kk):
        if q not in hybrid_cache:
            t = time.perf_counter()
            first_k = rag_lib.first_stage_size(chunks, candidates)
            merged = rag_lib.reciprocal_rank_fusion(
                [store.similarity_search(q, k=first_k), index.search(q, k=first_k)], k=rrf_k)
            hybrid_cache[q] = rag_lib.to_parents(merged)[:candidates]  # F: chunk con -> chunk cha
            seconds["hybrid"] += time.perf_counter() - t
        return hybrid_cache[q][:kk]

    def hybrid_then_rerank(q, kk):
        if q not in rerank_cache:
            pool = hybrid_search(q, candidates)
            t = time.perf_counter()
            rerank_cache[q] = [doc for doc, score in rerank_with_scores(reranker, q, pool)]
            seconds["rerank"] += time.perf_counter() - t
        return rerank_cache[q][:kk]

    rows = []
    category_rows = []
    with st.spinner("Đang chấm điểm (mỗi câu hỏi phải rerank một lần, có thể mất một lúc)..."):
        for set_name, items in test_sets.items():
            for method, search in (("hybrid", hybrid_search), ("hybrid + rerank", hybrid_then_rerank)):
                at_1 = rag_lib.evaluate_retrieval(search, items, k=1)
                at_k = rag_lib.evaluate_retrieval(search, items, k=k)
                rows.append({"bộ kiểm thử": set_name, "phương pháp": method,
                             "hit rate @1": f"{at_1['hit_rate']:.2f}",
                             f"hit rate @{k}": f"{at_k['hit_rate']:.2f}",
                             "MRR": f"{at_k['mrr']:.2f}",
                             "câu hỏi bị trượt": "; ".join(at_k["misses"]) or "không có"})
                # Chỉ bộ riêng của trang có "category". Kết quả đã nằm trong cache nên không tốn thêm.
                by_group = category_mrr(search, items, k)
                if by_group:
                    category_rows.append({"phương pháp": method, **by_group})
    queries = max(len(hybrid_cache), 1)
    with st.expander("6 · SCORE: hybrid và hybrid + rerank", expanded=True):
        st.dataframe(rows, hide_index=True)
        if category_rows:
            st.markdown("**MRR theo từng nhóm câu hỏi** (càng gần 1 càng tốt)")
            st.dataframe(category_rows, hide_index=True)
            st.caption("Cách đọc: nhóm 1 phải tăng sau rerank, nhóm 2 thì giảm. Nhóm 3 gần như không "
                       "đổi, vì chunk đúng nằm quá sâu hoặc không có trong danh sách ứng viên. "
                       "Đổi sang cross-encoder khác rồi chấm lại để xem nhóm 2 có đỡ hơn không.")
        st.markdown(f"Thời gian trung bình mỗi câu hỏi: hybrid **{seconds['hybrid'] / queries * 1000:.0f} ms**, "
                    f"rerank thêm **{seconds['rerank'] / max(len(rerank_cache), 1) * 1000:.0f} ms** "
                    f"({candidates} ứng viên, model `{reranker_name}`).")
        explain_retrieval_metrics(k)
        st.caption("Rerank không tìm thêm được chunk mới: nó chỉ sắp xếp lại "
                   f"{candidates} ứng viên của tầng 1. Nếu chunk đúng không nằm trong đó thì "
                   "rerank cũng không giúp được, lúc đó cần tăng số ứng viên hoặc sửa tầng 1. "
                   "Rerank đánh đổi độ trễ để lấy độ chính xác, nên đo cả hai rồi mới quyết định dùng.")

    st.success("Thử luôn: đổi cross-encoder sang `ms-marco-MiniLM-L-6-v2` (chỉ biết tiếng Anh) "
               "và xem MRR thay đổi ra sao. Sau đó giảm số ứng viên xuống 5 và xem chunk ✅ "
               "có bị rơi khỏi danh sách ở bước 4 không.")
