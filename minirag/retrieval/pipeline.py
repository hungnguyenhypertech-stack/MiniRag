"""
The retrieval pipeline the pages and the agent use: hybrid fusion with details,
rerank with scores, threshold (was the non-UI part of app_03, app_04, app_05).
"""

from minirag.chunking import is_parent_child, parent_of, reading_order
from minirag.retrieval.rerank import (
    CHILD_CANDIDATE_FACTOR,
    apply_rerank_threshold,
    finish_ranking,
    first_stage_size,
)


def search_units(store, chunks, question: str, k: int) -> list[tuple]:
    """Top k (chunk, cosine) bằng vector search. Với F: tìm trên chunk con, đổi mỗi chunk con
    thành chunk cha, bỏ chunk cha trùng. Điểm của chunk cha là điểm của chunk con tốt nhất."""
    if not is_parent_child(chunks):
        return store.similarity_search_with_score(question, k=k)
    hits = store.similarity_search_with_score(question, k=k * CHILD_CANDIDATE_FACTOR)
    out, seen = [], set()
    for doc, score in hits:
        parent = parent_of(doc)
        if parent.metadata.get("parent_id") not in seen:
            seen.add(parent.metadata.get("parent_id"))
            out.append((parent, score))
    return out[:k]

def first_rank_containing(results, expected: str):
    """Vị trí (1, 2, ...) của chunk đầu tiên trong kết quả có chứa đoạn chữ cần có, hoặc None."""
    for rank, (doc, score) in enumerate(results, start=1):
        if expected.lower() in doc.page_content.lower():
            return rank
    return None

def fuse_with_details(vector_results, bm25_results, rrf_k: int, graph_results=None) -> list[dict]:
    """Reciprocal Rank Fusion, giữ lại mọi con số để trang có thể hiển thị.

    Chunk có mặt trong danh sách nào thì nhận 1 / (rrf_k + hạng) điểm từ danh sách đó.
    Kết quả giống reciprocal_rank_fusion, chỉ khác là hàm kia chỉ trả về các chunk.
    graph_results (bài 11, tuỳ chọn) là danh sách thứ ba từ graph search, gộp theo cùng cách.
    """
    lists = [("vector", vector_results), ("bm25", bm25_results)]
    if graph_results is not None:
        lists.append(("graph", graph_results))
    rows = {}  # nội dung chunk -> một dòng gồm các hạng và điểm của nó
    for method, results in lists:
        for rank, (doc, score) in enumerate(results, start=1):
            # setdefault: lấy dòng của chunk này, hoặc tạo mới ở lần đầu gặp.
            row = rows.setdefault(doc.page_content, {
                "doc": doc,
                "vector rank": None, "vector score": None, "vector points": 0.0,
                "bm25 rank": None, "bm25 score": None, "bm25 points": 0.0,
            })
            row.setdefault(f"{method} points", 0.0)
            row[f"{method} rank"] = rank
            row[f"{method} score"] = score
            row[f"{method} points"] = 1.0 / (rrf_k + rank)
    for row in rows.values():
        row["rrf"] = row["vector points"] + row["bm25 points"] + row.get("graph points", 0.0)
    # sorted(..., reverse=True): tổng điểm cao nhất đứng đầu.
    return sorted(rows.values(), key=lambda row: row["rrf"], reverse=True)

def fused_units(fused: list[dict], chunks) -> list[dict]:
    """Chiến lược F (parent-child): đổi mỗi dòng chunk con thành chunk cha của nó, bỏ chunk cha
    trùng, giữ các con số (hạng, điểm RRF) của chunk con xếp cao nhất. Chiến lược khác thì
    trả về nguyên danh sách."""
    if not is_parent_child(chunks):
        return fused
    out, seen = [], set()
    for row in fused:
        parent_id = row["doc"].metadata.get("parent_id")
        if parent_id in seen:
            continue
        seen.add(parent_id)
        out.append(dict(row, doc=parent_of(row["doc"])))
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
        "Chỉ train trên tiếng Anh (mặc định cũ trong py). Khoảng 90 MB. "
        "Chọn model này để xem rerank bằng một model không hiểu tiếng Việt thì kết quả ra sao.",
}

def rerank_with_scores(model, question: str, docs) -> list[tuple]:
    """Chấm điểm từng cặp (câu hỏi, chunk) rồi sắp xếp lại, điểm cao nhất đứng đầu.

    Giống Reranker.rerank, nhưng trả về cả điểm để trang hiển thị.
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

def cached_reading_order(index):
    """Mọi chunk (hoặc chunk cha, với F) theo thứ tự đọc, để tìm chunk liền kề.
    Tính một lần rồi gắn vào chính BM25 index, vì index đã được cache theo tập chunk."""
    if getattr(index, "reading_order", None) is None:
        index.reading_order = reading_order(index.chunks)
    return index.reading_order

def retrieve(question, store, index, reranker, candidates: int, rrf_k: int, k: int, graph=None):
    """Hybrid search lấy ứng viên, rồi rerank (nếu có), giữ top k. Giống trang 04.
    Trả về danh sách (chunk, nhãn điểm dạng chữ), ví dụ "rerank 0.812".
    graph (bài 11, tuỳ chọn): thêm graph search làm danh sách ứng viên thứ ba."""
    found, _ = retrieve_with_threshold(question, store, index, reranker, candidates, rrf_k, k, graph=graph)
    return found

def retrieve_with_threshold(question, store, index, reranker, candidates: int, rrf_k: int, k: int,
                            threshold: float | None = None, floor: float | None = None,
                            mmr: float | None = None, neighbours: bool = False,
                            graph=None, graph_hops: int = 1):
    """Giống retrieve(), thêm ngưỡng điểm rerank (apply_rerank_threshold).

    Trả về (found, refused). Khi refused là True thì found rỗng: chunk đầu có điểm dưới mức
    sàn, nên trang trả lời NO_ANSWER mà không gọi LLM. Không rerank hoặc không đặt
    ngưỡng thì refused luôn là False.

    Chiến lược F (parent-child): mỗi chunk con tìm được đổi thành chunk cha, chunk cha trùng
    bị bỏ, rồi mới rerank. Hai bước tuỳ chọn sau rerank (cấp 4.3 trong UPGRADE_PLAN):
    mmr là λ của MMR (None là tắt), neighbours=True ghép thêm chunk liền kề khi chunk bị cắt
    ngang câu.

    graph (bài 11, tuỳ chọn) là một minirag.graphrag.GraphIndex. Khi có graph, graph search thành
    danh sách ứng viên thứ ba, gộp với vector và BM25 bằng RRF TRƯỚC khi rerank: reranker vẫn chấm
    mọi chunk mà graph kéo vào, nên chunk nhiễu bị loại như mọi chunk khác. graph=None thì không đổi gì."""
    first_k = first_stage_size(index.chunks, candidates)  # F: lấy nhiều chunk con hơn
    bm25_results = index.search_with_scores(question, k=first_k)
    vector_results = store.similarity_search_with_score(question, k=first_k)
    graph_results = graph.search(question, k=first_k, hops=graph_hops)[0] if graph is not None else None
    # F: chunk con -> chunk cha, bỏ trùng, rồi mới rerank. Chiến lược khác giữ nguyên.
    fused = fused_units(fuse_with_details(vector_results, bm25_results, rrf_k, graph_results),
                        index.chunks)[:candidates]
    hybrid_docs = [row["doc"] for row in fused]
    order = cached_reading_order(index) if neighbours else None
    if reranker is None:
        found = [(doc, row["rrf"]) for doc, row in zip(hybrid_docs, fused)]
        if mmr is not None or neighbours:
            found = finish_ranking(found, order, mmr, k)
        return [(doc, f"RRF {score:.4f}") for doc, score in found][:k], False
    reranked = rerank_with_scores(reranker, question, hybrid_docs)
    if mmr is not None or neighbours:
        reranked = finish_ranking(reranked, order, mmr, k)
    reranked = reranked[:k]
    refused = False
    if threshold is not None:
        reranked, refused = apply_rerank_threshold(reranked, threshold, floor)
    return [(doc, f"rerank {score:.3f}") for doc, score in reranked], refused
