"""
Vector DB lưu bền vững (persistent), dùng Qdrant.

VẤN ĐỀ TRƯỚC ĐÂY
-----------------
Các trang dùng InMemoryVectorStore: vector chỉ nằm trong RAM. @st.cache_resource giữ
chúng trong lúc server Streamlit còn chạy, nhưng khi tắt/chạy lại `streamlit run`,
khi bấm "Tải lại dữ liệu", hay khi sửa một file .py (Streamlit nạp lại code), cache
mất và phải embed lại hàng trăm chunk, dù dữ liệu và cách chunking không hề đổi.

GIẢI PHÁP
---------
Lưu vector vào Qdrant. Lần sau chỉ việc mở collection ra là có.

Câu hỏi quan trọng là: khi nào được DÙNG LẠI, khi nào phải EMBED LẠI?
Ta trả lời bằng "dấu vân tay" (fingerprint):

  1. Dấu vân tay của TẬP CHUNK = sha1(embedding model + nội dung + nguồn của mọi chunk).
     Mỗi tập chunk có một collection riêng trong Qdrant, tên là "chunks_<vân tay>".
     Vì vân tay tính từ CHÍNH NỘI DUNG chunk, nó tự đổi khi:
       - sửa/thêm/xoá file trong data/,
       - đổi chiến lược A–E, kích thước chunk, overlap, phạm vi tài liệu,
       - tạo thêm ngữ cảnh cho D/E (context_cache.json làm nội dung chunk đổi),
       - đổi embedding model.
     Không đổi gì thì vân tay giữ nguyên, nên mở collection cũ ra dùng ngay.

  2. Bộ nhớ đệm embedding theo TỪNG CHUNK: collection "emb_<model>" lưu
     sha1(nội dung chunk) -> vector. Khi phải xây tập chunk mới, chunk nào đã từng
     được embed (ở chiến lược khác, phạm vi khác, lần chạy trước) thì lấy lại vector,
     chỉ chunk thực sự mới mới phải embed. Ví dụ: sửa 1 file trong 20 file thì chỉ
     embed lại các chunk của file đó.

VÌ SAO QDRANT?
--------------
  - Một vector DB phổ biến, mã nguồn mở, có giao diện web CHÍNH CHỦ (dashboard) để xem
    collection và từng point (vector + payload): http://localhost:6333/dashboard
  - Chạy bằng Docker (xem lệnh bên dưới), dữ liệu nằm trong thư mục qdrant_storage/.
  - Có gói langchain-qdrant cho LangChain. Ở đây ta gọi thẳng qdrant-client vì cần tự
    đưa vector vào (để dùng lại vector cũ), và để bạn thấy rõ vector DB làm gì bên dưới.

CHẠY QDRANT (một lần, trong Terminal, ở thư mục MiniRag):
    docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \\
        -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
Lần sau chỉ cần:  docker start qdrant

Nếu Qdrant server chưa chạy, code tự chuyển sang "local mode": qdrant-client lưu dữ liệu
vào thư mục qdrant_local/ ngay trong tiến trình Python (không có dashboard). App vẫn chạy.

Thuật ngữ Qdrant: mỗi bản ghi là một "point" gồm id, vector và "payload" (dữ liệu kèm theo,
ở đây là nội dung chunk và metadata).
"""

import hashlib
import os
import threading
import time
import uuid
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

# Địa chỉ Qdrant server (đặt QDRANT_URL trong .env nếu khác).
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DASHBOARD_URL = QDRANT_URL.rstrip("/") + "/dashboard"
# Thư mục dự phòng khi không có server (local mode).
LOCAL_DIR = Path(os.getenv("MINIRAG_QDRANT_LOCAL_DIR") or Path(__file__).resolve().parent.parent / "qdrant_local")

# Gửi/đọc theo lô cho nhẹ.
BATCH = 256

# Hai trang có thể cùng lúc xây một collection; khoá này cho chúng xếp hàng.
_lock = threading.Lock()
_client = None
_mode = ""  # "server" hoặc "local"
_local_client = None  # dùng khi server trả lỗi lúc xây collection, xem get_or_build_store


def get_client() -> QdrantClient:
    """Kết nối Qdrant server một lần. Không kết nối được thì dùng local mode."""
    global _client, _mode  # "global" để gán lại biến ở cấp module
    if _client is None:
        try:
            client = QdrantClient(url=QDRANT_URL, timeout=10)
            client.get_collections()  # thử gọi một lần để chắc server đang chạy
            _client, _mode = client, "server"
        except Exception:
            _client, _mode = QdrantClient(path=str(LOCAL_DIR)), "local"
    return _client


def get_local_client() -> QdrantClient:
    """Client local mode (thư mục qdrant_local/), mở một lần rồi dùng lại."""
    global _local_client
    if _mode == "local":
        return get_client()
    if _local_client is None:
        _local_client = QdrantClient(path=str(LOCAL_DIR))
    return _local_client


def mode() -> str:
    """'server' (xem được trên dashboard) hoặc 'local' (thư mục qdrant_local/)."""
    get_client()
    return _mode


def where() -> str:
    """Một dòng cho biết dữ liệu đang nằm ở đâu, để hiển thị trên giao diện."""
    if mode() == "server":
        return f"Qdrant server {QDRANT_URL} · dashboard: {DASHBOARD_URL}"
    return (f"Qdrant local mode, thư mục {LOCAL_DIR.name}/ (không thấy server ở {QDRANT_URL}, "
            "chạy Docker rồi khởi động lại app để có dashboard)")


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def point_id(text: str) -> str:
    """Qdrant chỉ nhận id là số nguyên hoặc UUID. Ta biến sha1 của nội dung thành một UUID."""
    return str(uuid.UUID(hex=sha1(text)[:32]))


def fingerprint(chunks: list[Document], model_name: str) -> str:
    """Dấu vân tay của cả tập chunk (xem giải thích ở đầu file)."""
    h = hashlib.sha1(model_name.encode("utf-8"))
    for chunk in chunks:
        # \x00 ngăn cách các phần, để "ab"+"c" không trùng vân tay với "a"+"bc".
        h.update(b"\x00" + chunk.metadata.get("source", "").encode("utf-8"))
        h.update(b"\x00" + chunk.page_content.encode("utf-8"))
    return h.hexdigest()


def batches(items: list, size: int = BATCH):
    """Cắt một danh sách thành các lô nhỏ: [0:256], [256:512], ..."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def ensure_collection(name: str, dim: int, client: QdrantClient | None = None) -> None:
    """Tạo collection nếu chưa có. Dùng cosine, giống InMemoryVectorStore."""
    client = client or get_client()
    if not client.collection_exists(name):
        client.create_collection(
            name, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))


def count(name: str, client: QdrantClient | None = None) -> int:
    """Số point trong collection (0 nếu collection chưa có)."""
    client = client or get_client()
    if not client.collection_exists(name):
        return 0
    return client.count(name, exact=True).count


# --- Bộ nhớ đệm embedding theo từng chunk -----------------------------------------

def cache_name(model_name: str) -> str:
    return "emb_" + sha1(model_name)[:16]


def embed_with_cache(texts: list[str], embedding, model_name: str,
                     client: QdrantClient | None = None) -> tuple[list, int]:
    """Trả về vector cho từng đoạn text, chỉ embed những đoạn chưa có trong cache.
    Kết quả thứ hai là số đoạn phải embed mới."""
    client = client or get_client()
    name = cache_name(model_name)
    ids = [point_id(t) for t in texts]
    unique_ids = list(dict.fromkeys(ids))  # bỏ trùng, giữ thứ tự

    # 1. Lấy các vector đã có.
    found = {}
    if client.collection_exists(name):
        for part in batches(unique_ids):
            for point in client.retrieve(name, ids=part, with_vectors=True, with_payload=False):
                found[str(point.id)] = list(point.vector)

    # 2. Embed những đoạn còn thiếu (phần chậm) rồi lưu lại vào cache.
    text_by_id = dict(zip(ids, texts))
    missing = [i for i in unique_ids if i not in found]
    for part in batches(missing):
        vectors = embedding.embed_documents([text_by_id[i] for i in part])  # e5 tự thêm "passage: "
        ensure_collection(name, len(vectors[0]), client)
        client.upsert(name, points=[
            # payload chỉ để dễ đọc trên dashboard (100 ký tự đầu của chunk)
            models.PointStruct(id=i, vector=v, payload={"preview": text_by_id[i][:100]})
            for i, v in zip(part, vectors)])
        found.update(zip(part, vectors))

    return [found[i] for i in ids], len(missing)


# --- Vector store dùng được như InMemoryVectorStore ---------------------------------

class PersistentVectorStore:
    """Bọc một collection Qdrant, có đúng các hàm mà các trang đang dùng:
    similarity_search, similarity_search_with_score và thuộc tính .embedding.
    Nhờ vậy các trang 02–07 không phải sửa phần retrieve."""

    def __init__(self, name: str, embedding, info: dict, client: QdrantClient | None = None):
        self.name = name            # tên collection trong Qdrant
        self.embedding = embedding  # embedding model, dùng để embed câu hỏi
        self.info = info            # thông tin hiển thị: nạp lại hay vừa xây, mất bao lâu...
        self.client = client        # server hoặc local mode; None nghĩa là get_client()

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        if k <= 0 or self.info["chunks"] == 0:
            return []
        query_vector = self.embedding.embed_query(query)  # e5 tự thêm "query: "
        hits = (self.client or get_client()).query_points(self.name, query=query_vector, limit=k,
                                                          with_payload=True).points
        # Với distance=COSINE, score của Qdrant chính là cosine similarity (càng lớn càng gần),
        # giống hệt InMemoryVectorStore.
        return [(Document(page_content=hit.payload["page_content"],
                          metadata=hit.payload.get("metadata") or {}), hit.score)
                for hit in hits]

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        return [doc for doc, _ in self.similarity_search_with_score(query, k)]


def get_or_build_store(chunks: list[Document], embedding, model_name: str,
                       label: str = "") -> PersistentVectorStore:
    """Mở collection của tập chunk này nếu đã có, nếu chưa thì xây mới.

    label: mô tả dễ đọc (ví dụ "C. Theo tiêu đề | 800/100 | Tất cả file"), lưu trong payload
    để bạn nhận ra collection trên dashboard, không ảnh hưởng tới việc dùng lại.

    Nếu server Qdrant trả lỗi khi xây (ví dụ thư mục qdrant_storage/ của container đã bị xoá,
    nên server không tạo được collection mới), tập chunk này được lưu bằng local mode
    (qdrant_local/). Các store đang dùng server vẫn chạy như cũ.
    """
    try:
        return _get_or_build_store(chunks, embedding, model_name, label, get_client())
    except Exception as error:
        if mode() != "server":
            raise
        store = _get_or_build_store(chunks, embedding, model_name, label, get_local_client())
        store.info["fallback"] = (f"server Qdrant báo lỗi ({str(error).splitlines()[0][:120]}), "
                                  "nên tập chunk này được lưu bằng local mode")
        return store


def _get_or_build_store(chunks, embedding, model_name: str, label: str, client) -> PersistentVectorStore:
    start = time.perf_counter()
    name = "chunks_" + fingerprint(chunks, model_name)[:32]

    with _lock:
        # id của point là số thứ tự chunk (0, 1, 2, ...), nên đếm đủ len(chunks) point nghĩa là
        # collection đã xây xong. Nếu lần trước bị dừng giữa chừng thì đếm thiếu, ta xây lại:
        # upsert với cùng id sẽ ghi đè, không tạo bản trùng.
        if not chunks or count(name, client) == len(chunks):
            info = {"status": "loaded", "new_embeddings": 0, "chunks": len(chunks)}
        else:
            texts = [c.page_content for c in chunks]
            vectors, new = embed_with_cache(texts, embedding, model_name, client)
            ensure_collection(name, len(vectors[0]), client)
            created = time.strftime("%Y-%m-%d %H:%M")
            rows = list(enumerate(zip(chunks, vectors)))
            for part in batches(rows):
                client.upsert(name, points=[
                    models.PointStruct(
                        id=i, vector=vector,
                        # Cùng kiểu payload với langchain-qdrant: page_content + metadata.
                        payload={"page_content": chunk.page_content, "metadata": chunk.metadata,
                                 "set_label": label or "-", "model": model_name, "created": created})
                    for i, (chunk, vector) in part])
            info = {"status": "built", "new_embeddings": new, "chunks": len(chunks)}

    info["seconds"] = time.perf_counter() - start
    info["collection"] = name
    return PersistentVectorStore(name, embedding, info, client)


# --- Cấp 5: hybrid search ngay trong Qdrant (dense + sparse, gộp bằng RRF) ----------
#
# Trang 03 chạy BM25 trong bộ nhớ Python (rank_bm25) rồi tự gộp với kết quả vector. Ở đây
# Qdrant làm cả hai việc trong MỘT lần gọi:
#   * mỗi point có hai vector: vector dense của embedding model (không tên) và một sparse
#     vector tên "keywords" cho phần từ khoá;
#   * sparse vector làm từ chính tokenize() của rag_lib (nên giữ được bigram tiếng Việt):
#     mỗi token được băm thành một số nguyên (id), giá trị tính từ số lần token xuất hiện
#     (xem SPARSE_VALUES);
#   * collection bật modifier IDF cho sparse vector, nên Qdrant tự tính IDF trên toàn bộ
#     collection, giống phần IDF của BM25;
#   * Query API: một prefetch dense, một prefetch sparse, gộp bằng RRF (có trọng số nếu cần);
#   * payload có "chapter" (thư mục chương của file) để lọc theo chương NGAY TRONG query.
# Collection tên "hybrid_<vân tay>" nằm cạnh "chunks_..." và dùng lại cache embedding,
# nên xây nó không phải embed lại chunk nào đã có.

SPARSE_NAME = "keywords"
# Cách tính giá trị của sparse vector:
#   count  số lần token xuất hiện trong chunk (đúng như UPGRADE_PLAN 5.1). Qdrant nhân với IDF,
#          nên điểm là TF-IDF: không bão hoà, không phạt chunk dài.
#   bm25   phần TF của BM25 (k1 = 1,5, b = 0,75, giống rank_bm25), tính sẵn lúc index:
#          tf * (k1 + 1) / (tf + k1 * (1 - b + b * độ dài / độ dài trung bình)).
#          Nhân với IDF của Qdrant thì ra gần đúng điểm BM25.
SPARSE_VALUES = ("count", "bm25")
# Mặc định là bm25: docs/labs/05-hybrid-qdrant.md đo được count (TF-IDF) kém BM25 của Python
# khoảng 2,5 câu recall@5 khi chỉ tìm bằng từ khoá, còn bm25 cho đúng điểm của bản Python.
DEFAULT_SPARSE_VALUES = "bm25"
BM25_K1, BM25_B = 1.5, 0.75


def chapter_of(source: str) -> str:
    """Thư mục chứa file, ví dụ "chapter 04 - statistics". File nằm ngay trong data/ thì trả về ""."""
    parts = source.split("/")
    return parts[-2] if len(parts) > 1 else ""


def token_id(token: str) -> int:
    """Băm một token thành số nguyên 32 bit (Qdrant chỉ nhận id sparse là uint32).
    Băm thì không cần lưu bảng từ vựng; hai token trùng id (rất hiếm với 4 tỉ giá trị)
    chỉ làm điểm của chúng cộng vào nhau."""
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big")


def term_counts(tokens: list[str]) -> dict[int, float]:
    """{id của token: số lần xuất hiện}."""
    counts: dict[int, float] = {}
    for token in tokens:
        i = token_id(token)
        counts[i] = counts.get(i, 0.0) + 1.0
    return counts


def to_sparse(weights: dict[int, float]) -> models.SparseVector:
    ids = sorted(weights)
    return models.SparseVector(indices=ids, values=[weights[i] for i in ids])


def document_sparse_vectors(token_lists: list[list[str]], values: str = "count") -> list[models.SparseVector]:
    """Sparse vector của từng chunk (xem SPARSE_VALUES)."""
    if values not in SPARSE_VALUES:
        raise ValueError(f"sparse values must be one of {SPARSE_VALUES}")
    average = sum(len(t) for t in token_lists) / max(len(token_lists), 1)
    out = []
    for tokens in token_lists:
        counts = term_counts(tokens)
        if values == "bm25":
            norm = BM25_K1 * (1 - BM25_B + BM25_B * len(tokens) / average)
            counts = {i: tf * (BM25_K1 + 1) / (tf + norm) for i, tf in counts.items()}
        out.append(to_sparse(counts))
    return out


def chapter_filter(chapter: str | None) -> models.Filter | None:
    """Điều kiện lọc của Qdrant: chỉ các point có payload chapter = chapter."""
    if not chapter:
        return None
    return models.Filter(must=[models.FieldCondition(key="chapter", match=models.MatchValue(value=chapter))])


class QdrantHybridStore:
    """Hybrid search chạy trong Qdrant. Mỗi hàm trả về danh sách (chunk, điểm), tốt nhất trước.

    Ngoài ra nó có similarity_search / similarity_search_with_score như PersistentVectorStore
    (chỉ phần dense), nên dùng thay được ở chỗ cần một vector store."""

    def __init__(self, name: str, embedding, tokenizer, info: dict, client: QdrantClient | None = None):
        self.name = name
        self.embedding = embedding
        self.tokenizer = tokenizer  # hàm text -> list token, cùng hàm đã dùng lúc index
        self.info = info
        self.client = client
        self.last_fusion = ""       # "qdrant" hoặc "client": RRF vừa chạy ở đâu (xem hybrid_search)

    def _client(self) -> QdrantClient:
        return self.client or get_client()

    @staticmethod
    def _docs(points) -> list[tuple[Document, float]]:
        return [(Document(page_content=p.payload["page_content"], metadata=p.payload.get("metadata") or {}),
                 p.score) for p in points]

    def query_sparse(self, query: str) -> models.SparseVector:
        # Câu hỏi: giá trị là số lần token xuất hiện, giống cách rank_bm25 cộng điểm cho mỗi lần.
        return to_sparse(term_counts(self.tokenizer(query)))

    def dense_search(self, query: str, k: int = 4, chapter: str | None = None) -> list[tuple[Document, float]]:
        if k <= 0 or self.info["chunks"] == 0:
            return []
        hits = self._client().query_points(
            self.name, query=self.embedding.embed_query(query), limit=k,
            query_filter=chapter_filter(chapter), with_payload=True).points
        return self._docs(hits)

    def sparse_search(self, query: str, k: int = 4, chapter: str | None = None) -> list[tuple[Document, float]]:
        sparse = self.query_sparse(query)
        if k <= 0 or self.info["chunks"] == 0 or not sparse.indices:
            return []
        hits = self._client().query_points(
            self.name, query=sparse, using=SPARSE_NAME, limit=k,
            query_filter=chapter_filter(chapter), with_payload=True).points
        return self._docs(hits)

    def hybrid_search(self, query: str, k: int = 4, candidates: int = 20, rrf_k: int = 60,
                      weights: list[float] | None = None,
                      chapter: str | None = None) -> list[tuple[Document, float]]:
        """Một lần gọi Query API: prefetch dense + prefetch sparse, gộp bằng RRF, trả về top k.

        candidates: limit của mỗi prefetch. Qdrant chỉ gộp những gì prefetch trả về, nên limit của
                    prefetch phải >= k (hàm tự nâng lên k nếu nhỏ hơn).
        weights:    [trọng số dense, trọng số sparse], ví dụ [0.7, 0.3]. None là RRF thường.
        rrf_k:      hằng số k của RRF. Qdrant tính 1 / (k_qdrant + hạng - 1) với hạng bắt đầu từ 1,
                    còn rag_lib tính 1 / (k + hạng), nên ta gửi k_qdrant = rrf_k + 1 để hai bên ra
                    cùng một con số.
        chapter:    chỉ tìm trong một chương. Bộ lọc nằm trong từng prefetch, nên Qdrant lọc lúc
                    tìm chứ không lọc sau khi đã có kết quả.
        """
        if k <= 0 or self.info["chunks"] == 0:
            return []
        limit = max(candidates, k)
        flt = chapter_filter(chapter)
        dense = self.embedding.embed_query(query)
        sparse = self.query_sparse(query)
        prefetch = [models.Prefetch(query=dense, limit=limit, filter=flt)]
        if sparse.indices:
            prefetch.append(models.Prefetch(query=sparse, using=SPARSE_NAME, limit=limit, filter=flt))
        fusion_weights = list(weights)[:len(prefetch)] if weights else None
        rrf = models.Rrf(k=rrf_k + 1, weights=fusion_weights)
        try:
            hits = self._client().query_points(self.name, prefetch=prefetch, query=models.RrfQuery(rrf=rrf),
                                               query_filter=flt, limit=k, with_payload=True).points
            self.last_fusion = "qdrant"
        except Exception:
            if not fusion_weights:
                raise
            # Qdrant server cũ hơn 1.17 chưa có RRF có trọng số: lấy hai danh sách rồi gộp ở client,
            # bằng đúng hàm RRF mà qdrant-client dùng trong local mode (cùng công thức với server).
            from qdrant_client.hybrid.fusion import reciprocal_rank_fusion

            lists = [self._client().query_points(self.name, query=p.query, using=p.using, limit=limit,
                                                 query_filter=flt, with_payload=True).points
                     for p in prefetch]
            hits = reciprocal_rank_fusion(lists, limit=k, ranking_constant_k=rrf_k + 1, weights=fusion_weights)
            self.last_fusion = "client"
        return self._docs(hits)

    # Giống PersistentVectorStore, để chỗ nào cần vector store cũng dùng được.
    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        return self.dense_search(query, k)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        return [doc for doc, _ in self.dense_search(query, k)]


def get_or_build_hybrid_store(chunks: list[Document], embedding, model_name: str,
                              tokenizer: str = "bigram", sparse_values: str = DEFAULT_SPARSE_VALUES,
                              label: str = "") -> QdrantHybridStore:
    """Mở (hoặc xây) collection hybrid_... của tập chunk này: vector dense + sparse vector + chapter.

    tokenizer: tên trong rag_lib.TOKENIZERS. Tên tokenizer và cách tính giá trị sparse nằm trong
    vân tay, vì đổi chúng là đổi sparse vector. Server lỗi thì chuyển sang local mode như
    get_or_build_store."""
    try:
        return _get_or_build_hybrid(chunks, embedding, model_name, tokenizer, sparse_values, label, get_client())
    except Exception as error:
        if mode() != "server":
            raise
        store = _get_or_build_hybrid(chunks, embedding, model_name, tokenizer, sparse_values, label,
                                     get_local_client())
        store.info["fallback"] = (f"server Qdrant báo lỗi ({str(error).splitlines()[0][:120]}), "
                                  "nên tập chunk này được lưu bằng local mode")
        return store


def _get_or_build_hybrid(chunks, embedding, model_name, tokenizer_name, sparse_values, label, client):
    from minirag.retrieval.keyword import make_tokenizer  # import ở đây để tránh import vòng

    start = time.perf_counter()
    tokenizer = make_tokenizer(tokenizer_name)
    name = "hybrid_" + sha1(fingerprint(chunks, model_name) + f"|{tokenizer_name}|{sparse_values}")[:32]

    with _lock:
        if not chunks or count(name, client) == len(chunks):
            info = {"status": "loaded", "new_embeddings": 0, "chunks": len(chunks)}
        else:
            texts = [c.page_content for c in chunks]
            vectors, new = embed_with_cache(texts, embedding, model_name, client)
            sparse = document_sparse_vectors([tokenizer(t) for t in texts], sparse_values)
            if client.collection_exists(name):  # lần trước bị dừng giữa chừng: xây lại từ đầu
                client.delete_collection(name)
            client.create_collection(
                name,
                vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
                # modifier IDF: Qdrant tự đếm mỗi token nằm trong bao nhiêu chunk và nhân IDF vào điểm.
                sparse_vectors_config={SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)})
            if mode() == "server" and client is get_client():
                # Index cho trường chapter, để lọc theo chương nhanh trên server (local mode không cần).
                client.create_payload_index(name, "chapter", models.PayloadSchemaType.KEYWORD)
            created = time.strftime("%Y-%m-%d %H:%M")
            rows = list(enumerate(zip(chunks, vectors, sparse)))
            for part in batches(rows):
                client.upsert(name, points=[
                    models.PointStruct(
                        id=i, vector={"": vector, SPARSE_NAME: sp},
                        payload={"page_content": chunk.page_content, "metadata": chunk.metadata,
                                 "chapter": chapter_of(chunk.metadata.get("source", "")),
                                 "set_label": label or "-", "model": model_name, "tokenizer": tokenizer_name,
                                 "sparse_values": sparse_values, "created": created})
                    for i, (chunk, vector, sp) in part])
            info = {"status": "built", "new_embeddings": new, "chunks": len(chunks)}

    info["seconds"] = time.perf_counter() - start
    info["collection"] = name
    info["tokenizer"] = tokenizer_name
    info["sparse_values"] = sparse_values
    return QdrantHybridStore(name, embedding, tokenizer, info, client)


def describe(info: dict) -> str:
    """Một dòng tiếng Việt cho biết store vừa được nạp hay vừa xây."""
    note = f"; {info['fallback']}" if info.get("fallback") else ""
    if info["status"] == "loaded":
        return f"nạp từ Qdrant ({info['seconds']:.2f} s, không embed lại{note})"
    reused = info["chunks"] - info["new_embeddings"]
    return (f"xây mới ({info['seconds']:.1f} s): embed {info['new_embeddings']} chunk mới, "
            f"dùng lại {reused} vector có sẵn{note}")


# --- Quản lý (hiển thị ở trang 02) -------------------------------------------------

def our_collections() -> list[str]:
    """Chỉ các collection do app này tạo (chunks_..., hybrid_..., emb_...), không đụng collection khác."""
    names = [c.name for c in get_client().get_collections().collections]
    return [n for n in names if n.startswith(("chunks_", "hybrid_", "emb_"))]


def list_collections() -> list[dict]:
    """Liệt kê các collection của app, mới nhất lên đầu."""
    client = get_client()
    rows = []
    for name in our_collections():
        payload = {}
        if name.startswith(("chunks_", "hybrid_")):
            first = client.retrieve(name, ids=[0], with_payload=True)
            payload = first[0].payload if first else {}
        kind = {"emb_": "cache embedding", "chunks_": "tập chunk",
                "hybrid_": "tập chunk + sparse vector (hybrid)"}[name.split("_")[0] + "_"]
        rows.append({
            "collection": name,
            "loại": kind,
            "mô tả": payload.get("set_label", ""),
            "số vector": count(name),
            "tạo lúc": payload.get("created", ""),
        })
    return sorted(rows, key=lambda r: r["tạo lúc"], reverse=True)


def reset() -> None:
    """Xoá mọi collection của app (lần sau sẽ embed lại từ đầu)."""
    client = get_client()
    with _lock:
        for name in our_collections():
            client.delete_collection(name)
