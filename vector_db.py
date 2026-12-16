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
LOCAL_DIR = Path(__file__).parent / "qdrant_local"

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
    """Chỉ các collection do app này tạo (chunks_..., emb_...), không đụng collection khác."""
    names = [c.name for c in get_client().get_collections().collections]
    return [n for n in names if n.startswith(("chunks_", "emb_"))]


def list_collections() -> list[dict]:
    """Liệt kê các collection của app, mới nhất lên đầu."""
    client = get_client()
    rows = []
    for name in our_collections():
        payload = {}
        if name.startswith("chunks_"):
            first = client.retrieve(name, ids=[0], with_payload=True)
            payload = first[0].payload if first else {}
        rows.append({
            "collection": name,
            "loại": "cache embedding" if name.startswith("emb_") else "tập chunk",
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
