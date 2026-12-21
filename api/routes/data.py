"""
Data management: add and remove documents, rebuild the index, see where Qdrant keeps the vectors,
and check the golden sets against the documents (minirag/datastore.py has the logic).

GET    /api/data/overview            documents on disk, index state, Qdrant, golden set status
POST   /api/data/upload              multipart: files[], folder, overwrite -> saved files, then reindex
POST   /api/data/url                 {"url", "folder", "overwrite"} -> fetch a page into data/, then reindex
DELETE /api/data/documents?source=   move one document to var/trash/, then reindex
GET    /api/data/document?source=    the raw text of one document (for the editor)
PUT    /api/data/document            {"source", "text", "new_source", "sha1"} -> save an edit, rename or move
POST   /api/data/document            {"name", "folder", "text"} -> a new document written in the app
GET    /api/data/trash               deleted documents and old versions kept by edits
POST   /api/data/trash/restore       {"item", "overwrite"} -> put a file back into data/
DELETE /api/data/trash?item=         delete one trash file for good (no item: empty the trash)
POST   /api/data/reindex             {"mode": "update" | "rebuild" | "reembed"} build the vector store + BM25 (job)
GET    /api/data/qdrant              mode, URL, dashboard link and the app's collections
DELETE /api/data/qdrant/collections/{name}?where=   drop a collection the app does not use now
GET    /api/data/graph               lesson 11 graph: which documents are in the entity graph, chunk by chunk
POST   /api/data/graph/extract       {"sources": [...] or null} -> LLM extraction of the missing chunks (job)
POST   /api/data/graph/build         build the graph from the extraction cache now (job), stats in GET /data/graph
GET    /api/golden/status            golden set status (also shown as a warning on the Đánh giá screen)
POST   /api/golden/verify            "Đánh dấu đã cập nhật": record the documents as checked now

Changing data/ is refused while an eval job runs: the eval would read half old, half new documents.
"""

import hashlib
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from api import jobs
from minirag import datastore, engine
from minirag.common import PROJECT_DIR
from minirag import store as vector_db

router = APIRouter(tags=["data"])


def _guard() -> None:
    job = jobs.running()
    if job and job["kind"] not in ("index", "graph"):  # extraction reads its own copy of the chunks
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi mới sửa dữ liệu, để kết quả đo không lẫn "
                                 "tài liệu cũ và mới.")


def _fail(error: datastore.DataError):
    raise HTTPException(error.status, str(error))


REINDEX_MODES = {
    "update": "cập nhật index",            # embed only the chunks that are new (the usual case)
    "rebuild": "build lại collection",     # drop the collection of the current chunks, fill it again from the embedding cache
    "reembed": "embed lại toàn bộ",        # also drop the cached vectors of these chunks: every chunk goes through the model again
}


def _drop_current(profile: dict, chunks, reembed: bool, progress) -> None:
    """rebuild/reembed: remove the collection of these chunks (and their cached vectors) everywhere
    the app keeps vectors, so get_or_build_store has to write them again."""
    name = "chunks_" + vector_db.fingerprint(chunks, profile["embedding"])[:32]
    clients = [vector_db.get_client()]
    if vector_db.mode() == "server" and vector_db._local_client is not None:
        clients.append(vector_db._local_client)
    for client in clients:
        if client.collection_exists(name):
            client.delete_collection(name)
            progress(f"Đã xoá collection {name}.")
        cache = vector_db.cache_name(profile["embedding"])
        if reembed and client.collection_exists(cache):
            ids = list(dict.fromkeys(vector_db.point_id(c.page_content) for c in chunks))
            for part in vector_db.batches(ids):
                client.delete(cache, points_selector=vector_db.models.PointIdsList(points=part))
            progress(f"Đã bỏ {len(ids)} vector của các chunk này khỏi cache embedding {cache}.")


def _reindex(mode: str = "update") -> dict | None:
    """Forget what was built from data/ and rebuild it in the background (None if a job is running:
    the next question then loads the new documents by itself)."""
    engine.forget_data()
    if jobs.running():
        return None
    name, profile = engine.get_profile(None)

    def build(progress):
        start = time.perf_counter()
        progress("Đọc lại tài liệu trong data/...")
        docs = engine.documents()
        chunks = engine.chunks(profile["strategy"], profile["size"], profile["overlap"])
        if mode != "update":
            _drop_current(profile, chunks, mode == "reembed", progress)
        progress(f"{len(docs)} tài liệu, {len(chunks)} chunk. Đang embed chunk mới và ghi vào Qdrant..."
                 + (f" (embed lại {len(chunks)} chunk, khá lâu)" if mode == "reembed" else ""))
        try:
            store = engine.vector_store(profile)
        except RuntimeError as error:
            if "already accessed" not in str(error):
                raise
            # Qdrant local mode: only one process may open qdrant_local/.
            raise RuntimeError(f"Thư mục {vector_db.LOCAL_DIR.name}/ đang bị một tiến trình khác mở (app Học RAG, hoặc "
                               "một ./start_app.sh khác). Tắt tiến trình đó rồi bấm Cập nhật index lại. Chạy Qdrant "
                               "server (Docker) thì không bị giới hạn này.") from None
        info = store.info
        progress(f"Vector store: {vector_db.describe(info)}")
        engine.bm25(profile)
        progress(f"Xong BM25. Tổng cộng {time.perf_counter() - start:.1f} s.")
        return None

    return jobs.start_thread("index", f"{REINDEX_MODES[mode]} ({name})", build)


class ReindexRequest(BaseModel):
    mode: str = Field("update", pattern="^(update|rebuild|reembed)$")


@router.post("/data/reindex")
def reindex(req: ReindexRequest | None = None):
    _guard()
    job = jobs.running()
    if job:
        raise HTTPException(409, "Đang cập nhật index rồi." if job["kind"] == "index" else
                            f"Đang chạy {job['label']}. Chờ nó xong (hoặc bấm Dừng) rồi cập nhật index.")
    return {"job": _reindex(req.mode if req else "update")}


@router.post("/data/upload")
async def upload(files: list[UploadFile] = File(...), folder: str = Form(""), overwrite: bool = Form(False)):
    _guard()
    saved, errors = [], []
    for f in files:
        try:
            saved.append(datastore.save_document(f.filename or "", await f.read(), folder, overwrite))
        except datastore.DataError as error:
            errors.append({"file": f.filename, "error": str(error), "status": error.status})
        except Exception as error:  # a broken PDF or Word file
            errors.append({"file": f.filename, "error": f"Không đọc được file: {type(error).__name__}: {error}",
                           "status": 400})
    job = _reindex() if saved else None
    return {"saved": saved, "errors": errors, "job": job}


class UrlRequest(BaseModel):
    url: str = Field(..., max_length=2000)
    folder: str = Field("", max_length=200)
    overwrite: bool = False


@router.post("/data/url")
def from_url(req: UrlRequest):
    _guard()
    try:
        saved = datastore.import_url(req.url, req.folder, req.overwrite)
    except datastore.DataError as error:
        _fail(error)
    return {"saved": [saved], "errors": [], "job": _reindex()}


@router.delete("/data/documents")
def delete_document(source: str):
    _guard()
    try:
        removed = datastore.remove_document(source)
    except datastore.DataError as error:
        _fail(error)
    return {"removed": removed, "job": _reindex()}


@router.get("/data/document")
def read_document(source: str):
    try:
        return datastore.read_document(source)
    except datastore.DataError as error:
        _fail(error)


class EditRequest(BaseModel):
    source: str = Field(..., max_length=500)
    text: str
    new_source: str | None = Field(None, max_length=500)
    sha1: str | None = Field(None, max_length=40, description="sha1 of the text the editor opened")


@router.put("/data/document")
def edit_document(req: EditRequest):
    _guard()
    try:
        saved = datastore.write_document(req.source, req.text, req.new_source, req.sha1)
    except datastore.DataError as error:
        _fail(error)
    job = _reindex() if saved["changed"] or saved["moved"] else None
    return {"saved": saved, "job": job}


class CreateRequest(BaseModel):
    name: str = Field(..., max_length=200)
    folder: str = Field("", max_length=200)
    text: str
    overwrite: bool = False


@router.post("/data/document")
def create_document(req: CreateRequest):
    _guard()
    try:
        saved = datastore.create_document(req.name, req.folder, req.text, req.overwrite)
    except datastore.DataError as error:
        _fail(error)
    return {"saved": [saved], "errors": [], "job": _reindex()}


@router.get("/data/trash")
def trash():
    items = datastore.trash_items()
    return {"items": items, "where": datastore._shown(datastore.TRASH_DIR), "bytes": sum(i["bytes"] for i in items)}


class RestoreRequest(BaseModel):
    item: str = Field(..., max_length=600)
    overwrite: bool = False


@router.post("/data/trash/restore")
def restore(req: RestoreRequest):
    _guard()
    try:
        restored = datastore.restore(req.item, req.overwrite)
    except datastore.DataError as error:
        _fail(error)
    return {"restored": restored, "job": _reindex()}


@router.delete("/data/trash")
def purge(item: str | None = None):
    """Delete for good (the app asks first). Without item: the whole trash."""
    try:
        return {"deleted": datastore.purge(item)}
    except datastore.DataError as error:
        _fail(error)


def _index_state(disk: dict[str, str]) -> dict:
    """Does the API answer from the documents on disk? fresh / stale / not_loaded / building."""
    job = jobs.running()
    if job and job["kind"] == "index":
        return {"state": "building", "job": job}
    _, profile = engine.get_profile(None)
    with engine._lock:
        docs = engine._cache.get(("docs",))
    if docs is None or engine.loaded_store(profile) is None:
        return {"state": "not_loaded"}
    loaded = {d.metadata["source"]: hashlib.sha1(d.page_content.encode("utf-8")).hexdigest() for d in docs}
    added = sorted(s for s in disk if s not in loaded)
    removed = sorted(s for s in loaded if s not in disk)
    changed = sorted(s for s in disk if s in loaded and loaded[s] != disk[s])
    return {"state": "stale" if added or removed or changed else "fresh", "added": added, "removed": removed,
            "changed": changed}


def qdrant_info() -> dict:
    """Where the vectors are: the server (with its dashboard) or local mode (qdrant_local/)."""
    mode = vector_db.mode()
    out = {"mode": mode, "url": vector_db.QDRANT_URL, "dashboard": vector_db.DASHBOARD_URL,
           "local_dir": vector_db.LOCAL_DIR.name, "where": vector_db.where(), "active": None, "collections": []}
    _, profile = engine.get_profile(None)
    store = engine.loaded_store(profile)
    if store is not None:
        on_server = mode == "server" and not store.info.get("fallback")
        out["active"] = {"collection": store.name, "on_server": on_server, "chunks": store.info.get("chunks"),
                         "fallback": store.info.get("fallback"),
                         "link": f"{vector_db.DASHBOARD_URL}#/collections/{store.name}" if on_server else None}
    elif mode == "server":
        # Not loaded yet: the collection the default profile will use (its name comes from the chunks).
        chunks = engine.chunks(profile["strategy"], profile["size"], profile["overlap"])
        name = "chunks_" + vector_db.fingerprint(chunks, profile["embedding"])[:32]
        exists = vector_db.get_client().collection_exists(name)
        out["active"] = {"collection": name, "on_server": exists, "chunks": len(chunks), "fallback": None,
                         "expected": True, "link": f"{vector_db.DASHBOARD_URL}#/collections/{name}" if exists else None}
    clients = [("server" if mode == "server" else "local", vector_db.get_client())]
    if mode == "server" and vector_db._local_client is not None:  # some stores fell back to local mode
        clients.append(("local", vector_db._local_client))
    for where, client in clients:
        try:
            names = [c.name for c in client.get_collections().collections]
        except Exception as error:
            out.setdefault("errors", []).append(f"{where}: {type(error).__name__}: {str(error)[:200]}")
            continue
        for name in names:
            if not name.startswith(("chunks_", "hybrid_", "emb_")):
                continue
            try:
                points = client.count(name, exact=True).count
            except Exception:
                points = None
            out["collections"].append({
                "name": name, "where": where, "points": points,
                "kind": {"emb": "cache embedding", "chunks": "tập chunk", "hybrid": "chunk + sparse"}[name.split("_")[0]],
                "active": bool(out["active"]) and out["active"]["collection"] == name,
                "link": f"{vector_db.DASHBOARD_URL}#/collections/{name}" if where == "server" else None})
    return out


@router.get("/data/qdrant")
def qdrant():
    return qdrant_info()


@router.delete("/data/qdrant/collections/{name}")
def drop_collection(name: str, where: str = "server"):
    """Drop a collection of this app that the agent does not use now (an old set of chunks, another
    chunk size from the lessons). The embedding cache (emb_...) is kept: dropping it would make every
    later build embed again. A dropped chunk set is rebuilt from that cache when something needs it."""
    if not name.startswith(("chunks_", "hybrid_")):
        raise HTTPException(400, "App chỉ xoá collection chunks_... hoặc hybrid_... do nó tạo ra. "
                                 "Cache embedding (emb_...) được giữ để lần build sau không phải embed lại.")
    info = qdrant_info()
    if info["active"] and info["active"]["collection"] == name:
        raise HTTPException(409, "Agent đang dùng collection này. Muốn làm lại nó thì dùng Build lại collection.")
    job = jobs.running()
    if job and job["kind"] in ("index", "eval"):
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi xoá.")
    client = vector_db._local_client if where == "local" and vector_db.mode() == "server" else vector_db.get_client()
    if client is None or not client.collection_exists(name):
        raise HTTPException(404, f"Không thấy collection {name}.")
    client.delete_collection(name)
    return {"deleted": name, "qdrant": qdrant_info()}


@router.get("/data/overview")
def overview():
    disk = datastore.document_hashes()
    index = _index_state(disk)
    try:
        q = qdrant_info()
    except Exception as error:
        q = {"mode": "error", "error": f"{type(error).__name__}: {str(error)[:300]}", "url": vector_db.QDRANT_URL,
             "dashboard": vector_db.DASHBOARD_URL, "collections": []}
    return {"files": datastore.files(), "folders": datastore.folders(), "upload_types": sorted(datastore.UPLOAD_TYPES),
            "max_mb": datastore.MAX_BYTES // 1024 // 1024, "index": index, "qdrant": q,
            "golden": datastore.golden_status()}


# --- GraphRAG (lesson 11): which documents are in the entity graph ------------------------------

def _graph_overview() -> dict:
    from minirag import graphrag

    _, profile = engine.get_profile(None)
    chunks = engine.chunks(profile["strategy"], profile["size"], profile["overlap"])
    rows = graphrag.status_by_source(chunks)
    job = jobs.running()
    total = sum(r["chunks"] for r in rows.values())
    done = sum(r["extracted"] for r in rows.values())
    return {"model": graphrag.EXTRACT_MODEL, "strategy": f"{profile['strategy']} {profile['size']}/{profile['overlap']}",
            "chunks": total, "extracted": done,
            "documents": [{"source": s, **r, "state": "full" if r["extracted"] == r["chunks"] else
                           "partial" if r["extracted"] else "none"} for s, r in sorted(rows.items())],
            "job": job if job and job["kind"] == "graph" else None}


_built: dict = {}   # stats of the last graph build: {"stamp": ..., "stats": {...}, "built_at": ...}


def _graph_stats() -> dict | None:
    """Stats of the graph the chat would use now, when it was built since the extraction cache last grew."""
    if _built.get("stamp") != engine._graph_stamp():
        return None
    return {**_built["stats"], "built_at": _built["built_at"], "seconds": _built["seconds"],
            "export": _built.get("export")}


@router.get("/data/graph")
def graph_overview():
    return {**_graph_overview(), "built": _graph_stats()}


@router.post("/data/graph/build")
def graph_build():
    """Build the entity graph from the extraction cache now (no LLM call): the chat's Graph search
    would build it at the next question anyway, this shows how big it is and writes graph.json."""
    from minirag import graphrag

    job = jobs.running()
    if job:
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi build graph.")
    _, profile = engine.get_profile(None)

    def run(progress):
        start = time.perf_counter()
        progress("Đọc cache trích xuất, dựng graph (networkx) và embed tên các entity chưa có vector...")
        stamp = engine._graph_stamp()
        index = engine.graph_index(profile)
        stats = graphrag.graph_stats(index.graph)
        progress(f"{stats['nodes']} entity, {stats['edges']} quan hệ, {stats['components']} cụm rời nhau.")
        export = graphrag.export_graph(index.graph)
        seconds = round(time.perf_counter() - start, 1)
        _built.update(stamp=stamp, built_at=time.strftime("%Y-%m-%dT%H:%M:%S"), seconds=seconds,
                      export=export.relative_to(PROJECT_DIR).as_posix() if export.is_relative_to(PROJECT_DIR) else str(export),
                      stats={k: v for k, v in stats.items() if k != "types"} | {"types": dict(stats["types"])})
        progress(f"Xong trong {seconds} s. Graph lưu ra {_built['export']} (mở được bằng Gephi).")
        return None

    return {"job": jobs.start_thread("graph", "build graph", run)}


class GraphExtractRequest(BaseModel):
    sources: list[str] | None = Field(default=None, description="documents to extract; null = every document")


@router.post("/data/graph/extract")
def graph_extract(req: GraphExtractRequest):
    """Let the LLM read the chunks that are not in the graph yet (one call per chunk, slow on a local
    model). The job can be stopped between chunks; what is done stays in the cache."""
    from minirag import graphrag

    job = jobs.running()
    if job:
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi mới trích xuất graph.")
    _, profile = engine.get_profile(None)
    chunks = engine.chunks(profile["strategy"], profile["size"], profile["overlap"])
    if req.sources:
        wanted = set(req.sources)
        chunks = [c for c in chunks if c.metadata.get("source") in wanted]
    todo = graphrag.missing_chunks(chunks, graphrag.EXTRACT_MODEL)
    if not todo:
        raise HTTPException(400, "Các tài liệu này đã có đủ trong graph.")
    label = f"trích xuất graph ({len(todo)} chunk)"

    def run(progress):
        progress(f"{len(todo)} chunk cần LLM đọc ({graphrag.EXTRACT_MODEL}, khoảng 11 giây mỗi chunk).")
        llm = graphrag.extraction_llm("ollama", graphrag.EXTRACT_MODEL)
        from minirag.retrieval.pipeline import short
        stats = graphrag.extract_all(
            todo, llm, graphrag.EXTRACT_MODEL, should_stop=progress.stop_requested,
            on_progress=lambda d, t, c, s: progress(f"[{d}/{t}] {s:.1f} s  {short(c)}"))
        progress(("Đã dừng" if stats["stopped"] else "Xong") +
                 f": {stats['extracted']}/{stats['todo']} chunk trong {stats['seconds'] / 60:.1f} phút, "
                 f"{stats['errors']} lỗi. Graph được build lại ở câu hỏi tiếp theo.")
        return None

    return {"job": jobs.start_thread("graph", label, run)}


@router.get("/golden/status")
def golden_status():
    return datastore.golden_status()


class VerifyRequest(BaseModel):
    note: str = Field("", max_length=300)


@router.post("/golden/verify")
def verify(req: VerifyRequest):
    snap = datastore.mark_verified(req.note)
    return {"verified_at": snap["verified_at"], "status": datastore.golden_status()}
