"""
Data management: add and remove documents, rebuild the index, see where Qdrant keeps the vectors,
and check the golden sets against the documents (minirag/datastore.py has the logic).

GET    /api/data/overview            documents on disk, index state, Qdrant, golden set status
POST   /api/data/upload              multipart: files[], folder, overwrite -> saved files, then reindex
POST   /api/data/url                 {"url", "folder", "overwrite"} -> fetch a page into data/, then reindex
DELETE /api/data/documents?source=   move one document to var/trash/, then reindex
POST   /api/data/reindex             load data/ again and build the vector store + BM25 (background job)
GET    /api/data/qdrant              mode, URL, dashboard link and the app's collections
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
from minirag import store as vector_db

router = APIRouter(tags=["data"])


def _guard() -> None:
    job = jobs.running()
    if job and job["kind"] != "index":
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi mới sửa dữ liệu, để kết quả đo không lẫn "
                                 "tài liệu cũ và mới.")


def _fail(error: datastore.DataError):
    raise HTTPException(error.status, str(error))


def _reindex() -> dict | None:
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
        progress(f"{len(docs)} tài liệu, {len(chunks)} chunk. Đang embed chunk mới và ghi vào Qdrant...")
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

    return jobs.start_thread("index", f"index ({name})", build)


@router.post("/data/reindex")
def reindex():
    _guard()
    if jobs.running():
        raise HTTPException(409, "Đang cập nhật index rồi.")
    return {"job": _reindex()}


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


@router.get("/golden/status")
def golden_status():
    return datastore.golden_status()


class VerifyRequest(BaseModel):
    note: str = Field("", max_length=300)


@router.post("/golden/verify")
def verify(req: VerifyRequest):
    snap = datastore.mark_verified(req.note)
    return {"verified_at": snap["verified_at"], "status": datastore.golden_status()}
