"""
Golden set builder (the "Golden set" screen): edit the sets in eval/golden/, let the LLM draft new
questions from the documents, try one question against the retrieval, and measure a whole set.
minirag/goldenbuild.py has the logic.

GET    /api/golden/sets                    every set: size, kind, draft/reviewed counts, status vs the documents
POST   /api/golden/sets                    {"name", "copy_from"} -> a new set golden_set_<name>.json
GET    /api/golden/sets/{file}             the questions of one set, with the evidence check per question
PUT    /api/golden/sets/{file}             {"items": [...]} -> save the whole list (old version kept in var/golden_backups/)
DELETE /api/golden/sets/{file}             delete a set made in the app (backup kept)
GET    /api/golden/sets/{file}/download    the JSON file
POST   /api/golden/generate                {"file", "sources", "count", "kinds", ...} -> LLM drafts questions (job)
POST   /api/golden/check                   {"question", "evidence" | "evidence_all"} -> where the retrieval ranks the evidence
POST   /api/golden/sets/{file}/eval        {"only_reviewed"} -> eval_cli --retrieval-only on this set (job)
"""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api import jobs
from minirag import datastore, engine, goldenbuild
from minirag.evaluation.metrics import NO_EVIDENCE_CATEGORIES, evidence_pieces

router = APIRouter(tags=["golden set"])


def _fail(error: goldenbuild.GoldenError):
    raise HTTPException(error.status, str(error))


def _generating(file: str | None = None) -> dict | None:
    job = jobs.running()
    if job and job["kind"] == "golden" and (file is None or job.get("file") == file):
        return job
    return None


def _checks(file: str) -> dict:
    """Per question: is the evidence still in the documents, does the named source exist."""
    docs = engine.documents()
    texts = {d.metadata["source"]: d.page_content.lower() for d in docs}
    status = datastore.golden_set_status(goldenbuild.path_of(file), texts,
                                         {"added": [], "changed": [], "removed": [], "no_snapshot": False})
    out: dict[str, list[str]] = {}
    for m in status["missing_source"]:
        out.setdefault(m["id"], []).append(f'tài liệu "{m["source"]}" không còn trong data/')
    for m in status["missing_evidence"]:
        out.setdefault(m["id"], []).append(f'evidence "{m["evidence"]}" không có trong tài liệu')
    return {"problems": out, "state": status["state"], "reasons": status["reasons"]}


@router.get("/golden/sets")
def list_sets():
    status = {s["file"]: s for s in datastore.golden_status()["sets"]}
    sets = [{**s, "state": status.get(s["file"], {}).get("state"), "reasons": status.get(s["file"], {}).get("reasons", [])}
            for s in goldenbuild.list_sets()]
    job = jobs.running()
    return {"sets": sets, "categories": goldenbuild.CATEGORIES, "kinds": goldenbuild.GENERATED_KINDS,
            "statuses": goldenbuild.STATUSES, "job": job if job and job["kind"] in ("golden", "eval") else None,
            "model": engine.get_profile(None)[1]["model"]}


class NewSet(BaseModel):
    name: str = Field(..., max_length=60)
    copy_from: str | None = Field(None, max_length=120)


@router.post("/golden/sets")
def create_set(req: NewSet):
    try:
        return goldenbuild.create_set(req.name, req.copy_from)
    except goldenbuild.GoldenError as error:
        _fail(error)


@router.get("/golden/sets/{file}")
def get_set(file: str):
    try:
        data = goldenbuild.load_set(file)
    except goldenbuild.GoldenError as error:
        _fail(error)
    try:
        data["check"] = _checks(file) if data["editable"] else None
    except Exception as error:  # the documents could not be loaded: still show the questions
        data["check"] = {"problems": {}, "state": None, "reasons": [f"Không kiểm tra được: {error}"]}
    data["generating"] = bool(_generating(file))
    return data


class SaveSet(BaseModel):
    items: list[dict]


@router.put("/golden/sets/{file}")
def save_set(file: str, req: SaveSet):
    if _generating(file):
        raise HTTPException(409, "LLM đang thêm câu vào bộ này. Chờ nó xong (hoặc bấm Dừng) rồi lưu, để không mất câu vừa sinh.")
    try:
        saved = goldenbuild.save_set(file, req.items)
    except goldenbuild.GoldenError as error:
        _fail(error)
    return {**saved, "check": _checks(file)}


@router.delete("/golden/sets/{file}")
def delete_set(file: str):
    if _generating(file):
        raise HTTPException(409, "LLM đang thêm câu vào bộ này.")
    try:
        return goldenbuild.delete_set(file)
    except goldenbuild.GoldenError as error:
        _fail(error)


@router.get("/golden/sets/{file}/download")
def download(file: str):
    try:
        path = goldenbuild.path_of(file)
    except goldenbuild.GoldenError as error:
        _fail(error)
    if not path.exists():
        raise HTTPException(404, "not found")
    return FileResponse(path, media_type="application/json", filename=file)


class GenerateRequest(BaseModel):
    file: str = Field(..., max_length=120)
    sources: list[str] | None = Field(None, description="documents to read; null = every document")
    count: int = Field(10, ge=1, le=100, description="questions to ask the LLM for (variants come on top)")
    kinds: list[str] = Field(default_factory=lambda: ["fact_single"])
    no_diacritics: bool = False
    english: bool = False


@router.post("/golden/generate")
def generate(req: GenerateRequest):
    job = jobs.running()
    if job:
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi sinh câu hỏi.")
    kinds = [k for k in req.kinds if k in goldenbuild.GENERATED_KINDS] or ["fact_single"]
    try:
        if not goldenbuild.load_set(req.file)["editable"]:
            raise goldenbuild.GoldenError("Không thêm được câu vào bộ câu hỏi hội thoại.")
    except goldenbuild.GoldenError as error:
        _fail(error)
    _, profile = engine.get_profile(None)
    chunks = engine.chunks(profile["strategy"], profile["size"], profile["overlap"])
    model, provider = profile["model"], profile["provider"]

    def run(progress):
        progress(f"Sinh {req.count} câu ({', '.join(kinds)}) bằng {model}, mỗi câu một lần gọi LLM...")
        stats = goldenbuild.run_generation(req.file, chunks, req.sources, req.count, kinds, provider, model,
                                           req.no_diacritics, req.english, progress=progress,
                                           should_stop=progress.stop_requested)
        reasons = "; ".join(f"{k}: {v}" for k, v in stats["reasons"].items())
        progress(("Đã dừng" if stats["stopped"] else "Xong") + f": thêm {stats['added']} câu (trạng thái draft) "
                 f"từ {stats['asked']} lần hỏi trong {stats['seconds']} s. Bỏ {stats['dropped']}"
                 + (f" ({reasons})" if reasons else "") + f", lỗi {stats['errors']}.")
        return None

    started = jobs.start_thread("golden", f"sinh golden set ({req.file})", run)
    jobs._jobs[started["job_id"]]["file"] = req.file
    return {"job": {**started, "file": req.file}}


class CheckRequest(BaseModel):
    question: str = Field(..., max_length=2000)
    evidence: str = ""
    evidence_all: list[str] | None = None
    category: str = ""


@router.post("/golden/check")
def check(req: CheckRequest):
    """Run the app's retrieval (hybrid + rerank, default profile, no LLM) on one question and say
    where the first chunk with the evidence lands. The same rule as recall@k in the eval."""
    from minirag.retrieval.pipeline import retrieve_with_threshold, short

    _, profile = engine.get_profile(None)
    item = {"evidence": req.evidence, "evidence_all": req.evidence_all, "category": req.category}
    pieces = [] if req.category in NO_EVIDENCE_CATEGORIES else evidence_pieces(item)
    found, _ = retrieve_with_threshold(req.question, engine.vector_store(profile), engine.bm25(profile),
                                       engine.reranker(profile["reranker"]), profile["candidates"], profile["rrf_k"],
                                       10, threshold=None)
    rows = []
    for rank, (doc, score) in enumerate(found, start=1):
        text = doc.page_content.lower()
        hits = [p for p in pieces if p.lower() in text]
        rows.append({"rank": rank, "label": short(doc), "source": doc.metadata.get("source", ""), "score": score,
                     "hits": hits, "preview": " ".join(doc.page_content.split())[:220]})
    first = {p: next((r["rank"] for r in rows if p in r["hits"]), None) for p in pieces}
    in5 = sum(1 for p in pieces if first[p] is not None and first[p] <= 5)
    return {"pieces": pieces, "first_rank": first, "recall@5": (in5 / len(pieces)) if pieces else None,
            "rows": rows, "k": profile["k"]}


class EvalRequest(BaseModel):
    only_reviewed: bool = False


@router.post("/golden/sets/{file}/eval")
def run_eval(file: str, req: EvalRequest):
    job = jobs.running()
    if job:
        raise HTTPException(409, f"Đang chạy {job['label']}. Chờ nó xong rồi đo.")
    try:
        data = goldenbuild.load_set(file)
    except goldenbuild.GoldenError as error:
        _fail(error)
    if not data["editable"]:
        raise HTTPException(400, "Bộ câu hỏi hội thoại đo ở màn Đánh giá (Câu hỏi nối tiếp).")
    items = data["items"]
    if req.only_reviewed:
        items = [i for i in items if i.get("status") in ("reviewed", "kept")]
        if not items:
            raise HTTPException(400, "Bộ này chưa có câu nào đã duyệt.")
        if not all(i.get("id") for i in items):
            raise HTTPException(400, "Có câu chưa có id nên không lọc được câu đã duyệt. Đặt id cho các câu đó rồi lưu lại.")
    if not any(i.get("category") not in NO_EVIDENCE_CATEGORIES and evidence_pieces(i) for i in items):
        raise HTTPException(400, "Bộ này chưa có câu nào có evidence, eval retrieval không có gì để chấm.")
    label = ("golden-" + goldenbuild.slug(file.removeprefix("golden_set_").removesuffix(".json")))[:40] or "golden"
    args = ["--retrieval-only", "--golden", str(goldenbuild.path_of(file)), "--label", label]
    if req.only_reviewed:
        args += ["--ids", ",".join(i["id"] for i in items)]
    return jobs.start("eval", args, label)
