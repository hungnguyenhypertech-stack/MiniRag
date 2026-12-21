"""
Evaluation: golden-set runs from eval_cli.py, page 06 and the Studio, side by side.

GET  /api/eval/runs               list with the main numbers
GET  /api/eval/runs/{id}          one run: config, totals, per-tag numbers, per-question rows
GET  /api/eval/compare?a=..&b=..  two runs: deltas, per-tag deltas, questions that changed, noise band
POST /api/eval/runs               start a run in the background (eval_cli.py), returns a job
GET  /api/jobs, /api/jobs/{id}    follow background jobs
GET  /api/golden                  the golden set (for the Studio's question list)
"""



from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api import jobs
from api.serialize import row
from minirag import runstore
from minirag.common import GOLDEN_DIR, load_golden_set

router = APIRouter(tags=["evaluation"])

GOLDEN = GOLDEN_DIR / "golden_set_all_vi.json"
HEADLINE = ["raw.recall@5", "recall@5", "mrr", "ndcg@10", "hit@k", "refused.not_in_docs", "refused.answerable", "faithfulness",
            "relevance", "coverage", "selective_accuracy", "correct_rate", "llm_calls", "graph_s", "total_s"]
# Metrics where a smaller number is better (for the colour of a delta).
LOWER_IS_BETTER = {"refused.answerable", "llm_calls", "graph_s", "total_s", "hybrid_ms", "rerank_ms", "peak_rss_mb",
                   "false_refusals", "retries"}


@router.get("/eval/runs")
def list_eval_runs(limit: int = 200, mode: str | None = None, source: str | None = None):
    where, args = [], []
    if mode:
        where.append("mode = ?"); args.append(mode)
    if source:
        where.append("source = ?"); args.append(source)
    sql = ("SELECT eval_run_id, created_at, source, label, mode, config_json, config_hash, golden_set, questions,"
           " totals_json, file, status FROM eval_runs" + (" WHERE " + " AND ".join(where) if where else "")
           + " ORDER BY created_at DESC LIMIT ?")
    out = []
    for r in runstore.connect().execute(sql, args + [limit]):
        item = row(r)
        item["headline"] = {k: item["totals"].get(k) for k in HEADLINE if item["totals"].get(k) is not None}
        item.pop("totals")
        out.append(item)
    return {"runs": out, "headline": HEADLINE, "lower_is_better": sorted(LOWER_IS_BETTER)}


def _load(eval_run_id: str) -> dict:
    conn = runstore.connect()
    r = conn.execute("SELECT * FROM eval_runs WHERE eval_run_id = ?", (eval_run_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "eval run not found")
    run = row(r)
    run["items"] = [row(i) for i in conn.execute("SELECT * FROM eval_items WHERE eval_run_id = ? ORDER BY seq",
                                                  (eval_run_id,))]
    return run


@router.get("/eval/runs/{eval_run_id}")
def get_eval_run(eval_run_id: str):
    return _load(eval_run_id)


def _item_score(item: dict) -> float | None:
    r = item.get("row") or {}
    for key in ("recall@5", "relevance", "hit@k", "hit_at_k"):
        if isinstance(r.get(key), (int, float)):
            return float(r[key])
    return None


@router.get("/eval/compare")
def compare(a: str, b: str):
    """a = before, b = after."""
    before, after = _load(a), _load(b)
    keys = [k for k in dict.fromkeys(list(before["totals"]) + list(after["totals"]))
            if isinstance(before["totals"].get(k), (int, float)) or isinstance(after["totals"].get(k), (int, float))]
    deltas = []
    for k in keys:
        x, y = before["totals"].get(k), after["totals"].get(k)
        deltas.append({"metric": k, "before": x, "after": y,
                       "delta": (y - x) if isinstance(x, (int, float)) and isinstance(y, (int, float)) else None,
                       "lower_is_better": k in LOWER_IS_BETTER})
    groups = {}
    for kind in ("by_tag", "by_category"):
        gb, ga = (before["groups"] or {}).get(kind) or {}, (after["groups"] or {}).get(kind) or {}
        for name in dict.fromkeys(list(gb) + list(ga)):
            sb, sa = gb.get(name) or {}, ga.get(name) or {}
            metric = next((m for m in ("recall@5", "selective_accuracy", "relevance", "mrr") if m in sb or m in sa), None)
            if metric:
                groups.setdefault(kind, []).append({"name": name, "metric": metric, "n": sa.get("n") or sb.get("n"),
                                                    "before": sb.get(metric), "after": sa.get(metric)})
    by_id_before = {i["item_id"] or i["question"]: i for i in before["items"]}
    changed = []
    for item in after["items"]:
        old = by_id_before.get(item["item_id"] or item["question"])
        if not old:
            continue
        x, y = _item_score(old), _item_score(item)
        if x is not None and y is not None and x != y:
            changed.append({"id": item["item_id"], "question": item["question"], "category": item["category"],
                            "before": x, "after": y})
    scored = after["totals"].get("scored_questions") or len(after["items"]) or 1
    return {"a": {k: before[k] for k in ("eval_run_id", "label", "created_at", "mode", "config")},
            "b": {k: after[k] for k in ("eval_run_id", "label", "created_at", "mode", "config")},
            "deltas": deltas, "groups": groups, "changed": changed,
            # docs/labs/00-baseline.md: retrieval is deterministic, so the smallest real change is one question.
            # Unrounded: a rounded value could be a hair above 1/n and mark a real one-question change as noise.
            "noise": {"one_question": 1 / scored, "scored_questions": scored,
                      "note": "Chênh nhỏ hơn một câu thì chưa thể coi là cải thiện."}}


class EvalRequest(BaseModel):
    mode: str = Field("retrieval", pattern="^(retrieval|agentic|answers)$")
    label: str = Field("studio", max_length=40, pattern=r"^[\w.-]+$")
    ids: str | None = Field(None, description="agentic: 'l6' or a comma-separated list of question ids")
    questions: int | None = Field(None, ge=1, le=200)
    embedding: str | None = None
    reranker: str | None = None
    grader: str | None = Field(None, pattern="^(new|old)$")
    hyde: bool = False
    stepback: bool = False
    decompose: bool = False


def _busy():
    job = jobs.running()
    if job:
        what = {"index": "Đang cập nhật index tài liệu", "graph": "Đang trích xuất hoặc build graph",
                "golden": "Đang sinh câu hỏi cho golden set"}.get(job["kind"], "Một eval run khác đang chạy")
        raise HTTPException(409, f"{what} ({job['label']}). Chờ nó xong rồi chạy tiếp.")


@router.post("/eval/runs")
def start_eval(req: EvalRequest):
    _busy()
    args = ["--label", req.label]
    if req.mode == "retrieval":
        args.append("--retrieval-only")
    elif req.mode == "agentic":
        args += ["--agentic", "--ids", req.ids or "l6"]
        if req.grader:
            args += ["--grader", req.grader]
        args += [flag for flag, on in (("--hyde", req.hyde), ("--stepback", req.stepback),
                                       ("--decompose", req.decompose)) if on]
    if req.questions:
        args += ["--questions", str(req.questions)]
    if req.embedding:
        args += ["--embedding", req.embedding]
    if req.reranker:
        args += ["--reranker", req.reranker]
    return jobs.start("eval", args, req.label)


@router.post("/eval/multiturn")
def start_multiturn(profile: str | None = None):
    """Level 7: recall@5 of follow-up questions as typed, rewritten with the history, and the reference."""
    from minirag.evaluation import multiturn

    _busy()
    return jobs.start_thread("multiturn", "multiturn", lambda progress: multiturn.run(profile, progress=progress))


@router.get("/jobs")
def list_jobs():
    return {"jobs": jobs.all_jobs()}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@router.post("/jobs/{job_id}/stop")
def stop_job(job_id: str):
    """Stop a job that runs inside the API (graph extraction) after its current step."""
    job = jobs.request_stop(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return job


@router.get("/golden")
def golden():
    items = load_golden_set(GOLDEN)
    return {"file": GOLDEN.name, "items": [{k: i.get(k) for k in ("id", "question", "category", "tags", "split", "lang")}
                                           for i in items]}


