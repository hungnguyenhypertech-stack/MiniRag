"""
Run logs: every question that went through the agent (Studio chat, page 07, eval runs).

GET  /api/runs                 list, newest first, with filters
GET  /api/runs/{id}            one run with its spans, LLM calls, retrieved chunks and feedback
POST /api/runs/{id}/feedback   thumbs up / down
GET  /api/metrics/online       the "online" dashboard: numbers every run has, no reference answer needed
"""

import statistics
from datetime import datetime, timedelta

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from api.serialize import row, saved_sources
from minirag import runstore

router = APIRouter(tags=["runs"])

LIST_COLUMNS = ("run_id, created_at, source, profile, conversation_id, turn, question, route, path, grounded,"
                " sufficient, refused, retries, llm_calls, tokens_in, tokens_out, total_ms, first_token_ms,"
                " status, error")


@router.get("/runs")
def list_runs(limit: int = Query(50, le=500), offset: int = 0, source: str | None = None,
              status: str | None = None, q: str | None = None, conversation_id: str | None = None):
    where, args = [], []
    if source:
        where.append("source = ?"); args.append(source)
    if status:
        where.append("status = ?"); args.append(status)
    if conversation_id:
        where.append("conversation_id = ?"); args.append(conversation_id)
    if q:
        where.append("(question LIKE ? OR answer LIKE ?)"); args += [f"%{q}%", f"%{q}%"]
    sql_where = (" WHERE " + " AND ".join(where)) if where else ""
    conn = runstore.connect()
    total = conn.execute(f"SELECT COUNT(*) FROM runs{sql_where}", args).fetchone()[0]
    rows = conn.execute(f"SELECT {LIST_COLUMNS} FROM runs{sql_where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                        args + [limit, offset]).fetchall()
    return {"total": total, "runs": [row(r) for r in rows]}


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    conn = runstore.connect()
    r = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if r is None:
        raise HTTPException(404, "run not found")
    spans = [row(s) for s in conn.execute("SELECT * FROM spans WHERE run_id = ? ORDER BY seq", (run_id,))]
    calls = [row(c) for c in conn.execute("SELECT * FROM llm_calls WHERE run_id = ? ORDER BY span_seq, seq", (run_id,))]
    chunks = [row(c) for c in conn.execute("SELECT * FROM retrievals WHERE run_id = ? ORDER BY span_seq, rank",
                                           (run_id,))]
    for span in spans:
        span["llm_calls"] = [c for c in calls if c["span_seq"] == span["seq"]]
        span["retrievals"] = [c for c in chunks if c["span_seq"] == span["seq"]]
    feedback = [row(f) for f in conn.execute("SELECT * FROM feedback WHERE run_id = ? ORDER BY created_at", (run_id,))]
    run = row(r)
    run["sources"] = saved_sources(r["sources_json"])  # same shape as the chat's sources
    return {"run": run, "spans": spans, "feedback": feedback}


class Feedback(BaseModel):
    rating: int = Field(description="1 = useful, -1 = not useful")
    note: str = ""


@router.post("/runs/{run_id}/feedback")
def feedback(run_id: str, body: Feedback):
    conn = runstore.connect()
    if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
        raise HTTPException(404, "run not found")
    runstore.add_feedback(run_id, body.rating, body.note)
    return {"ok": True}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = (len(values) - 1) * p
    low, high = int(index), min(int(index) + 1, len(values) - 1)
    return round(values[low] + (values[high] - values[low]) * (index - low), 1)


def rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


@router.get("/metrics/online")
def online_metrics(days: int = Query(7, ge=1, le=365), source: str | None = None):
    """Numbers over the runs of the last `days` days (section 6.1 of the redesign plan)."""
    since = (datetime.now() - timedelta(days=days)).isoformat()
    conn = runstore.connect()
    args = [since] + ([source] if source else [])
    src = " AND source = ?" if source else ""
    runs = [dict(r) for r in conn.execute(
        f"SELECT run_id, created_at, route, grounded, sufficient, refused, retries, llm_calls, tokens_in, tokens_out,"
        f" max_prompt_tokens, num_ctx, total_ms, first_token_ms, status FROM runs WHERE created_at >= ?{src}", args)]
    n = len(runs)
    ok = [r for r in runs if r["status"] == "ok"]
    retrieval = [r for r in ok if r["route"] == "retrieve"]
    totals = [r["total_ms"] for r in ok if r["total_ms"] is not None]
    first = [r["first_token_ms"] for r in ok if r["first_token_ms"] is not None]
    node_rows = conn.execute(
        f"SELECT s.node, s.duration_ms FROM spans s JOIN runs r ON r.run_id = s.run_id"
        f" WHERE r.created_at >= ?{src.replace('source', 'r.source')}", args).fetchall()
    nodes: dict[str, list[float]] = {}
    for node, ms in node_rows:
        nodes.setdefault(node, []).append(ms or 0.0)
    calls = conn.execute(
        f"SELECT c.node, c.parse_ok, c.prompt_tokens FROM llm_calls c JOIN runs r ON r.run_id = c.run_id"
        f" WHERE r.created_at >= ?{src.replace('source', 'r.source')}", args).fetchall()
    json_calls = [c for c in calls if c["parse_ok"] is not None]
    fb = conn.execute(
        f"SELECT f.rating FROM feedback f JOIN runs r ON r.run_id = f.run_id WHERE r.created_at >= ?"
        f"{src.replace('source', 'r.source')}", args).fetchall()
    per_day: dict[str, int] = {}
    for r in runs:
        per_day[r["created_at"][:10]] = per_day.get(r["created_at"][:10], 0) + 1
    routes: dict[str, int] = {}
    for r in ok:
        routes[r["route"] or "?"] = routes.get(r["route"] or "?", 0) + 1
    return {
        "days": days, "runs": n, "errors": n - len(ok), "error_rate": rate(n - len(ok), n),
        "latency_ms": {"p50": percentile(totals, 0.5), "p95": percentile(totals, 0.95),
                       "first_token_p50": percentile(first, 0.5)},
        "llm_calls_avg": round(statistics.mean(r["llm_calls"] or 0 for r in ok), 2) if ok else None,
        "tokens_in_avg": round(statistics.mean(r["tokens_in"] or 0 for r in ok)) if ok else None,
        "tokens_out_avg": round(statistics.mean(r["tokens_out"] or 0 for r in ok)) if ok else None,
        "near_num_ctx": sum(1 for r in ok if r["max_prompt_tokens"] and r["num_ctx"]
                            and r["max_prompt_tokens"] >= 0.9 * r["num_ctx"]),
        "retries_avg": round(statistics.mean(r["retries"] or 0 for r in retrieval), 2) if retrieval else None,
        "routes": routes,
        "refusal_rate": rate(sum(1 for r in retrieval if r["refused"]), len(retrieval)),
        "grounded_rate": rate(sum(1 for r in retrieval if r["grounded"] == "yes"), len(retrieval)),
        "insufficient_rate": rate(sum(1 for r in retrieval if r["sufficient"] == 0), len(retrieval)),
        "json_parse_fail_rate": rate(sum(1 for c in json_calls if not c["parse_ok"]), len(json_calls)),
        "feedback": {"up": sum(1 for f in fb if f[0] > 0), "down": sum(1 for f in fb if f[0] < 0)},
        "per_day": [{"day": d, "runs": c} for d, c in sorted(per_day.items())],
        "nodes": [{"node": node, "count": len(ms), "p50_ms": percentile(ms, 0.5), "p95_ms": percentile(ms, 0.95)}
                  for node, ms in sorted(nodes.items(), key=lambda kv: -statistics.mean(kv[1]))],
    }
