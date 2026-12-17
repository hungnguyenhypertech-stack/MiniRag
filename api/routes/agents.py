"""
GET /api/agents: the nodes of the level-6 graph as the Studio shows them, with their prompts and
the numbers of the last days from the run store. The graph itself is not changed (decision 2 of
docs/APP_REDESIGN_PROPOSAL_vi.md); this only describes it.
"""

import hashlib
import statistics
from datetime import datetime, timedelta

from fastapi import APIRouter, Query

from minirag import runstore
from minirag.agents import graph as g

router = APIRouter(tags=["agents"])

# Display name, whether the node calls the LLM, its prompts, and the lesson that explains it.
AGENTS = [
    {"node": "route", "name": "Router", "llm": True, "prompts": ["ROUTE_PROMPT"], "lesson": "07"},
    {"node": "answer_direct", "name": "Trả lời thẳng", "llm": True, "prompts": ["DIRECT_PROMPT"], "lesson": "07"},
    {"node": "hyde", "name": "HyDE", "llm": True, "prompts": ["HYDE_PROMPT"], "lesson": "07", "optional": "hyde"},
    {"node": "step_back", "name": "Step-back", "llm": True, "prompts": ["STEP_BACK_PROMPT"], "lesson": "07",
     "optional": "step_back"},
    {"node": "decompose", "name": "Decomposition", "llm": True, "prompts": ["DECOMPOSE_PROMPT"], "lesson": "07",
     "optional": "decompose"},
    {"node": "rewrite_query", "name": "Viết lại câu hỏi", "llm": True,
     "prompts": ["REWRITE_PROMPT", "REWRITE_FEEDBACK", "REWRITE_FEEDBACK_MISSING"], "lesson": "07"},
    {"node": "retrieve", "name": "Retriever", "llm": False, "prompts": [], "lesson": "03"},
    {"node": "grade_documents", "name": "Grader", "llm": True, "prompts": ["GRADE_PROMPT", "GRADE_PROMPT_RELEVANCE"],
     "lesson": "07"},
    {"node": "generate", "name": "Answerer", "llm": True, "prompts": ["CITATION_PROMPT", "GENERATE_FEEDBACK"],
     "lesson": "05"},
    {"node": "check_grounding", "name": "Verifier", "llm": True, "prompts": ["GROUNDING_PROMPT"], "lesson": "07"},
]


def prompt_text(name: str) -> str:
    return getattr(g, name, "")


def prompt_hash(names: list[str]) -> str:
    text = "\n".join(prompt_text(n) for n in names)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8] if text else ""


@router.get("/agents")
def agents(days: int = Query(7, ge=1, le=365)):
    since = (datetime.now() - timedelta(days=days)).isoformat()
    conn = runstore.connect()
    spans = conn.execute("SELECT s.node, s.duration_ms FROM spans s JOIN runs r ON r.run_id = s.run_id"
                         " WHERE r.created_at >= ?", (since,)).fetchall()
    calls = conn.execute("SELECT c.node, c.parse_ok, c.tokens_in, c.tokens_out, c.seconds FROM llm_calls c"
                         " JOIN runs r ON r.run_id = c.run_id WHERE r.created_at >= ?", (since,)).fetchall()
    out = []
    for a in AGENTS:
        ms = sorted(s["duration_ms"] or 0 for s in spans if s["node"] == a["node"])
        mine = [c for c in calls if c["node"] == a["node"]]
        parsed = [c for c in mine if c["parse_ok"] is not None]
        out.append({**a, "description": g.NODE_INFO.get(a["node"], ""), "prompt_hash": prompt_hash(a["prompts"]),
                    "prompt_texts": {n: prompt_text(n) for n in a["prompts"]},
                    "stats": {"runs": len(ms), "p50_ms": ms[len(ms) // 2] if ms else None,
                              "p95_ms": ms[int(len(ms) * 0.95)] if ms else None,
                              "llm_calls": len(mine),
                              "tokens_in_avg": round(statistics.mean(c["tokens_in"] or 0 for c in mine)) if mine else None,
                              "tokens_out_avg": round(statistics.mean(c["tokens_out"] or 0 for c in mine)) if mine else None,
                              "json_fail_rate": round(sum(1 for c in parsed if not c["parse_ok"]) / len(parsed), 3)
                              if parsed else None}})
    edges = [{"from": a, "to": b, "label": label} for (a, b), label in g.EDGE_LABELS.items()]
    return {"days": days, "agents": out, "edges": edges}
