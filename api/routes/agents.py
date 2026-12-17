"""
GET /api/agents: the nodes of the level-6 graph as the Studio shows them, with their prompts and
the numbers of the last days from the run store. The graph itself is not changed (decision 2 of
docs/APP_REDESIGN_PROPOSAL_vi.md); this only describes it.
"""

import hashlib
import statistics
from datetime import datetime, timedelta

from fastapi import APIRouter, Query

from api.routes.runs import percentile
from minirag import runstore
from minirag import websearch
from minirag.agents import graph as g

router = APIRouter(tags=["agents"])

# Display name, whether the node calls the LLM, its prompts, and what it does in the app's words
# (NODE_INFO in the graph is written for the lessons, so the Studio uses its own description).
AGENTS = [
    {"node": "route", "name": "Router", "llm": True, "prompts": ["ROUTE_PROMPT"]},
    {"node": "answer_direct", "name": "Trả lời thẳng", "llm": True, "prompts": ["DIRECT_PROMPT"]},
    {"node": "hyde", "name": "HyDE", "llm": True, "prompts": ["HYDE_PROMPT"], "optional": "hyde"},
    {"node": "step_back", "name": "Step-back", "llm": True, "prompts": ["STEP_BACK_PROMPT"],
     "optional": "step_back"},
    {"node": "decompose", "name": "Decomposition", "llm": True, "prompts": ["DECOMPOSE_PROMPT"],
     "optional": "decompose"},
    {"node": "rewrite_query", "name": "Viết lại câu hỏi", "llm": True,
     "prompts": ["REWRITE_PROMPT", "REWRITE_FEEDBACK", "REWRITE_FEEDBACK_MISSING"]},
    {"node": "retrieve", "name": "Retriever", "llm": False, "prompts": []},
    {"node": "grade_documents", "name": "Grader", "llm": True, "prompts": ["GRADE_PROMPT", "GRADE_PROMPT_RELEVANCE"]},
    {"node": "generate", "name": "Answerer", "llm": True, "prompts": ["CITATION_PROMPT", "GENERATE_FEEDBACK"]},
    {"node": "check_grounding", "name": "Verifier", "llm": True, "prompts": ["GROUNDING_PROMPT"]},
    # Not part of the graph: run after it when web search is on and the documents had no answer.
    {"node": "web_search", "name": "Tìm trên web", "llm": False, "prompts": [], "optional": "web_search"},
    {"node": "web_answer", "name": "Trả lời từ web", "llm": True, "prompts": ["WEB_PROMPT"], "optional": "web_search"},
]


DESCRIPTIONS = {
    'route': 'LLM quyết định câu hỏi cần tìm trong tài liệu hay trả lời thẳng.',
    'answer_direct': 'Trả lời thẳng các câu chào hỏi hoặc hỏi về trợ lý, không tìm tài liệu.',
    'hyde': 'LLM viết một đoạn văn giả định giống câu trả lời, rồi dùng đoạn đó để tìm.',
    'step_back': 'LLM viết một câu hỏi tổng quát hơn để tìm được bối cảnh rộng hơn.',
    'decompose': 'LLM tách câu hỏi nhiều phần thành các câu hỏi con để tìm riêng.',
    'rewrite_query': 'Viết câu hỏi thành 1 đến 2 truy vấn tìm kiếm, kèm phản hồi của Grader khi tìm lại.',
    'retrieve': 'Tìm hybrid (vector và BM25 gộp bằng RRF), rồi rerank bằng cross-encoder.',
    'grade_documents': 'LLM chấm từng nguồn và xét các nguồn giữ lại đã đủ để trả lời trọn vẹn chưa.',
    'generate': 'Viết câu trả lời, mỗi ý kèm số nguồn [n].',
    'check_grounding': 'Kiểm tra từng ý của câu trả lời có nguồn đỡ không; không đạt thì viết lại.',
    'web_search': 'Khi bật tìm web và tài liệu không có câu trả lời: tìm trên web và đọc vài trang đầu.',
    'web_answer': 'Trả lời từ các trang web vừa đọc, mỗi ý kèm số nguồn [n] trỏ tới trang đó.',
}


def prompt_text(name: str) -> str:
    return getattr(g, name, "") or getattr(websearch, name, "")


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
        out.append({**a, "description": DESCRIPTIONS.get(a["node"], g.NODE_INFO.get(a["node"], "")), "prompt_hash": prompt_hash(a["prompts"]),
                    "prompt_texts": {n: prompt_text(n) for n in a["prompts"]},
                    "stats": {"runs": len(ms), "p50_ms": percentile(ms, 0.5), "p95_ms": percentile(ms, 0.95),
                              "llm_calls": len(mine),
                              "tokens_in_avg": round(statistics.mean(c["tokens_in"] or 0 for c in mine)) if mine else None,
                              "tokens_out_avg": round(statistics.mean(c["tokens_out"] or 0 for c in mine)) if mine else None,
                              "json_fail_rate": round(sum(1 for c in parsed if not c["parse_ok"]) / len(parsed), 3)
                              if parsed else None}})
    edges = [{"from": a, "to": b, "label": label} for (a, b), label in g.EDGE_LABELS.items()]
    return {"days": days, "agents": out, "edges": edges}
