"""
POST /api/chat: ask the agent and watch it work, as Server-Sent Events.

The level-6 graph (minirag/agents/graph.py) runs unchanged in a worker thread. LangGraph streams
three things at once (stream_mode = values + updates + messages):
  * updates   -> event "step"   one graph node finished: summary, decision, LLM calls, table
  * messages  -> event "token"  a piece of text the LLM wrote in "generate" or "answer_direct"
  * values    -> the full state after each node, kept to save the run at the end
The run is then saved in var/minirag.db and the last event "final" carries its run_id.

Events, in order: "run" (ids), "status" (loading models, rewriting), "rewrite" (from the second turn:
the follow-up rewritten as a standalone question, level 7), "step"/"token" (many), then "final" or "error".
"""

import asyncio
import threading
import time
import traceback

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from api.serialize import saved_sources, source_of, step_event
from minirag import engine, runstore
from minirag import websearch
from minirag.conversation import condense
from minirag.agents.graph import recursion_limit

router = APIRouter(tags=["chat"])

ANSWER_NODES = {"generate", "answer_direct"}  # tokens from other nodes are JSON decisions, not the answer
_run_lock = threading.Lock()  # one graph at a time: a local LLM cannot answer two questions faster than one


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    profile: str | None = Field(default=None, description="name in config/profiles.toml, default 'default'")
    conversation_id: str | None = None
    web_search: bool = Field(default=False, description="search the web when the documents have no answer")
    graph_search: bool | None = Field(default=None, description="lesson 11 graph search as a third candidate list; "
                                                               "None = the profile's setting")


def _run_graph(req: ChatRequest, emit) -> None:
    run_id = runstore.new_id()
    conversation_id = req.conversation_id or runstore.new_id()
    name, settings, turn, profile = req.profile or "default", {}, None, None
    final, first_token_ms, seen = {}, None, 0
    pre: list[dict] = []  # steps that run before the graph (follow-up rewrite), kept in the run log
    standalone = None
    start = time.perf_counter()
    emit("run", {"run_id": run_id, "conversation_id": conversation_id})
    locked = False
    try:
        overrides = None if req.graph_search is None else {"graph_search": req.graph_search}
        name, profile = engine.get_profile(req.profile, overrides)
        settings = engine.pipeline_settings(profile)
        if not _run_lock.acquire(blocking=False):
            emit("status", {"text": "Đang chờ câu hỏi trước chạy xong..."})
            _run_lock.acquire()
        locked = True
        # The turn is counted inside the lock, after the previous question of this chat was saved.
        conn = runstore.connect()
        turn = conn.execute("SELECT COUNT(*) FROM runs WHERE conversation_id = ?",
                            (conversation_id,)).fetchone()[0] + 1
        if turn == 1:
            conn.execute("INSERT OR IGNORE INTO conversations (conversation_id, created_at, title) VALUES (?,?,?)",
                         (conversation_id, runstore.now(), req.question[:80]))
            conn.commit()
        if not engine.is_loaded("graph"):
            emit("status", {"text": "Đang nạp embedding, vector store và reranker (chỉ lần đầu)..."})
        graph, setup = engine.agent(profile)
        start = time.perf_counter()
        question = req.question
        if turn > 1:  # level 7: rewrite the follow-up with the history, then run the graph unchanged
            history = [dict(r) for r in conn.execute(
                "SELECT question, answer FROM runs WHERE conversation_id = ? AND status = 'ok' ORDER BY turn",
                (conversation_id,))]
            emit("status", {"text": "Đang viết lại câu hỏi theo lịch sử chat..."})
            t0 = time.perf_counter()
            rewrite = condense(history, req.question, setup["provider"], setup["model"])
            question = rewrite["standalone"]
            standalone = question if rewrite["rewritten"] else None
            entry = {"node": "condense", "seconds": time.perf_counter() - t0,
                     "summary": f"Câu hỏi đứng độc lập: `{question}`" if rewrite["rewritten"]
                     else "Câu hỏi đã đứng độc lập, giữ nguyên.",
                     "decision": "→ route", "llm": [rewrite["llm"]] if rewrite["llm"] else [], "table": None}
            pre.append(entry)
            emit("rewrite", {"standalone": question, "rewritten": rewrite["rewritten"],
                             "same_topic": rewrite["same_topic"]})
            emit("step", step_event(seen, entry))
            seen += 1
        inputs = {"question": question, "retries": 0, "trace": []}
        config = {"recursion_limit": recursion_limit(setup["max_retries"])}
        for mode, chunk in graph.stream(inputs, config=config, stream_mode=["values", "updates", "messages"]):
            if mode == "values":
                final = chunk
            elif mode == "updates":
                for update in chunk.values():
                    for entry in (update or {}).get("trace", []):
                        emit("step", step_event(seen, entry))
                        seen += 1
            elif mode == "messages":
                message, meta = chunk
                node = meta.get("langgraph_node")
                text = getattr(message, "content", "")
                if node in ANSWER_NODES and isinstance(text, str) and text:
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - start) * 1000
                    emit("token", {"node": node, "text": text})
        post: list[dict] = []
        if req.web_search and websearch.needs_web(final):
            final = _web_fallback(final, question, setup, post, emit, seen)
            seen += len(post)
        total_ms = (time.perf_counter() - start) * 1000
        settings = {**settings, "web_search": req.web_search}
        logged = {**final, "trace": pre + list(final.get("trace", [])) + post}
        runstore.record_agent_run(logged, source="studio", config=settings, profile=name, question=req.question,
                                  standalone_question=standalone, conversation_id=conversation_id, turn=turn,
                                  total_ms=total_ms, first_token_ms=first_token_ms, run_id=run_id)
        emit("final", {"run_id": run_id, "conversation_id": conversation_id, "answer": final.get("answer", ""),
                       "route": final.get("route"), "grounded": final.get("grounded"),
                       "sufficient": final.get("sufficient"), "retries": final.get("retries", 0),
                       "sources": [source_of(doc, n) for n, doc in enumerate(final.get("relevant", []), start=1)],
                       "total_ms": round(total_ms), "first_token_ms": round(first_token_ms) if first_token_ms else None,
                       "standalone_question": standalone, "web": final.get("grounded") == "web", "steps": seen})
    except Exception as error:
        total_ms = (time.perf_counter() - start) * 1000
        if turn is None:  # failed before the run started (bad profile, database locked, ...)
            emit("error", {"run_id": run_id, "message": f"{type(error).__name__}: {error}"})
            return
        message = f"{type(error).__name__}: {error}"
        try:
            runstore.record_agent_run({**(final or {}), "trace": pre + list((final or {}).get("trace", []))}, source="studio", config=settings, profile=name,
                                      question=req.question, conversation_id=conversation_id, turn=turn,
                                      total_ms=total_ms, status="error", error=message[:2000], run_id=run_id)
        except Exception:
            traceback.print_exc()
        emit("error", {"run_id": run_id, "message": message})
    finally:
        if locked:
            _run_lock.release()


def _web_fallback(final: dict, question: str, setup: dict, post: list, emit, seen: int) -> dict:
    """The documents had no answer and web search is on: search the web, answer from the pages.
    Runs after the graph (which stays unchanged); both steps go to the stream and the run log."""
    emit("status", {"text": "Tài liệu không có thông tin này, đang tìm trên web..."})
    t0 = time.perf_counter()
    try:
        docs, info = websearch.search(question)
    except Exception as error:  # no network, DuckDuckGo rate limit, ...
        entry = {"node": "web_search", "seconds": time.perf_counter() - t0,
                 "summary": f"Không tìm được trên web: {type(error).__name__}: {str(error)[:200]}",
                 "decision": "→ end", "llm": [], "table": None}
        post.append(entry)
        emit("step", step_event(seen, entry))
        return final
    entry = {"node": "web_search", "seconds": time.perf_counter() - t0,
             "summary": f"Tìm trên web được {info['results']} kết quả, đọc {info['pages_read']} trang.",
             "decision": "→ web_answer" if docs else "→ end", "llm": [],
             "table": [{"#": n, "chunk": f"{d.metadata['site']} › {d.metadata['section']}", "truy vấn": question,
                        "điểm": "web"} for n, d in enumerate(docs, start=1)]}
    post.append(entry)
    emit("step", step_event(seen, entry))
    if not docs:
        return final
    t0 = time.perf_counter()
    result = websearch.answer(question, docs, setup["provider"], setup["model"],
                              on_token=lambda text: emit("token", {"node": "web_answer", "text": text}))
    ok = sum(1 for c in result["checks"] if c["kết quả"].startswith("✅"))
    entry = {"node": "web_answer", "seconds": time.perf_counter() - t0,
             "summary": "Web cũng không có thông tin này." if result["refused"]
             else f"Trả lời từ {len(docs)} trang web; {ok}/{len(result['checks'])} câu có nguồn đỡ.",
             "decision": "→ end", "llm": [result["llm"]], "table": None}
    post.append(entry)
    emit("step", step_event(seen + 1, entry))
    if result["refused"]:
        return final
    return {**final, "answer": result["answer"], "relevant": docs, "grounded": "web"}


@router.post("/chat", response_class=EventSourceResponse)
async def chat(req: ChatRequest):
    """Stream the agent's work on one question (Server-Sent Events, see the module docstring)."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def emit(event: str, data: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, data))

    def worker():
        try:
            _run_graph(req, emit)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=worker, daemon=True, name="chat-run").start()
    while True:
        item = await queue.get()
        if item is None:
            break
        event, data = item
        yield ServerSentEvent(event=event, data=data)


@router.get("/conversations")
def conversations(limit: int = 30):
    """Recent conversations, newest first, for the chat history list."""
    conn = runstore.connect()
    rows = conn.execute(
        "SELECT r.conversation_id, COALESCE(c.title, MIN(r.question)) AS title, MIN(r.created_at) AS started,"
        " MAX(r.created_at) AS last_at, COUNT(*) AS turns FROM runs r"
        " LEFT JOIN conversations c ON c.conversation_id = r.conversation_id"
        " WHERE r.source = 'studio' AND r.conversation_id IS NOT NULL"
        " GROUP BY r.conversation_id ORDER BY last_at DESC LIMIT ?", (limit,)).fetchall()
    return {"conversations": [dict(r) for r in rows]}


@router.get("/conversations/{conversation_id}")
def conversation(conversation_id: str):
    """Every turn of a conversation with what the chat needs to draw it again: steps, answer, sources."""
    conn = runstore.connect()
    runs = conn.execute("SELECT * FROM runs WHERE conversation_id = ? ORDER BY turn", (conversation_id,)).fetchall()
    turns = []
    for r in runs:
        spans = conn.execute("SELECT seq, node, duration_ms, summary, decision FROM spans WHERE run_id = ? ORDER BY seq",
                             (r["run_id"],)).fetchall()
        calls = conn.execute("SELECT span_seq, name, seconds, tokens_in, tokens_out, prompt_tokens FROM llm_calls"
                             " WHERE run_id = ?", (r["run_id"],)).fetchall()
        steps = [{"seq": s["seq"], "node": s["node"], "seconds": (s["duration_ms"] or 0) / 1000,
                  "summary": s["summary"] or "", "decision": s["decision"] or "", "table": None,
                  "llm": [{k: c[k] for k in ("name", "seconds", "tokens_in", "tokens_out", "prompt_tokens")}
                          for c in calls if c["span_seq"] == s["seq"]]} for s in spans]
        rating = conn.execute("SELECT rating FROM feedback WHERE run_id = ? ORDER BY created_at DESC LIMIT 1",
                              (r["run_id"],)).fetchone()
        turns.append({"run_id": r["run_id"], "turn": r["turn"], "created_at": r["created_at"], "question": r["question"],
                      "standalone_question": r["standalone_question"], "profile": r["profile"], "status": r["status"],
                      "error": r["error"], "steps": steps, "rating": rating[0] if rating else None,
                      "final": None if r["status"] != "ok" else {
                          "run_id": r["run_id"], "conversation_id": conversation_id, "answer": r["answer"] or "",
                          "route": r["route"], "grounded": r["grounded"], "sufficient": r["sufficient"],
                          "retries": r["retries"] or 0, "sources": saved_sources(r["sources_json"]),
                          "total_ms": r["total_ms"] or 0, "first_token_ms": r["first_token_ms"], "steps": len(steps),
                          "standalone_question": r["standalone_question"]}})
    return {"conversation_id": conversation_id, "turns": turns}
