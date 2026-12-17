"""
minirag/runstore.py: one SQLite file that keeps every run, so the app can show logs and a dashboard.

A RUN is one question through the agent graph (from the Studio chat, a learning page or an eval run).
It is saved with:
  * runs       one row: question, answer, route, grounding, timings, tokens, the config used
  * spans      one row per graph node, in order: summary, decision, duration, the node's table
  * llm_calls  one row per LLM call inside a node: prompt, response, tokens, seconds
  * retrievals one row per chunk a "retrieve" node returned, with its score label
  * feedback   thumbs up or down from the user

An EVAL RUN is one pass over a golden set (eval_cli.py, page 06 or the Studio). It is saved as one row
in eval_runs (config, totals, per-tag numbers) plus one row per question in eval_items.

The database is var/minirag.db (set MINIRAG_DB to use another file). sqlite3 ships with Python, so
nothing extra is installed. Questions go through tracing.mask_pii before they are written, like
logs/traces.jsonl, because a log file is read by more people than the data.
"""

import hashlib
import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from minirag.tracing import mask_pii

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("MINIRAG_DB", PROJECT_DIR / "var" / "minirag.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,              -- studio, learn, eval_cli, ...
    kind TEXT NOT NULL DEFAULT 'agent',
    conversation_id TEXT,
    turn INTEGER,
    profile TEXT,
    config_json TEXT,
    config_hash TEXT,
    question TEXT,
    standalone_question TEXT,          -- level 7: the question rewritten with the chat history
    answer TEXT,
    route TEXT,
    path TEXT,                         -- node names in order, "route → rewrite_query → ..."
    grounded TEXT,
    sufficient INTEGER,
    refused INTEGER,
    retries INTEGER,
    llm_calls INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    max_prompt_tokens INTEGER,         -- the largest Ollama prompt_eval_count of the run
    num_ctx INTEGER,
    total_ms REAL,
    first_token_ms REAL,
    sources_json TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    error TEXT,
    eval_run_id TEXT
);
CREATE INDEX IF NOT EXISTS runs_created ON runs (created_at);
CREATE INDEX IF NOT EXISTS runs_conversation ON runs (conversation_id, turn);

CREATE TABLE IF NOT EXISTS spans (
    run_id TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    node TEXT NOT NULL,
    start_ms REAL,
    duration_ms REAL,
    summary TEXT,
    decision TEXT,
    status TEXT NOT NULL DEFAULT 'ok',
    table_json TEXT,
    PRIMARY KEY (run_id, seq)
);
CREATE INDEX IF NOT EXISTS spans_node ON spans (node);

CREATE TABLE IF NOT EXISTS llm_calls (
    run_id TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    span_seq INTEGER NOT NULL,
    seq INTEGER NOT NULL,
    node TEXT,
    name TEXT,
    model TEXT,
    prompt TEXT,
    response TEXT,
    parsed_json TEXT,
    parse_ok INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    prompt_tokens INTEGER,
    seconds REAL,
    PRIMARY KEY (run_id, span_seq, seq)
);

CREATE TABLE IF NOT EXISTS retrievals (
    run_id TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    span_seq INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    chunk TEXT,                        -- "file › section", as the graph's table shows it
    query TEXT,                        -- which search query found it (rewrite, HyDE, step-back, ...)
    score_label TEXT,                  -- "rerank 0.812", "RRF 0.0323" or "giữ từ lần trước"
    preview TEXT,
    PRIMARY KEY (run_id, span_seq, rank)
);

CREATE TABLE IF NOT EXISTS feedback (
    run_id TEXT NOT NULL REFERENCES runs (run_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    rating INTEGER NOT NULL,           -- 1 = useful, -1 = not useful
    note TEXT
);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    title TEXT
);

CREATE TABLE IF NOT EXISTS eval_runs (
    eval_run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL,              -- eval_cli, page06, studio, import
    label TEXT,
    mode TEXT,                         -- retrieval, answers, agentic
    config_json TEXT,
    config_hash TEXT,
    golden_set TEXT,
    questions INTEGER,
    totals_json TEXT,                  -- every number of the run, flat: {"recall@5": 0.875, ...}
    groups_json TEXT,                  -- per tag / category numbers
    file TEXT,                         -- the JSON file in eval_runs/, when there is one
    status TEXT NOT NULL DEFAULT 'done',
    progress INTEGER,
    error TEXT
);
CREATE INDEX IF NOT EXISTS eval_runs_created ON eval_runs (created_at);

CREATE TABLE IF NOT EXISTS eval_items (
    eval_run_id TEXT NOT NULL REFERENCES eval_runs (eval_run_id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    item_id TEXT,
    question TEXT,
    category TEXT,
    tags_json TEXT,
    row_json TEXT,
    run_id TEXT,
    PRIMARY KEY (eval_run_id, seq)
);
"""

_local = threading.local()
_init_lock = threading.Lock()
_initialised: set[str] = set()


def now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def new_id() -> str:
    return uuid.uuid4().hex[:16]


def config_hash(config: dict | None) -> str:
    """Short, stable hash of a config dict: two runs with the same hash ran the same pipeline."""
    text = json.dumps(config or {}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def dumps(value) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


def connect(path: Path | None = None) -> sqlite3.Connection:
    """One connection per thread (sqlite3 connections must not be shared between threads)."""
    path = Path(path or DB_PATH)
    key = str(path)
    cache = getattr(_local, "connections", None)
    if cache is None:
        cache = _local.connections = {}
    conn = cache.get(key)
    if conn is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")  # readers do not block the writer
        with _init_lock:
            if key not in _initialised:
                conn.executescript(SCHEMA)
                _initialised.add(key)
        cache[key] = conn
    return conn


@contextmanager
def transaction(path: Path | None = None):
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# --- Agent runs ------------------------------------------------------------------------

def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _doc_fields(doc) -> tuple[str, str, str]:
    meta = getattr(doc, "metadata", {}) or {}
    text = getattr(doc, "page_content", str(doc))
    section = meta.get("section") or meta.get("header") or ""
    return meta.get("source", ""), str(section), " ".join(text.split())[:240]


def _table_for_json(table):
    """Node tables may hold Document objects or tuples; keep only what JSON can carry."""
    if table is None:
        return None
    try:
        json.dumps(table, ensure_ascii=False)
        return table
    except TypeError:
        return json.loads(json.dumps(table, ensure_ascii=False, default=str))


def record_agent_run(final: dict, *, source: str, config: dict | None = None, profile: str | None = None,
                     question: str | None = None, standalone_question: str | None = None,
                     conversation_id: str | None = None, turn: int | None = None,
                     total_ms: float | None = None, first_token_ms: float | None = None,
                     num_ctx: int | None = None, status: str = "ok", error: str | None = None,
                     eval_run_id: str | None = None, run_id: str | None = None,
                     path: Path | None = None) -> str:
    """Save the final state of one graph run (graph.invoke or the last state of graph.stream).

    The graph itself is not changed: everything comes from final["trace"], the list of
    step() entries every node already writes (node, seconds, summary, decision, llm, table)."""
    run_id = run_id or new_id()
    trace = final.get("trace", []) if final else []
    calls = [c for entry in trace for c in entry.get("llm", [])]
    tokens_in = sum(v for v in (_int(c.get("tokens_in")) for c in calls) if v)
    tokens_out = sum(v for v in (_int(c.get("tokens_out")) for c in calls) if v)
    prompt_tokens = [v for v in (_int(c.get("prompt_tokens")) for c in calls) if v]
    answer = (final or {}).get("answer", "") or ""
    # The sources the answer's [n] refer to, with their text, so a saved chat can show them again.
    sources = []
    for doc in (final or {}).get("relevant", []):
        meta = getattr(doc, "metadata", {}) or {}
        sources.append({"path": meta.get("source", ""), "section": str(meta.get("section", "") or ""),
                        "text": getattr(doc, "page_content", "")})
    if total_ms is None:
        total_ms = sum(e.get("seconds", 0) for e in trace) * 1000
    from minirag.evaluation.judge import is_refusal  # local import: judge pulls in the LLM stack
    with transaction(path) as conn:
        conn.execute(
            """INSERT INTO runs (run_id, created_at, source, conversation_id, turn, profile, config_json,
               config_hash, question, standalone_question, answer, route, path, grounded, sufficient, refused,
               retries, llm_calls, tokens_in, tokens_out, max_prompt_tokens, num_ctx, total_ms, first_token_ms,
               sources_json, status, error, eval_run_id)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, now(), source, conversation_id, turn, profile, dumps(config), config_hash(config),
             mask_pii(question or (final or {}).get("question", "")),
             mask_pii(standalone_question) if standalone_question else None,
             answer, (final or {}).get("route"), " → ".join(e["node"] for e in trace),
             (final or {}).get("grounded"),
             None if (final or {}).get("sufficient") is None else int(bool(final.get("sufficient"))),
             int(is_refusal(answer)) if answer else None, (final or {}).get("retries", 0), len(calls),
             tokens_in or None, tokens_out or None, max(prompt_tokens) if prompt_tokens else None, num_ctx,
             round(total_ms, 1), first_token_ms, dumps(sources), status, error, eval_run_id))
        start = 0.0
        for seq, entry in enumerate(trace):
            duration = entry.get("seconds", 0) * 1000
            conn.execute(
                "INSERT INTO spans (run_id, seq, node, start_ms, duration_ms, summary, decision, table_json)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (run_id, seq, entry["node"], round(start, 1), round(duration, 1), entry.get("summary"),
                 entry.get("decision"), dumps(_table_for_json(entry.get("table")))))
            start += duration
            for n, call in enumerate(entry.get("llm", [])):
                parsed = call.get("parsed", "-")
                conn.execute(
                    "INSERT INTO llm_calls (run_id, span_seq, seq, node, name, model, prompt, response, parsed_json,"
                    " parse_ok, tokens_in, tokens_out, prompt_tokens, seconds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (run_id, seq, n, entry["node"], call.get("name"), (config or {}).get("model"),
                     call.get("prompt"), call.get("raw"), None if parsed == "-" else dumps(parsed),
                     None if parsed == "-" else int(parsed is not None), _int(call.get("tokens_in")),
                     _int(call.get("tokens_out")), _int(call.get("prompt_tokens")), call.get("seconds")))
        # The chunks each retrieve node returned, read from the node's table when it has one.
        for seq, entry in enumerate(trace):
            if entry["node"] != "retrieve":
                continue
            for rank, row in enumerate(entry.get("table") or [], start=1):
                if not isinstance(row, dict):
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO retrievals (run_id, span_seq, rank, chunk, query, score_label, preview)"
                    " VALUES (?,?,?,?,?,?,?)",
                    (run_id, seq, rank, str(row.get("chunk", "")), str(row.get("truy vấn", "")),
                     str(row.get("điểm", "")), ""))
    return run_id


def add_feedback(run_id: str, rating: int, note: str = "", path: Path | None = None) -> None:
    with transaction(path) as conn:
        conn.execute("INSERT INTO feedback (run_id, created_at, rating, note) VALUES (?,?,?,?)",
                     (run_id, now(), 1 if rating > 0 else -1, note))


# --- Eval runs -------------------------------------------------------------------------

def record_eval_run(*, source: str, mode: str, config: dict | None, totals: dict, groups: dict | None = None,
                    rows: list[dict] | None = None, label: str = "", golden_set: str = "",
                    file: str | None = None, created_at: str | None = None, eval_run_id: str | None = None,
                    status: str = "done", path: Path | None = None) -> str:
    eval_run_id = eval_run_id or new_id()
    rows = rows or []
    with transaction(path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO eval_runs (eval_run_id, created_at, source, label, mode, config_json, config_hash,"
            " golden_set, questions, totals_json, groups_json, file, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (eval_run_id, created_at or now(), source, label, mode, dumps(config), config_hash(config), golden_set,
             len(rows) or totals.get("questions"), dumps(totals), dumps(groups), file, status))
        conn.execute("DELETE FROM eval_items WHERE eval_run_id = ?", (eval_run_id,))
        for seq, row in enumerate(rows):
            conn.execute(
                "INSERT INTO eval_items (eval_run_id, seq, item_id, question, category, tags_json, row_json, run_id)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (eval_run_id, seq, row.get("id"), row.get("question"), row.get("category"),
                 dumps(row.get("tags")), dumps(row), row.get("run_id")))
    return eval_run_id


def eval_totals(data: dict) -> tuple[str, dict, dict]:
    """Read a saved eval file (any of the three shapes) into (mode, totals, groups).

    totals use one set of names for every source, so the dashboard can put runs side by side:
      retrieval  hit@k, mrr, recall@1, recall@5, recall@10, ndcg@10
      refusal    refused.not_in_docs, refused.answerable, refused.injection, refused.no_retrieval
      answers    faithfulness, relevance, citation_valid, false_refusals
      agent      coverage, selective_accuracy, correct_rate, overall_accuracy, llm_calls, graph_s, retries
      time       total_s, hybrid_ms, rerank_ms, peak_rss_mb
    groups = {"by_tag": {...}, "by_category": {...}} with the same names inside."""
    totals, groups = {}, {}
    metrics = data.get("metrics") or {}
    if metrics:  # eval_cli
        for src, dst in [("hit_rate", "hit@k"), ("mrr", "mrr"), ("recall@1", "recall@1"), ("recall@5", "recall@5"),
                         ("recall@10", "recall@10"), ("ndcg@10", "ndcg@10"), ("questions", "scored_questions")]:
            if isinstance(metrics.get(src), (int, float)):
                totals[dst] = metrics[src]
        for kind in ("by_tag", "by_category"):
            if metrics.get(kind):
                groups[kind] = {name: {("mrr" if k == "rr@k" else k): v for k, v in stats.items()}
                                for name, stats in metrics[kind].items()}
    for name, value in (data.get("refusal") or {}).items():
        if isinstance(value, dict) and "rate" in value:
            totals[f"refused.{name}"] = value["rate"]
        elif isinstance(value, (int, float)):
            totals[name] = value
    if (data.get("context") or {}).get("recall@budget") is not None:
        totals["recall@budget"] = data["context"]["recall@budget"]
    timing = data.get("timing") or {}
    for src, dst in [("total_s", "total_s"), ("hybrid_ms_avg", "hybrid_ms"), ("rerank_ms_avg", "rerank_ms")]:
        if isinstance(timing.get(src), (int, float)):
            totals[dst] = timing[src]
    if isinstance((data.get("memory") or {}).get("peak_rss_mb"), (int, float)):
        totals["peak_rss_mb"] = data["memory"]["peak_rss_mb"]
    answers = (data.get("answers") or {}).get("totals") or {}
    for key in ("faithfulness", "relevance", "citation_valid", "false_refusals", "avg_generate_s", "avg_judge_s"):
        if isinstance(answers.get(key), (int, float)):
            totals[key] = answers[key]
    page06 = data.get("totals") or {}  # page 06 files: {"hit_at_1", "hit_at_k", "mrr", ...}
    for src, dst in [("hit_at_1", "recall@1"), ("hit_at_k", "hit@k"), ("mrr", "mrr"), ("faithfulness", "faithfulness"),
                     ("relevance", "relevance"), ("citation_valid", "citation_valid"), ("total_s", "total_s")]:
        if isinstance(page06.get(src), (int, float)) and dst not in totals:
            totals[dst] = page06[src]
    agentic = data.get("agentic") or {}
    if agentic:
        summary = agentic.get("summary") or {}
        totals.update({k: v for k, v in (summary.get("all") or {}).items() if isinstance(v, (int, float))
                       and not isinstance(v, bool)})
        for kind in ("by_tag", "by_category"):
            if summary.get(kind):
                groups[kind] = summary[kind]
        mode = "agentic"
    elif answers or "faithfulness" in page06:
        mode = "answers"
    else:
        mode = "retrieval"
    return mode, totals, groups


def iso_time(value) -> str | None:
    """eval_cli and page 06 write times like "20261217-114251"; the database keeps ISO 8601."""
    if not value:
        return None
    text = str(value)
    for fmt in ("%Y%m%d-%H%M%S", "%Y%m%d_%H%M%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text[:len(datetime.now().strftime(fmt))], fmt).isoformat()
        except ValueError:
            continue
    return text


def record_eval_data(data: dict, *, source: str, file: str | None = None, eval_run_id: str | None = None,
                     created_at: str | None = None, path: Path | None = None) -> str:
    """Save one eval result dict (the same dict eval_cli and page 06 write to eval_runs/)."""
    mode, totals, groups = eval_totals(data)
    config = dict(data.get("config") or {})
    agentic = data.get("agentic") or {}
    if agentic:
        config.update({k: v for k, v in agentic.items() if k not in ("rows", "summary", "ids")})
    rows = agentic.get("rows") if agentic else data.get("rows")
    return record_eval_run(source=source, mode=mode, config=config, totals=totals, groups=groups, rows=rows or [],
                           label=data.get("label", ""), golden_set=str(config.get("golden", "")), file=file,
                           created_at=created_at or iso_time(data.get("time")), eval_run_id=eval_run_id, path=path)


def record_eval_file(path_json: Path, source: str | None = None, db: Path | None = None) -> str:
    """Import one saved file from eval_runs/ (eval_cli's cli_*.json or page 06's eval_*.json).
    The id comes from the file name, so importing the same file twice replaces it."""
    path_json = Path(path_json)
    data = json.loads(path_json.read_text(encoding="utf-8"))
    name = path_json.name
    created = iso_time(data.get("time")) or datetime.fromtimestamp(path_json.stat().st_mtime).isoformat()
    source = source or ("eval_cli" if name.startswith("cli_") else "page06")
    eval_id = "file-" + hashlib.sha1(name.encode()).hexdigest()[:12]
    return record_eval_data(data, source=source, file=name, eval_run_id=eval_id, created_at=created, path=db)


def import_eval_dir(directory: Path | None = None, db: Path | None = None) -> int:
    directory = Path(directory or PROJECT_DIR / "eval_runs")
    count = 0
    for file in sorted(directory.glob("*.json")):
        try:
            if record_eval_file(file, db=db):
                count += 1
        except (ValueError, KeyError, TypeError) as error:
            print(f"  skip {file.name}: {error}")
    return count


if __name__ == "__main__":
    # python -m minirag.runstore import   -> copy every eval_runs/*.json into the database
    import sys

    if sys.argv[1:2] == ["import"]:
        print(f"Imported {import_eval_dir()} eval runs into {DB_PATH}")
    else:
        print("Usage: python -m minirag.runstore import")
