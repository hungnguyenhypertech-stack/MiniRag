"""Turn graph state, Documents and SQLite rows into plain JSON for the API."""

import json

from minirag.retrieval.pipeline import short


def source_of(doc, n: int) -> dict:
    meta = getattr(doc, "metadata", {}) or {}
    return {"n": n, "label": short(doc), "file": str(meta.get("source", "")).split("/")[-1],
            "path": meta.get("source", ""), "section": meta.get("section", ""),
            "text": getattr(doc, "page_content", "")}


def step_event(seq: int, entry: dict) -> dict:
    """One node of the graph as it finished: what the Studio shows in the agent steps."""
    return {"seq": seq, "node": entry["node"], "seconds": round(entry.get("seconds", 0.0), 3),
            "summary": entry.get("summary", ""), "decision": entry.get("decision", ""),
            "llm": [{"name": c.get("name"), "seconds": round(c.get("seconds") or 0, 2),
                     "tokens_in": c.get("tokens_in"), "tokens_out": c.get("tokens_out"),
                     "prompt_tokens": c.get("prompt_tokens"),
                     "parsed": c.get("parsed") if c.get("parsed") != "-" else None}
                    for c in entry.get("llm", [])],
            "table": json.loads(json.dumps(entry.get("table"), ensure_ascii=False, default=str))}


def row(r) -> dict:
    """sqlite3.Row -> dict, with *_json columns decoded."""
    out = {}
    for key in r.keys():
        value = r[key]
        if key.endswith("_json"):
            out[key[:-5]] = json.loads(value) if value else None
        else:
            out[key] = value
    return out
