"""Turn graph state, Documents and SQLite rows into plain JSON for the API."""

import json
from urllib.parse import urlparse



def source(n: int, path: str, section: str = "", text: str = "") -> dict:
    """One numbered source as the chat shows it: [n] in the answer points to it."""
    if str(path).startswith(("http://", "https://")):  # a web page found by web search
        file = urlparse(str(path)).netloc.removeprefix("www.")
        return {"n": n, "label": f"{file} › {section}" if section else file, "file": file, "path": path,
                "section": section, "text": text, "web": True}
    file = str(path).split("/")[-1]
    where = section.split(" > ")[-1] if section else ""
    return {"n": n, "label": f"{file} › {where}" if where else file, "file": file, "path": path,
            "section": section, "text": text}


def source_of(doc, n: int) -> dict:
    """A source from a live Document (while the agent runs)."""
    meta = getattr(doc, "metadata", {}) or {}
    return source(n, meta.get("source", ""), str(meta.get("section", "") or ""), getattr(doc, "page_content", ""))


def saved_sources(raw: str | None) -> list[dict]:
    """The sources of a saved run (runs.sources_json). Runs saved before the text was kept hold [path, section]."""
    out = []
    for n, item in enumerate(json.loads(raw) if raw else [], start=1):
        if isinstance(item, dict):
            out.append(source(n, item.get("path", ""), item.get("section", ""), item.get("text", "")))
        else:
            path, section = (list(item) + ["", ""])[:2]
            out.append(source(n, path, section))
    return out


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
