"""
Knowledge base: the lessons in data/ and the chunks the default profile cuts them into.

GET /api/kb/documents          every document with its chapter, size and number of chunks
GET /api/kb/chunks?source=...  the chunks of one document, in reading order
"""

from fastapi import APIRouter, Query

from minirag import engine
from minirag.store import chapter_of

router = APIRouter(tags=["knowledge"])


@router.get("/kb/documents")
def documents(profile: str | None = None):
    _, p = engine.get_profile(profile)
    docs = engine.documents()
    chunks = engine.chunks(p["strategy"], p["size"], p["overlap"])
    counts: dict[str, int] = {}
    for c in chunks:
        counts[c.metadata.get("source", "")] = counts.get(c.metadata.get("source", ""), 0) + 1
    out = []
    for d in docs:
        source = d.metadata.get("source", "")
        out.append({"source": source, "file": source.split("/")[-1], "chapter": chapter_of(source),
                    "chars": len(d.page_content), "chunks": counts.get(source, 0)})
    return {"strategy": p["strategy"], "size": p["size"], "overlap": p["overlap"], "documents": out,
            "total_chunks": len(chunks)}


@router.get("/kb/chunks")
def chunks(source: str = Query(...), profile: str | None = None):
    _, p = engine.get_profile(profile)
    rows = [c for c in engine.chunks(p["strategy"], p["size"], p["overlap"]) if c.metadata.get("source") == source]
    return {"source": source, "chunks": [{"n": n, "section": c.metadata.get("section", ""), "chars": len(c.page_content),
                                          "text": c.page_content} for n, c in enumerate(rows, start=1)]}
