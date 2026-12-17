"""
GET /api/health: the "doctor" of the app (level 1.4 of the upgrade plan). Checks Ollama and the
model names in .env, Qdrant (server or local mode), what is loaded, and the run store.
GET /api/profiles: the pipeline profiles of config/profiles.toml.
POST /api/warm: load a profile's models now, so the first question does not wait.
"""

import time

import httpx
from fastapi import APIRouter

from minirag import basics as step01
from minirag import engine, runstore
from minirag import store as vector_db

router = APIRouter(tags=["health"])


def check(name: str, fn) -> dict:
    start = time.perf_counter()
    try:
        detail = fn()
        ok = detail.pop("ok", True) if isinstance(detail, dict) else True
        return {"name": name, "ok": ok, "ms": round((time.perf_counter() - start) * 1000), **(detail or {})}
    except Exception as error:
        return {"name": name, "ok": False, "ms": round((time.perf_counter() - start) * 1000),
                "error": f"{type(error).__name__}: {str(error)[:300]}"}


def ollama() -> dict:
    tags = httpx.get(f"{step01.OLLAMA_BASE_URL}/api/tags", timeout=3).json()
    names = [m["name"] for m in tags.get("models", [])]
    wanted = step01.OLLAMA_MODEL
    have = wanted in names or f"{wanted}:latest" in names
    out = {"ok": have, "model": wanted, "models": names}
    if not have:
        out["hint"] = f"Chạy `ollama pull {wanted}` hoặc sửa OLLAMA_MODEL trong .env."
    return out


def qdrant() -> dict:
    collections = vector_db.list_collections()
    return {"mode": vector_db.mode(), "where": vector_db.where(), "collections": len(collections)}


def store() -> dict:
    conn = runstore.connect()
    return {"path": str(runstore.DB_PATH), "runs": conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
            "eval_runs": conn.execute("SELECT COUNT(*) FROM eval_runs").fetchone()[0]}


@router.get("/health")
def health():
    checks = [check("ollama", ollama) if step01.LLM_PROVIDER == "ollama" else
              {"name": "llm", "ok": True, "provider": step01.LLM_PROVIDER},
              check("qdrant", qdrant), check("run_store", store)]
    loaded = {k: engine.is_loaded(k) for k in ("docs", "embeddings", "store", "bm25", "reranker", "graph")}
    return {"ok": all(c["ok"] for c in checks), "checks": checks, "loaded": loaded,
            "settings": {"provider": step01.LLM_PROVIDER, "ollama_model": step01.OLLAMA_MODEL,
                         "embedding": step01.EMBEDDING_MODEL, "num_ctx": step01.ANSWER_NUM_CTX}}


@router.get("/profiles")
def profiles():
    items = engine.load_profiles()
    return {"profiles": [{"name": name, "label": p.get("label", name), "settings": engine.pipeline_settings(p)}
                         for name, p in items.items()]}


@router.post("/warm")
def warm(profile: str | None = None):
    name, p = engine.get_profile(profile)
    return {"profile": name, "seconds": engine.warm(p)}
