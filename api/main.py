"""
api/main.py: the FastAPI app.

Run it from the project folder (with .venv active):

    uvicorn api.main:app --port 8000 --reload

Every route calls the minirag/ core, so the API runs the same pipeline as eval_cli.py and the
Streamlit pages. Interactive docs: http://localhost:8000/docs

When web/dist exists (after `npm run build` in web/), the built React app is served from the same
port, so one command runs the whole app.
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import agents, chat, evals, health, kb, runs

WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"

app = FastAPI(title="MiniRag API", version="0.1.0",
              description="Agentic RAG over the MiniRag lessons: chat, run logs, evaluation, knowledge base.")

# The Vite dev server (web/, port 5173) calls the API from another port during development.
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])

for module in (health, chat, runs, evals, agents, kb):
    app.include_router(module.router, prefix="/api")

if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        """Any other path is a page of the React app (client-side routing)."""
        file = WEB_DIST / path
        if path and file.is_file():
            return FileResponse(file)
        return FileResponse(WEB_DIST / "index.html")
