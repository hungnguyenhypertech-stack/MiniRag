# MiniRag: an agentic RAG app, and a course that builds it step by step

The project has two separate apps on one shared core (`minirag/`):

- **MiniRag** (`./start_app.sh`): the app to use. A FastAPI backend and a React web app: chat with a LangGraph agent that cites its sources, follow-up questions, a log of every run (each step, each LLM call, tokens, timings) and an evaluation dashboard.
- **Học RAG** (`./start_learn.sh`): the course. A Streamlit app with ten lessons that add one best practice at a time: chunking, hybrid search, reranking, citations, evaluation, the agent, logging, data types and common failures. Each lesson also has a short Python script you can run in the terminal.

Both run the same pipeline code, so what a lesson teaches is exactly what the app runs. The UI text is in Vietnamese.

- **Knowledge base:** Vietnamese math lessons in `data/cognition-compendium/` (matrices, calculus, statistics, probability), saved as HTML.
- **LLM:** a local model through **Ollama** (free, the default) or **Claude** through the Anthropic API.
- **Embeddings and reranking:** free local models from Hugging Face, downloaded on first use.
- **Vector database:** **Qdrant**, either in Docker or in local file mode when no server is running.

If Python is new to you, read [learn/PYTHON_PRIMER.md](learn/PYTHON_PRIMER.md) first.

---

## 1. Requirements

| Item | Needed for | Notes |
|---|---|---|
| **Python 3.12 or newer** | everything | Tested on 3.12. The code uses f-string syntax that older versions reject, and macOS ships 3.9. Install with `brew install python@3.12` or from python.org. |
| **About 7 GB of free disk space** | Python packages and models | PyTorch alone is about 2 GB, and the default embedding model and reranker about 3.5 GB. The models are downloaded once into `~/.cache/huggingface`. |
| **Internet access on first run** | installing packages, downloading models | You can run offline after that. |
| **Ollama** (https://ollama.com) | the default LLM | Not needed if you use Claude. A machine with 16 GB of RAM or more is recommended for `gemma4`. |
| **Anthropic API key** | only if `LLM_PROVIDER=anthropic` | Create one at https://console.anthropic.com. |
| **Docker** | optional, Qdrant server and dashboard | Without it, the app stores vectors in `qdrant_local/`. |

---

## 2. Install (about 10 minutes)

Run these from the project folder.

**macOS / Linux**

```bash
python3.12 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install --upgrade pip && pip install -r requirements.txt
```

```bash
cp .env.example .env
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

### Configure `.env`

Open `.env` in an editor. The defaults work as they are if you use Ollama.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` (local, free) or `anthropic` (Claude). You can also switch on most pages in the app. |
| `OLLAMA_MODEL` | `gemma4` | The exact name shown by `ollama list`. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Change this if Ollama runs on another machine. |
| `ANTHROPIC_API_KEY` | (empty) | Required only for `anthropic`. |
| `RAG_CLAUDE_MODEL` | `claude-opus-5-5` | The Claude model used by every step. |
| `RAG_CLAUDE_EFFORT` | `low` | Claude effort level: `low`, `medium` or `high`. |
| `EMBEDDING_MODEL` | `Qwen/Qwen3-Embedding-0.6B` | Local embedding model that handles both Vietnamese and English. The pages also offer `intfloat/multilingual-e5-small` (the old default: smaller, about 10x faster to embed), `BAAI/bge-m3` and `AITeamVN/Vietnamese_Embedding`. |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Cross-encoder used to rerank. Runs in float16 on a GPU. On a machine with little RAM, use `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (the old default). |
| `QDRANT_URL` | `http://localhost:6333` | The Qdrant server address. |
| `CONTEXT_NUM_CTX` | `16384` | Ollama context window for contextual chunking on page 02. |

Keep your API key in `.env` only. `.gitignore` already excludes the file, so don't commit it or send it to anyone.

### Set up the LLM (Ollama, the default)

```bash
ollama pull gemma4
```

Ollama runs in the background after you install it. Check that it's up with `ollama list`.

### Start Qdrant (optional)

```bash
docker run -d --name qdrant --restart unless-stopped -p 6333:6333 -p 6334:6334 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant
```

After the first time, start it with `docker start qdrant`. The dashboard is at http://localhost:6333/dashboard. If no Qdrant server is reachable, the app switches to local mode on its own and saves vectors in `qdrant_local/`.

---

## 3. Run

Both apps start from the project folder. On macOS you can also double-click `start_app.command` or `start_learn.command` in Finder: each opens a Terminal window that runs the matching script (close the window or press Ctrl+C to stop). **Node.js 20 or newer** is needed for the MiniRag web app (`npm`); the start script installs its packages the first time.

### MiniRag, the app

```bash
./start_app.sh
```

Open http://localhost:5173. The script starts the API on port 8000 (interactive docs at http://localhost:8000/docs) and the web app on port 5173; Ctrl+C stops both. If a port is busy (often an earlier run still going), it stops with a message; other ports: `API_PORT=8001 WEB_PORT=5174 ./start_app.sh`. Screens:

| Screen | What it shows |
|---|---|
| Hỏi đáp | Chat with the agent: its steps light up as it works, the answer streams in, every sentence links to its numbered source. Follow-up questions ("còn nó thì sao?") are rewritten with the chat history before the search. Past conversations under "Lịch sử chat". The "Tìm trên web" switch (off by default) lets the agent search the web when the documents have no answer, then answer from the pages with links; the question is then sent to the search engines. The "Graph search" switch (off by default, lesson 11) adds the GraphRAG entity graph as a third candidate list next to vector and BM25, before the reranker; it only reaches chunks that are already in the graph (see Dữ liệu). |
| Nhật ký chạy | Every run with its steps on a timeline, each LLM call with prompt, response and tokens, and the chunks each search returned. |
| Đánh giá | Live numbers of real runs (time, grounding, refusals, tokens, per step), golden-set evaluation runs, and a comparison of two runs per tag with the noise band. Evaluations can be started from here. |
| Agent, Tình trạng | The agent's steps and prompts, and a check of Ollama, Qdrant and the run log. |
| Dữ liệu | Add documents (files, a URL, or text written in the app; PDF and Word become Markdown), open a document to read its chunks or edit its raw text, rename it or move it to another folder (tab "Nội dung"), and remove it. Removed documents and the old version before every edit go to `var/trash/`; the "Thùng rác" list at the bottom puts a file back, or deletes it for good. The "Vector DB (index)" card updates the index (embeds only new chunks) or, under "Build lại", rebuilds the collection from the embedding cache or embeds every chunk again. The Qdrant card lists the app's collections and can drop the ones the agent does not use. The "Graph (GraphRAG)" card and the "graph x/y" label on each document show which documents are in the entity graph; "Trích xuất phần còn thiếu" (or the button above a document) lets the LLM read the missing chunks in the background, about 11 s per chunk with gemma4, "Dừng" stops it after the current chunk, and "Build graph" builds the graph from the extraction cache now (no LLM call) and shows its size and most connected entities. The Golden set card says whether each golden set still matches the documents; when one is out of date, the Đánh giá screen and the measuring pages of the lessons show a warning. After updating a golden set, press "Đánh dấu đã cập nhật" (it writes `eval/golden/data_snapshot.json`). |
| Golden set | Build and edit the golden sets in `eval/golden/`: make a new set (empty or a copy), let the LLM draft questions from chosen documents (one fact, two chunks, or a question the documents do not answer; optional variants without diacritics and in English), read and fix each question, "Thử tìm" to see where the retrieval ranks its evidence, mark it "Đã duyệt", save (the old file is kept in `var/golden_backups/`), then measure the whole set or only the reviewed questions with `eval_cli --retrieval-only`; the run shows up on the Đánh giá screen. A generated question is kept only when its evidence is copied word for word from its chunk. |

Runs are logged in `var/minirag.db` (SQLite). Pipeline settings are named profiles in `config/profiles.toml`.

### Học RAG, the lessons

```bash
./start_learn.sh
```

Open http://localhost:8501. The menu has the eleven lessons in two groups (main path 01 to 07, bonus 08 to 11); every lesson ends with links to the previous and next one and a glossary.

| Lesson | File in `learn/` | What it teaches | Calls the LLM? |
|---|---|---|---|
| 01 Minimal RAG | `app.py` (uses `01_minimal_rag.py`) | The whole pipeline: load, chunk, embed, store, retrieve, generate | Yes |
| 02 Chunking | `app_02_chunking.py` | Chunking strategies compared on a golden set, plus contextual chunking and parent-child chunking (strategy F) | Only for contextual chunking |
| 03 Hybrid search | `app_03_hybrid.py` | BM25 + vector search fused with RRF, then the same hybrid inside Qdrant (sparse vectors, weighted RRF, filter by chapter) | No |
| 04 Reranking | `app_04_reranking.py` | Two-stage retrieval with a cross-encoder | No |
| 05 Citations | `app_05_citations.py` | Answers with numbered, checked sources | Yes |
| 06 Evaluation | `app_06_evaluation.py` | Retrieval metrics + LLM-as-judge, runs saved and compared | Yes |
| 07 Agentic RAG | `app_07_agentic.py` | A LangGraph agent that routes, searches, checks whether the sources are enough, and rewrites; optional HyDE, step-back and decomposition | Yes |
| 08 Bonus: logging and traces | `app_08_logging.py` | Tracing every step to `logs/traces.jsonl` and finding the step that lost the evidence | Optional (a switch on the page) |
| 09 Bonus: data types | `app_09_data_types.py` | Detecting and parsing PDF, Word, Excel/CSV, images, audio and zip files | No |
| 10 Bonus: RAG challenges | `app_10_challenges.py` | Common failure points, a symptom-based diagnosis and a production checklist | No |
| 11 Bonus: GraphRAG | `app_11_graphrag.py` | An entity graph built by the LLM, graph search as a third list before the reranker, communities and global search, and a Zero-style graph without any LLM. Study guide: `docs/GRAPHRAG_GUIDE_vi.md` | The extraction cache (`learn/11_graphrag.py extract`, about 2.5 h with gemma4); the Zero-style tab needs nothing extra |

**First run:** the first lesson or question downloads the embedding model (about 1.2 GB) and the reranker (about 2.3 GB), then embeds `data/` and stores the vectors in Qdrant. Later runs reuse them, so they start much faster.

**Qdrant in local mode:** without a working Qdrant server, vectors are stored in `qdrant_local/`, which only one program can open at a time. Then run either the app or the lessons, not both, or start the Qdrant server (section 2).

### The terminal scripts

These are the same ideas without a UI. They're useful for reading the code top to bottom.

```bash
python learn/01_minimal_rag.py "MAP khác MLE ở điểm nào?"
```

| Script | Topic | Needs |
|---|---|---|
| `01_minimal_rag.py` | Minimal pipeline | The LLM set in `.env` |
| `02_chunking.py` | Chunking compared on `golden_set_vi.json` | Nothing extra |
| `03_hybrid_search.py` | Hybrid search | Nothing extra |
| `04_reranking.py` | Reranking | Nothing extra |
| `05_citations.py` | Citations API | `ANTHROPIC_API_KEY` |
| `06_evaluation.py` | Evaluation with Claude as judge (about 26 calls) | `ANTHROPIC_API_KEY` |
| `07_agentic_rag.py` | Agentic RAG with LangGraph | `ANTHROPIC_API_KEY` |
| `11_graphrag.py` | GraphRAG: `extract`, `stats`, `ask`, `communities`, `global` | Ollama (gemma4) for `extract` and summaries |

The lessons import the shared code as `rag_lib` (`learn/rag_lib.py`); it lives in `minirag/`, and `minirag/lib.py` says which module holds each section.

### Evaluating from the terminal (`eval/eval_cli.py`)

`eval/eval_cli.py` scores the default pipeline (strategy C, hybrid search, rerank, top 4) on the shared 60-question golden set `eval/golden/golden_set_all_vi.json`. With `--retrieval-only` it makes no LLM calls and takes about a minute with the default models on a machine with a GPU (about 20 seconds with the old, smaller models).

```bash
python eval/eval_cli.py --retrieval-only
```

```bash
python eval/eval_cli.py --retrieval-only --embedding BAAI/bge-m3 --reranker BAAI/bge-reranker-v2-m3 --compare latest
```

It reports hit@k, MRR, recall@1/5/10 and nDCG@10, broken down by category and tag, plus the refusal rates of the rerank threshold on `not_in_docs` and answerable questions, the embedding time and the memory used. Each run is saved in `eval_runs/cli_<time>.json`. `--compare latest` prints the run next to the previous one and exits with code 1 if recall@5 dropped. At load, the script stops if an evidence snippet of an answerable question is not in `data/`.

Useful options: `--embedding`, `--reranker` (or `none`), `--search vector|hybrid|bm25`, `--threshold`/`--floor` (or `--threshold none`), `--k`, `--candidates`, `--split dev|holdout`, `--sweep` (tables for tuning the threshold), `--fresh-embed` (re-embed in memory to time it). Without `--retrieval-only` it also answers each question and grades it with the LLM-as-judge of page 06, which takes about two LLM calls per question; use `--questions N` or `--category summary,reasoning` to try a few first.

Chunking and context options (level 4):

- `--strategy A|B|C|F` with `--size`/`--overlap` for B and C. `F` is parent-child: children are searched and each hit is swapped for its parent before rerank, so every score is read from the parents. Tune it with `--parent-size`, `--child-size`, `--child-overlap`, and drop the `[file | section]` line from the children with `--no-header`.
- `--mmr 0.7` reorders the reranked list with Maximal Marginal Relevance to push near-duplicate chunks down.
- `--neighbours` glues the neighbouring chunk onto every top-k chunk that is cut mid-sentence.
- The report also shows the average size of the top k and `recall within N chars` (`--budget-chars`, default 5000), which compares strategies with small and big chunks at the same prompt size.

The defaults stay strategy C 800/100 with MMR and neighbours off; `docs/labs/04-chunking.md` explains why.

Hybrid search options (level 5):

- `--hybrid-backend python|qdrant`: `python` (default) runs BM25 in memory and fuses in Python, like page 03. `qdrant` stores a sparse vector per chunk (built from the same `tokenize()`, with Qdrant's IDF modifier) next to the dense vector and sends one Query API call with a dense and a sparse prefetch fused by RRF. Both give the same scores; strategy F works with both. `--sparse-values bm25|count` picks the sparse weights (default `bm25`).
- `--rrf-weights 0.7,0.3`: weighted RRF as dense,sparse, for both backends (plain RRF by default).
- `--tokenizer bigram|syllable|pyvi|underthesea|pyvi-words|underthesea-words`: how the keyword side cuts Vietnamese text (default `bigram`). The word segmenters need `pyvi` or `underthesea` from `requirements.txt`.
- `--chapter "chapter 04 - statistics"` (qdrant backend): search one chapter only, filtered inside the query.

`docs/labs/05-hybrid-qdrant.md` has the numbers and explains why the defaults (Python backend, plain RRF, bigram) stay.

Agent options (level 6): `--agentic` answers every question with the LangGraph agent of page 07 and grades it with the judge of page 06.

- `--grader new|old`: `new` (default, also the page default) asks whether the kept sources are enough to answer the whole question; if not, the agent searches again for the missing part and refuses when the retries run out. `old` only asks whether each source is relevant.
- `--hyde`, `--stepback`, `--decompose`: add the query-expansion nodes (also checkboxes in the sidebar of page 07). Each one costs one more LLM call per question.
- `--ids l6` runs the fixed 22-question subset used in the lab (or pass ids, e.g. `--ids mh-001,nid-001`); `--max-retries` and `--max-queries` match the page sliders.
- The report adds coverage (share of questions answered), selective accuracy (share fully correct among the answered ones), refusal rates, LLM calls and seconds per question, overall and per category and tag. The file is written after every question; `--resume FILE` goes on with a stopped run, and `--report FILE...` prints one markdown table for several saved runs.

An agent run takes 2 to 3 minutes per question with gemma4 on a laptop, so start with a few questions and run the rest in the background.

Lab notes with the measured numbers are in `docs/labs/`: `00-baseline.md` (baseline and noise), `03-models.md` (embedding and reranker comparison), `04-chunking.md` (parent-child chunking, MMR and neighbouring chunks) `05-hybrid-qdrant.md` (hybrid search in Qdrant, weighted RRF, Vietnamese word segmentation, filter by chapter) `06-agentic.md` (sufficiency grader, HyDE, step-back and decomposition in the agent) and `11-graphrag.md` (graph search with the entity graph and the Zero-style graph, `--graph`, `--graph-kind zero`).

---

## 4. Deploy to a server

The app is a training tool for a small group. It has **no login**, and some buttons change data on the server: page 02 can reset the vector database and page 08 can delete the trace log. Run it inside your company network or behind a VPN or reverse proxy with authentication. **Don't expose it directly to the internet.**

The steps below assume a Linux VM (Ubuntu 22.04 or newer) with 16 GB of RAM or more, or a GPU, if Ollama runs on the same machine.

**1. Copy the project and install** (see section 2):

```bash
sudo mkdir -p /opt/minirag && sudo chown "$USER" /opt/minirag
```

```bash
cd /opt/minirag && python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
cp .env.example .env && chmod 600 .env
```

**2. Start the backing services:**

```bash
curl -fsSL https://ollama.com/install.sh | sh && ollama pull gemma4
```

```bash
docker run -d --name qdrant --restart unless-stopped -p 127.0.0.1:6333:6333 -v /opt/minirag/qdrant_storage:/qdrant/storage qdrant/qdrant
```

Binding Qdrant to `127.0.0.1` keeps it reachable only from the server itself.

**3. Run Streamlit as a service.** Create `/etc/systemd/system/minirag.service`, replacing `minirag` in `User=` with the account that owns `/opt/minirag`:

```ini
[Unit]
Description=Học RAG lessons (Streamlit)
After=network-online.target docker.service

[Service]
User=minirag
WorkingDirectory=/opt/minirag/learn
ExecStart=/opt/minirag/.venv/bin/streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now minirag
```

Check the logs with `journalctl -u minirag -f`.

**4. Put a reverse proxy in front** (nginx, Caddy or your company gateway) to handle HTTPS and login, and forward traffic to `127.0.0.1:8501`. Streamlit uses WebSockets, so the proxy must pass the `Upgrade` and `Connection` headers. With nginx:

```nginx
location / {
    proxy_pass http://127.0.0.1:8501;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_set_header Host $host;
    proxy_read_timeout 86400;
}
```

**5. Warm up.** Open each page once after deploying, so the models download and the vectors are built before learners arrive.

**Updating:** copy the new files over, keep `.env`, then run `.venv/bin/pip install -r requirements.txt` and `sudo systemctl restart minirag`.

**Using Claude instead of Ollama:** set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` in `.env`. You can then skip Ollama, and the server only needs about 4 GB of RAM (about 2 GB with the old, smaller models: see `RERANKER_MODEL` and `EMBEDDING_MODEL`).

**Without a GPU:** the default models run in float32 on a CPU. Measured on an Apple M5 CPU, embedding the lessons once takes about 2.5 minutes with `Qwen/Qwen3-Embedding-0.6B` and reranking takes about 2.4 s per question with `BAAI/bge-reranker-v2-m3`. The old defaults take 11 s and 0.3 s. Numbers for each model are in `docs/labs/03-models.md`.

---

## 5. Files the app creates

All of these are listed in `.gitignore`. You can delete any of them, and the app rebuilds it when needed.

| Path | Created by | Contents |
|---|---|---|
| `.venv/` | install step | Python packages |
| `qdrant_storage/` | Qdrant Docker container | Vector database (server mode) |
| `qdrant_local/` | app, when no Qdrant server runs | Vector database (local mode) |
| `context_cache.json` | page 02, contextual chunking | Context written by the LLM for each chunk. Rebuilding it takes many LLM calls, so keep it if you can. |
| `eval_runs/` | `eval/eval_cli.py`, lesson 06, the app's Đánh giá screen | Saved evaluation runs (JSON + CSV) |
| `var/minirag.db` | the app, `eval_cli.py`, lessons 06 and 07 | Run log and evaluation results (SQLite) |
| `logs/traces.jsonl` | page 08 | One JSON trace per question |
| `var/graphrag/` | lesson 11, `learn/11_graphrag.py`, `eval_cli.py --graph` | `extract_cache.jsonl` (entities and relations per chunk: about 2.5 h of gemma4, keep it), community summaries, cached vectors of entity names and chunks |
| `eval_results.json` | `06_evaluation.py` | Results of the terminal evaluation |

---

## 6. Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for anthropic>=...` | Your Python is too old (often macOS's built-in 3.9). Recreate `.venv` with Python 3.12 or newer. |
| `SyntaxError: f-string expression part cannot include a backslash` | Python older than 3.12. Recreate `.venv` with Python 3.12 or newer. |
| `ModuleNotFoundError` | Run `./deps.sh` (the start scripts also run it). It installs `requirements.txt` into `.venv`, with `uv` if you have it, else `python -m pip`. |
| `zsh: command not found: pip` | `pip` is not on your PATH (a `.venv` made by `uv` has no `pip`). Use `./deps.sh`, or `uv pip install --python .venv/bin/python -r requirements.txt`. |
| `Connection refused` to `localhost:11434` | Ollama isn't running. Start the Ollama app or run `ollama serve`. |
| `model "gemma4" not found` | Run `ollama pull gemma4`, or set `OLLAMA_MODEL` to a name from `ollama list`. |
| Authentication error from Anthropic | Check that `.env` sits in the project folder and contains `ANTHROPIC_API_KEY=...`. |
| App shows "Qdrant local mode" | No Qdrant server at `QDRANT_URL`. That's fine; run `docker start qdrant` if you want the server and dashboard. |
| Page says "server Qdrant báo lỗi ..., đã lưu bằng local mode" | The Qdrant server is up but can't create a collection, often because the `qdrant_storage/` folder it mounts was deleted. The app keeps working in local mode. To fix the server, recreate the container with the `docker run` command in section 2 (collections in a deleted folder are lost and get rebuilt). |
| Model download hangs | The first run needs access to huggingface.co. Behind a proxy, set `HTTPS_PROXY`. |
| The first question is slow | Models load and documents are embedded once. Later questions are fast. |
| Port 8501 already in use | `LEARN_PORT=8502 ./start_learn.sh` |
| Port 8000 or 5173 already in use | Another copy is running (often an earlier `./start_app.sh`). Stop it, or `API_PORT=8001 WEB_PORT=5174 ./start_app.sh`. |
| Try changes on a copy without touching your documents | Start a second app on a copy: `MINIRAG_DATA_DIR=/path/copy/data MINIRAG_GOLDEN_DIR=/path/copy/golden MINIRAG_TRASH_DIR=/path/copy/trash MINIRAG_DB=/path/copy/minirag.db MINIRAG_QDRANT_LOCAL_DIR=/path/copy/qdrant_local API_PORT=8001 WEB_PORT=5174 ./start_app.sh`. Each variable moves one folder or file; leave one out to share it with the main app. Collections on the Qdrant server are still shared. |

---

## 7. Project structure

```
MiniRag/
├── start_app.sh              start the MiniRag app (API + web)
├── start_learn.sh            start the lessons (Streamlit)
├── README.md, requirements.txt, requirements-dev.txt, .env.example
│
├── minirag/                  SHARED CORE, used by the app, the lessons and eval_cli
│   ├── basics.py             settings, loader, embeddings, LLM (shared copy of lesson 01)
│   ├── common.py             model lists, golden-set paths, token budgets
│   ├── chunking.py           chunking strategies A to F, contextual chunking
│   ├── retrieval/            keyword.py (BM25, RRF), rerank.py, pipeline.py (hybrid + rerank + threshold)
│   ├── store.py              Qdrant (dense and hybrid collections)
│   ├── citations.py, generation.py   answers with numbered sources, citation check
│   ├── agents/graph.py       the LangGraph agent
│   ├── conversation.py       follow-up questions rewritten with the chat history
│   ├── websearch.py          web search fallback (ddgs: Google, DuckDuckGo, Bing; no API key)
│   ├── evaluation/           metrics, LLM judge, agent and multi-turn evaluation
│   ├── engine.py             builds the pipeline from a profile in config/profiles.toml
│   ├── runstore.py           run log and evaluation results in var/minirag.db
│   ├── tracing.py            traces (lesson 08) and the masking of personal data used by the run log
│   ├── graphrag.py           lesson 11: entity extraction, graph, graph search, communities
│   ├── graphrag_zero.py      lesson 11: kNN graph of chunks, no LLM (Zero-style)
│   └── lib.py                one import for the lessons and eval_cli (what rag_lib used to offer)
│
├── api/                      THE APP'S BACKEND (FastAPI): main.py, routes/, jobs.py
├── web/                      THE APP'S FRONTEND (React + Vite + TypeScript)
│   └── src/  screens/ (one file per screen, plus chatStore/evalJobs that keep state across screens),
│             lucian/ (Lucian UX/UI elements), lib/ (API, SSE, text), styles/ (tokens, layout)
│
├── learn/                    THE LESSONS (Streamlit)
│   ├── app.py                entry point: menu, home page, lesson 01
│   ├── app_02_ … app_11_*.py lessons 02 to 11
│   ├── 01_ … 07_*.py, 11_graphrag.py   terminal versions of lessons 01 to 07 and 11
│   ├── ui_help.py, pipeline_diagram.py   help text, glossary, pipeline diagram
│   ├── rag_lib.py, vector_db.py, rag_trace.py   short names the lessons import
│   ├── .streamlit/config.toml   theme of the lessons
│   └── PYTHON_PRIMER.md
│
├── eval/                     EVALUATION: eval_cli.py and golden/ (the golden sets)
├── config/profiles.toml      named pipeline settings for the app
├── data/                     knowledge base: Vietnamese math lessons (HTML)
├── docs/                     plans, lab notes (docs/labs/), guides
└── tests/                    pytest: core parity, run store, API
```

Rule of thumb: code used by more than one of the app, the lessons and `eval_cli` goes in `minirag/`; code that only draws a screen stays in `web/` (app) or `learn/` (lessons).
