"""
Settings, document loading, models and token budgets (was rag_lib.py section 0).
"""

import functools
import html
import json
import os
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from minirag import basics as step01


# =============================================================================
# Section 0: settings, loading documents, models
# =============================================================================

# PROJECT_DIR is the project folder (the parent of minirag/). The "/" operator joins paths.
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = step01.DATA_DIR  # MINIRAG_DATA_DIR in .env or the environment moves it
# Golden sets (test questions with evidence) live in eval/golden/.
GOLDEN_DIR = Path(os.getenv("MINIRAG_GOLDEN_DIR") or PROJECT_DIR / "eval" / "golden").resolve()

# Golden sets = test questions + a short "evidence" text that the right chunk
# must contain. Name shown in the UI -> file.
GOLDEN_SETS = {
    "Vietnamese lessons (golden_set_vi.json)": GOLDEN_DIR / "golden_set_vi.json",
}
GOLDEN_SET_PATH = GOLDEN_SETS["Vietnamese lessons (golden_set_vi.json)"]  # the default

# Short "keyword style" queries: exact names, formulas and numbers. This is
# where BM25 keyword search usually beats vector search (used by step 03).
# ("Clairaut" was removed on Dec 7: measured, vector search found it first, BM25 only 3rd.)
KEYWORD_QUERIES_VI = [
    {"question": "Beta(2, 2)", "evidence": "8/12 ≈ 0,667"},
    {"question": "P(10, 3)", "evidence": "= 720"},
    {"question": "weight decay", "evidence": "tiên nghiệm Gauss trên trọng số"},
    {"question": "Q3 + 1,5 × IQR", "evidence": "Q1 − 1,5 × IQR"},
]

# One question set per web page (03-07), in the same format as golden_set_vi.json
# plus "category" (which test group) and "why" (what the question shows, with the
# ranks measured on Dec 7 for strategy C, 800/100). Open the JSON files to read them.
PAGE_QUESTION_SETS = {
    "03": GOLDEN_DIR / "golden_set_hybrid_vi.json",
    "04": GOLDEN_DIR / "golden_set_rerank_vi.json",
    "05": GOLDEN_DIR / "golden_set_citations_vi.json",
    "07": GOLDEN_DIR / "golden_set_agentic_vi.json",
}

# Step 1 (01_minimal_rag.py) has the loader for data/ and the embedding setup.
# We reuse them so every step reads the same files with the same model.
# (A module name can't start with a digit in an "import" line, hence importlib.)

# os.getenv("NAME", "default") reads an environment variable, with a fallback.
CLAUDE_MODEL = os.getenv("RAG_CLAUDE_MODEL", "claude-opus-5-5")
# Effort controls how much Claude thinks before answering. Grounded Q&A over a
# few short chunks is easy, so "low" is fast and cheap. Try "medium" or "high"
# for harder, multi-step questions.
CLAUDE_EFFORT = os.getenv("RAG_CLAUDE_EFFORT", "low")

# The embedding model is set in 01_minimal_rag.py (EMBEDDING_MODEL in .env,
# default Qwen/Qwen3-Embedding-0.6B, which understands Vietnamese and English).
EMBEDDING_MODEL = step01.EMBEDDING_MODEL

# Embedding models offered in the dropdowns of the web pages, with a one-line note
# (Vietnamese, shown in the UI). Level 3 of docs/UPGRADE_PLAN_vi.md compared them on
# golden_set_all_vi.json: see docs/labs/03-models.md for the numbers.
# Query/passage labels for each model are set in 01_minimal_rag.embedding_prefixes().
EMBEDDING_MODELS = {
    "Qwen/Qwen3-Embedding-0.6B":
        "Đây là model mặc định, một model đa ngôn ngữ của Qwen (0,6B tham số, vector 1024 chiều, tải về "
        "khoảng 1,2 GB). "
        "Trên golden set, model này tìm đúng chunk nhiều hơn hẳn e5-small. Câu hỏi được thêm một câu "
        "instruction, còn chunk thì không.",
    "intfloat/multilingual-e5-small":
        "Đây là model mặc định cũ. Model này nhỏ (118M tham số, vector 384 chiều, tải về khoảng 470 MB), "
        "hiểu tiếng Việt và tiếng Anh, và embed nhanh hơn Qwen3 khoảng 10 lần. Model chỉ đọc tối đa "
        "512 token và cần tiền tố query: / passage:.",
    "BAAI/bge-m3":
        "Đây là model đa ngôn ngữ lớn (568M tham số, vector 1024 chiều, tải về khoảng 2,3 GB). Model đọc "
        "được tới 8192 token và không cần tiền tố, nhưng embed chậm hơn e5-small khoảng 10 lần.",
    "AITeamVN/Vietnamese_Embedding":
        "Đây là bản bge-m3 được fine-tune thêm cho tiếng Việt (tải về khoảng 2,3 GB). License của model "
        "chưa rõ, nên bạn chỉ nên dùng nó để học và so sánh.",
}

# Multilingual cross-encoder. BAAI/bge-reranker-v2-m3 ranked the right chunk higher than
# the old default, cross-encoder/mmarco-mMiniLMv2-L12-H384-v1, with every embedding model we
# tried (docs/labs/03-models.md). It is bigger (~2.3 GB), so set RERANKER_MODEL in .env to the
# mMARCO model on a small machine. cross-encoder/ms-marco-MiniLM-L-6-v2 only understands English.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# Cross-encoders that Reranker accepts by name (any other Hugging Face cross-encoder works too).
RERANKER_MODELS = (
    "BAAI/bge-reranker-v2-m3",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

# Rerank score threshold (section 4): (threshold, floor) for each reranker.
#   threshold: chunks scoring below it are dropped from the prompt.
#   floor:     if every chunk is below the threshold, the top chunk is still kept when it
#              scores at least the floor. Below the floor the app refuses without calling
#              the LLM. Scores of different models live on different scales, so each model
#              has its own pair, tuned on golden_set_all_vi.json (docs/labs/03-models.md).
RERANK_THRESHOLDS = {
    "BAAI/bge-reranker-v2-m3": (0.1, 0.03),                    # scores from 0 to 1
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1": (-3.0, -4.8),  # logits, about -10 to 10
}

# The fixed answer when no chunk passes the floor (the same sentence the prompts ask for).
NO_ANSWER = "Tài liệu không có thông tin này."


def load_markdown_docs(data_dir: Path = DATA_DIR) -> list[Document]:
    """Read every file in data/ and its subfolders (.md, .txt, .html).

    A LangChain Document is just text (page_content) plus a dict of metadata.
    Keeping the file name in metadata is what makes citations possible later.
    The real work is done by load_documents() in 01_minimal_rag.py, which also
    turns HTML lessons into text with # headings. (The old name is kept so
    the step files don't need to change.)
    """
    return step01.load_documents()


def get_embeddings():
    """Return the embedding model from step 1 (downloaded once, runs locally)."""
    return step01.get_embeddings(EMBEDDING_MODEL)


def get_chat_model(**overrides):
    """Return Claude as a LangChain chat model.

    **overrides lets a caller change any setting, for example
    get_chat_model(effort="medium").
    """
    from langchain_anthropic import ChatAnthropic

    settings = {"model": CLAUDE_MODEL, "max_tokens": 4096, "effort": CLAUDE_EFFORT}
    settings.update(overrides)  # values in overrides replace the defaults
    return ChatAnthropic(**settings)  # ** unpacks the dict into keyword arguments


def build_vector_store(chunks: list[Document], embeddings=None) -> InMemoryVectorStore:
    """Embed the chunks and keep them in memory.

    In production you would use a persistent store such as pgvector, Qdrant,
    Chroma or Pinecone; they share almost the same LangChain interface.
    """
    store = InMemoryVectorStore(embedding=embeddings or get_embeddings())
    store.add_documents(chunks)
    return store


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[dict]:
    """Load the evaluation questions (default: golden_set_vi.json)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_chunks(chunks: list[Document]) -> str:
    """Turn retrieved chunks into one string to paste into a prompt."""
    parts = []
    # enumerate(..., start=1) gives (1, chunk), (2, chunk), ...
    for i, chunk in enumerate(chunks, start=1):
        # html.escape(..., quote=True) turns ' into &#x27;, so a name can't end the attribute early.
        source = html.escape(chunk.metadata.get("source", "unknown"), quote=True)
        section = html.escape(chunk.metadata.get("section", ""), quote=True)
        # escape_tags: a chunk can't close </chunk> and pretend the rest is an instruction.
        text = step01.escape_tags(chunk.page_content)
        # f"..." is an f-string: expressions inside {} are filled in.
        parts.append(f"<chunk id='{i}' source='{source}' section='{section}'>\n"
                     f"{text}\n</chunk>")
    return "\n\n".join(parts)


# --- How many chunks fit in the prompt --------------------------------------------
# Ollama only reads num_ctx tokens (01_minimal_rag.ANSWER_NUM_CTX) and silently cuts
# the rest. So we decide ourselves which chunks go in, and keep a list of those left out.
#
# We don't have the LLM's own tokenizer here, so we estimate. For the Vietnamese
# lessons with gemma4, one token is about 3 characters (measured with Ollama's
# prompt_eval_count). The estimate errs on the safe side: it counts a bit too many.
CHARS_PER_TOKEN = 3

# Room kept for the system prompt, the question and the answer itself.
PROMPT_RESERVE_TOKENS = 1024


def estimate_tokens(text: str) -> int:
    """Rough token count: number of characters divided by CHARS_PER_TOKEN."""
    return len(text) // CHARS_PER_TOKEN + 1


def build_context(chunks: list[Document], max_tokens: int, count_tokens=estimate_tokens):
    """Add chunks in rank order until the next one would go over max_tokens.

    Returns three things: (kept, dropped, used)
      kept:    the chunks that fit, best first
      dropped: the chunks left out (that chunk and every chunk after it)
      used:    how many tokens the kept chunks take
    count_tokens is the function that measures one text. Pass len to count characters.
    """
    kept, used = [], 0
    for chunk in chunks:
        size = count_tokens(chunk.page_content)
        if used + size > max_tokens:
            break  # stop here: this chunk and the ones after it don't fit
        kept.append(chunk)
        used += size
    dropped = chunks[len(kept):]  # everything after the last kept chunk
    return kept, dropped, used


def answer_token_budget() -> int:
    """How many tokens of chunks fit in an Ollama prompt: num_ctx minus the reserved room."""
    return step01.ANSWER_NUM_CTX - PROMPT_RESERVE_TOKENS


# --- The embedding model's own limit -------------------------------------------------
# multilingual-e5-small reads at most 512 tokens. sentence-transformers cuts a longer
# chunk WITHOUT a warning, so the end of the chunk is never embedded.

@functools.lru_cache(maxsize=4)  # load each tokenizer once, then reuse it
def embedding_tokenizer(model_name: str):
    from transformers import AutoTokenizer  # installed together with sentence-transformers

    return AutoTokenizer.from_pretrained(model_name)


# How many tokens each embedding model reads (sentence-transformers' max_seq_length).
# Qwen3-Embedding ships no sentence_bert_config.json, so its limit is written here.
EMBEDDING_MAX_TOKENS = {"Qwen/Qwen3-Embedding-0.6B": 32768}


@functools.lru_cache(maxsize=8)
def embedding_max_tokens(model_name: str) -> int | None:
    """The model's own token limit, or None when unknown (then the tokenizer's limit is used)."""
    if model_name in EMBEDDING_MAX_TOKENS:
        return EMBEDDING_MAX_TOKENS[model_name]
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(model_name, "sentence_bert_config.json")  # cached after the first time
        return int(json.loads(Path(path).read_text())["max_seq_length"])
    except Exception:
        return None


def embedding_token_counts(texts: list[str], model_name: str = EMBEDDING_MODEL) -> tuple[list[int], int]:
    """Count tokens with the embedding model's own tokenizer.

    Returns (one count per text, the model's limit). E5 models read the text with
    "passage: " in front, so that prefix is counted too.
    """
    tokenizer = embedding_tokenizer(model_name)
    limit = embedding_max_tokens(model_name) or tokenizer.model_max_length
    if limit > 100_000:  # some tokenizers store a huge number meaning "not set"
        limit = 512
    prefix = step01.embedding_prefixes(model_name)[1]  # "passage: " for e5, "" for most others
    ids = tokenizer([prefix + text for text in texts], add_special_tokens=True, verbose=False)["input_ids"]
    return [len(row) for row in ids], limit
