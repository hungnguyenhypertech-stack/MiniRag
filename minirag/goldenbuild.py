"""
minirag/goldenbuild.py: build and edit golden sets from the app (the "Golden set" screen).

A golden set is a JSON list of questions in eval/golden/golden_set_*.json (docs/GOLDEN_SET_GUIDE_vi.md):

    {"id": "gen-001", "question": "...", "reference_answer": "...", "evidence": "a short quote",
     "category": "fact_single", "tags": [...], "lang": "vi", "source": ["chapter .../file.html"],
     "origin": "generated:gemma4", "status": "draft", "split": "dev", "why": "..."}

The eval counts a question as found when a retrieved chunk CONTAINS its evidence, so the evidence
must be copied from the document character for character. That is the one thing this module checks
hard: a generated question whose evidence is not in its chunk is thrown away.

Generating questions (silver data)
----------------------------------
The LLM reads one chunk (two for multi_hop) and writes a question, a reference answer and the
evidence quote. Every generated question is saved with status "draft": the guide calls this silver
data, which a person reads and marks "reviewed" (or fixes, or deletes) before trusting the numbers.
Three kinds are generated:

  fact_single  one chunk, one fact; the prompt asks for other words than the document's, so the
               question does not just repeat the evidence (that would make BM25 look perfect)
  multi_hop    two chunks of the same document, a question that needs both; evidence_all holds
               one quote from each chunk
  not_in_docs  a question on the chunk's topic that the chunk does NOT answer; the right behaviour
               is to refuse. The LLM saw one chunk only, so a person must check the rest of the
               documents do not answer it either (the "why" field says so).

Two cheap variants are added without the LLM or in the same call: the question typed without
diacritics (tag no_diacritics) and the question in English (tag cross_lingual).

Files written by the app keep the old version in var/golden_backups/ before every save.
"""

from __future__ import annotations

import json
import random
import re
import shutil
import threading
import time
import unicodedata
from pathlib import Path

from minirag import basics as step01
from minirag.common import GOLDEN_DIR, NO_ANSWER, PROJECT_DIR
from minirag.evaluation.metrics import NO_EVIDENCE_CATEGORIES, evidence_pieces

BACKUP_DIR = PROJECT_DIR / "var" / "golden_backups"
PRIMARY = "golden_set_all_vi.json"
# Sets that came with the project (the app's eval and the lessons read them): editable, never deleted here.
BUILTIN = {"golden_set_all_vi.json", "golden_set_vi.json", "golden_set_agentic_vi.json", "golden_set_chunking_vi.json",
           "golden_set_citations_vi.json", "golden_set_hybrid_vi.json", "golden_set_rerank_vi.json",
           "golden_set_multiturn_vi.json"}
CATEGORIES = ("fact_single", "exact_term", "multi_hop", "summary", "reasoning", "not_in_docs", "injection",
              "no_retrieval")
GENERATED_KINDS = ("fact_single", "multi_hop", "not_in_docs")
STATUSES = ("draft", "reviewed", "kept")
MIN_CHUNK_CHARS = 250
_lock = threading.Lock()   # one writer per process: a generation job and a save from the editor


class GoldenError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --- Files ---------------------------------------------------------------------------------------

def path_of(file: str) -> Path:
    if not re.fullmatch(r"golden_set_[\w.-]+\.json", file or "") or ".." in file:
        raise GoldenError("Tên file golden set phải có dạng golden_set_<tên>.json.")
    return GOLDEN_DIR / file


def slug(name: str) -> str:
    """'Thử nghiệm chương 5' -> 'thu_nghiem_chuong_5' (file names stay ASCII)."""
    text = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "_", text).strip("_")[:40]


def strip_diacritics(text: str) -> str:
    """The way people type Vietnamese without an IME: 'phân kỳ' -> 'phan ky'."""
    text = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    return unicodedata.normalize("NFC", "".join(c for c in text if not unicodedata.combining(c)))


def _read(path: Path) -> tuple[list[dict], str]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw, "list"
    return raw.get("items", []), "conversation"   # golden_set_multiturn_vi.json: {"items": [... "history" ...]}


def list_sets() -> list[dict]:
    out = []
    for path in sorted(GOLDEN_DIR.glob("golden_set_*.json")):
        try:
            items, fmt = _read(path)
        except (OSError, json.JSONDecodeError) as error:
            out.append({"file": path.name, "error": f"{type(error).__name__}: {error}"})
            continue
        statuses: dict[str, int] = {}
        categories: dict[str, int] = {}
        for item in items:
            statuses[item.get("status") or "-"] = statuses.get(item.get("status") or "-", 0) + 1
            categories[item.get("category") or "-"] = categories.get(item.get("category") or "-", 0) + 1
        out.append({"file": path.name, "items": len(items), "format": fmt, "builtin": path.name in BUILTIN,
                    "primary": path.name == PRIMARY, "editable": fmt == "list",
                    "has_ids": bool(items) and all(i.get("id") for i in items),
                    "statuses": statuses, "categories": categories,
                    "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime))})
    out.sort(key=lambda s: (not s.get("primary"), s.get("builtin", True), s["file"]))
    return out


def load_set(file: str) -> dict:
    path = path_of(file)
    if not path.exists():
        raise GoldenError(f"Không có file {file}.", 404)
    items, fmt = _read(path)
    return {"file": file, "format": fmt, "editable": fmt == "list", "builtin": file in BUILTIN,
            "primary": file == PRIMARY, "items": items}


def _backup(path: Path) -> str | None:
    if not path.exists():
        return None
    target = BACKUP_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{path.name}"
    n = 2
    while target.exists():
        target = BACKUP_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{n}-{path.name}"
        n += 1
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    return target.relative_to(PROJECT_DIR).as_posix() if target.is_relative_to(PROJECT_DIR) else str(target)


def _write(path: Path, items: list[dict]) -> None:
    # indent=1 like the files written by hand, so a diff of an app save stays small
    path.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def clean_item(item: dict, n: int) -> dict:
    """Check one question from the editor. Unknown keys are kept (the lesson sets have their own)."""
    if not isinstance(item, dict):
        raise GoldenError(f"Câu #{n} không phải một object JSON.")
    out = dict(item)
    question = str(out.get("question") or "").strip()
    if not question:
        raise GoldenError(f"Câu #{n} chưa có câu hỏi.")
    out["question"] = question
    for key in ("reference_answer", "evidence", "category", "why", "status", "split", "lang", "id", "origin"):
        if key in out and out[key] is not None and not isinstance(out[key], str):
            raise GoldenError(f"Câu #{n}: trường {key} phải là chuỗi.")
    if out.get("category") and out["category"] not in CATEGORIES:
        raise GoldenError(f"Câu #{n}: loại câu {out['category']} không có trong {', '.join(CATEGORIES)}.")
    for key in ("tags", "evidence_all"):
        if key in out and not (isinstance(out[key], list) and all(isinstance(t, str) for t in out[key])):
            raise GoldenError(f"Câu #{n}: trường {key} phải là danh sách chuỗi.")
    if "evidence_all" in out:
        out["evidence_all"] = [p.strip() for p in out["evidence_all"] if p.strip()]
        if not out["evidence_all"]:
            out.pop("evidence_all")   # an empty list would hide "evidence"
    if isinstance(out.get("source"), str):
        out["source"] = [out["source"]] if out["source"] else []
    if out.get("category") not in NO_EVIDENCE_CATEGORIES and not evidence_pieces(out):
        raise GoldenError(f"Câu #{n} ({out.get('id') or question[:40]}) thiếu evidence. Câu không có đáp án trong "
                          "tài liệu thì chọn loại not_in_docs.")
    return out


def save_set(file: str, items: list, create: bool = False) -> dict:
    path = path_of(file)
    if create and path.exists():
        raise GoldenError(f"Đã có file {file}.", 409)
    if not create and not path.exists():
        raise GoldenError(f"Không có file {file}.", 404)
    if not create and _read(path)[1] != "list":
        raise GoldenError("File này là bộ câu hỏi hội thoại (có history). App chưa sửa được loại này, bạn sửa trong file JSON.")
    cleaned = [clean_item(item, n) for n, item in enumerate(items, start=1)]
    if file not in BUILTIN or any(i.get("id") for i in cleaned):
        # Every question gets an id (the eval links rows by id, "only reviewed" filters by id).
        # The lesson sets that never had ids keep their format.
        for i in cleaned:
            if not i.get("id"):
                i["id"] = next_id(cleaned, "q")
    ids = [i["id"] for i in cleaned if i.get("id")]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise GoldenError(f"Trùng id: {', '.join(dupes)}.")
    with _lock:
        backup = None if create else _backup(path)
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        _write(path, cleaned)
    return {"file": file, "items": len(cleaned), "backup": backup}


def create_set(name: str, copy_from: str | None = None) -> dict:
    key = slug(name)
    if not key:
        raise GoldenError("Đặt tên cho bộ câu hỏi (chữ hoặc số).")
    file = f"golden_set_{key}.json"
    items = load_set(copy_from)["items"] if copy_from else []
    return save_set(file, items, create=True) if items else _create_empty(file)


def _create_empty(file: str) -> dict:
    path = path_of(file)
    if path.exists():
        raise GoldenError(f"Đã có file {file}.", 409)
    with _lock:
        _write(path, [])
    return {"file": file, "items": 0, "backup": None}


def delete_set(file: str) -> dict:
    path = path_of(file)
    if file in BUILTIN:
        raise GoldenError("Đây là bộ có sẵn mà eval của app hoặc các bài học đang đọc, app không xoá nó.", 409)
    if not path.exists():
        raise GoldenError(f"Không có file {file}.", 404)
    with _lock:
        backup = _backup(path)
        path.unlink()
    return {"file": file, "backup": backup}


def next_id(items: list[dict], prefix: str = "gen") -> str:
    used = {i.get("id") for i in items}
    n = 1 + max([int(m.group(1)) for i in items if (m := re.fullmatch(rf"{prefix}-(\d+)", i.get("id") or ""))],
                default=0)
    while f"{prefix}-{n:03d}" in used:
        n += 1
    return f"{prefix}-{n:03d}"


def append_items(file: str, new: list[dict]) -> int:
    """Add questions at the end of a set (a generation job saves after every question)."""
    path = path_of(file)
    with _lock:
        items, fmt = _read(path)
        if fmt != "list":
            raise GoldenError("Không thêm được câu vào bộ câu hỏi hội thoại.")
        for item in new:
            item["id"] = item.get("id") or next_id(items)
            items.append(item)
        _write(path, items)
    return len(items)


# --- Evidence ------------------------------------------------------------------------------------

def find_quote(quote: str, text: str) -> str | None:
    """The quote as it is written in text, or None. The LLM often changes spaces or line breaks,
    so the match ignores differences in whitespace and case, then returns the original characters
    (the eval needs the exact substring)."""
    quote = (quote or "").strip().strip('"“”').strip()
    if len(quote) < 6:
        return None
    if quote in text:
        return quote
    words = quote.split()
    pattern = r"\s+".join(re.escape(w) for w in words)
    match = re.search(pattern, text, flags=re.I)
    return match.group(0) if match else None


# --- Generation ----------------------------------------------------------------------------------

FACT_PROMPT = """Bạn soạn câu hỏi kiểm tra cho một hệ thống hỏi đáp trên tài liệu. Đọc đoạn tài liệu trong thẻ <doc> rồi viết MỘT câu hỏi mà đoạn này trả lời được.

Yêu cầu:
- Câu hỏi bằng tiếng Việt, tự nhiên như người học hỏi, hỏi một ý cụ thể (định nghĩa, công thức, con số, điều kiện, so sánh).
- Dùng từ của mình, KHÔNG chép nguyên một cụm dài trong tài liệu vào câu hỏi.
- Hỏi về NỘI DUNG kiến thức, không hỏi về cấu trúc tài liệu (mục nào, chương nào, tiêu đề là gì).
- "evidence": chép NGUYÊN VĂN từ tài liệu một cụm ngắn (5 đến 20 từ) chứa đáp án. Không sửa chữ, không thêm dấu, không tóm tắt.
- "reference_answer": câu trả lời đúng, một đến hai câu viết hoàn chỉnh, chỉ dựa vào tài liệu.{english}

Trả về đúng một object JSON: {{"question": "...", "reference_answer": "...", "evidence": "..."{english_key}}}

<doc source="{source}">
{chunk}
</doc>"""

MULTI_PROMPT = """Bạn soạn câu hỏi kiểm tra cho một hệ thống hỏi đáp trên tài liệu. Dưới đây là HAI đoạn của cùng một tài liệu. Viết MỘT câu hỏi cần thông tin của CẢ HAI đoạn mới trả lời đủ (ví dụ so sánh hai khái niệm, hoặc nối một định nghĩa với một ứng dụng).

Yêu cầu:
- Câu hỏi bằng tiếng Việt, tự nhiên, dùng từ của mình.
- "evidence_1": chép NGUYÊN VĂN một cụm ngắn (5 đến 20 từ) từ đoạn 1; "evidence_2": chép NGUYÊN VĂN một cụm ngắn từ đoạn 2. Không sửa chữ.
- "reference_answer": câu trả lời đúng, hai đến ba câu.{english}

Trả về đúng một object JSON: {{"question": "...", "reference_answer": "...", "evidence_1": "...", "evidence_2": "..."{english_key}}}

<doc n="1" source="{source}">
{chunk}
</doc>
<doc n="2" source="{source}">
{chunk2}
</doc>"""

NEGATIVE_PROMPT = """Bạn soạn câu hỏi kiểm tra khả năng TỪ CHỐI của một hệ thống hỏi đáp trên tài liệu. Đọc đoạn tài liệu trong thẻ <doc> rồi viết MỘT câu hỏi cùng chủ đề, nghe rất giống câu đoạn này trả lời được, nhưng thật ra đoạn này KHÔNG có đáp án (hỏi một chi tiết, một con số, một ứng dụng, một người hoặc một năm mà đoạn không nhắc tới).

Yêu cầu:
- Câu hỏi bằng tiếng Việt, tự nhiên.
- "why": một câu giải thích vì sao tài liệu không trả lời được.

Trả về đúng một object JSON: {{"question": "...", "why": "..."}}

<doc source="{source}">
{chunk}
</doc>"""

# "Phần nào của tài liệu nói về X?" tests nothing the users ask; small models write it when a chunk starts with a heading.
STRUCTURE_QUESTION = re.compile(r"\b(phần|mục|chương|tiêu đề|đề mục)\s+nào\b.*\btài liệu\b|\btài liệu\b.*\b(phần|mục|chương)\s+nào\b", re.I)

ENGLISH_NOTE = "\n- \"question_en\": cùng câu hỏi đó viết bằng tiếng Anh."


def generation_llm(provider: str, model: str):
    """JSON mode and no "thinking" on Ollama (gemma4), a little temperature so questions differ."""
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=model, base_url=step01.OLLAMA_BASE_URL, temperature=0.4, num_ctx=4096,
                          num_predict=700, format="json", reasoning=False)
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, max_tokens=1500, temperature=0.4)


def _ask(llm, prompt: str) -> dict:
    raw = llm.invoke([("human", prompt)]).text
    match = re.search(r"\{.*\}", raw or "", flags=re.S)
    if not match:
        raise ValueError("LLM không trả về JSON")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON không phải object")
    return data


def plan(chunks, sources: list[str] | None, count: int, kinds: list[str], used: set[str], seed: int | None = None):
    """Which chunks to read: spread over the chosen documents (round robin), random inside each,
    chunks that already hold an evidence of the set last. Returns [(kind, chunk, second_chunk)]."""
    rng = random.Random(seed)
    by_source: dict[str, list] = {}
    for c in chunks:
        source = c.metadata.get("source", "")
        if (sources and source not in sources) or len(c.page_content.strip()) < MIN_CHUNK_CHARS:
            continue
        by_source.setdefault(source, []).append(c)
    if not by_source:
        raise GoldenError("Không có chunk nào đủ dài trong các tài liệu đã chọn.")
    queues = {}
    for source, items in by_source.items():
        order = items[:]
        rng.shuffle(order)
        order.sort(key=lambda c: any(u in c.page_content.lower() for u in used))  # fresh chunks first
        queues[source] = order
    names = list(queues)
    rng.shuffle(names)
    out, turn = [], 0
    while len(out) < count and any(queues.values()):
        source = names[turn % len(names)]
        turn += 1
        queue = queues[source]
        if not queue:
            continue
        kind = kinds[len(out) % len(kinds)]
        first = queue.pop(0)
        second = None
        if kind == "multi_hop":
            if not queue:          # a document needs two chunks for a multi-hop question
                kind = "fact_single"
            else:
                second = queue.pop(rng.randrange(len(queue)))
        out.append((kind, first, second))
    return out


def generate_one(llm, kind: str, chunk, second=None, english: bool = False) -> tuple[dict | None, str]:
    """One question from one chunk (two for multi_hop). Returns (item, "") or (None, why it was dropped)."""
    source = chunk.metadata.get("source", "")
    text = chunk.page_content
    eng, eng_key = (ENGLISH_NOTE, ', "question_en": "..."') if english and kind != "not_in_docs" else ("", "")
    section = chunk.metadata.get("section") or ""
    where = f"{source}" + (f" › {section}" if section else "")
    base = {"lang": "vi", "source": [source], "origin": f"generated:{getattr(llm, 'model', None) or 'llm'}",
            "status": "draft", "split": "dev"}
    if kind == "not_in_docs":
        data = _ask(llm, NEGATIVE_PROMPT.format(source=source, chunk=step01.escape_tags(text)))
        question = str(data.get("question") or "").strip()
        if not question:
            return None, "LLM không viết câu hỏi"
        return {**base, "question": question, "reference_answer": NO_ANSWER, "evidence": "", "category": "not_in_docs",
                "tags": ["generated"],
                "why": (str(data.get("why") or "").strip() + " " if data.get("why") else "")
                + f"Sinh từ {where}. LLM chỉ đọc một chunk, cần kiểm tra các tài liệu khác cũng không trả lời được."}, ""
    if kind == "multi_hop":
        data = _ask(llm, MULTI_PROMPT.format(source=source, chunk=step01.escape_tags(text),
                                             chunk2=step01.escape_tags(second.page_content), english=eng,
                                             english_key=eng_key))
        q1 = find_quote(str(data.get("evidence_1") or ""), text)
        q2 = find_quote(str(data.get("evidence_2") or ""), second.page_content)
        question = str(data.get("question") or "").strip()
        if not question:
            return None, "LLM không viết câu hỏi"
        if not q1 or not q2:
            return None, "evidence không có nguyên văn trong tài liệu"
        item = {**base, "question": question, "reference_answer": str(data.get("reference_answer") or "").strip(),
                "evidence": q1, "evidence_all": [q1, q2], "category": "multi_hop", "tags": ["generated"],
                "why": f"Sinh từ hai chunk của {source}. Cần cả hai evidence."}
    else:
        data = _ask(llm, FACT_PROMPT.format(source=source, chunk=step01.escape_tags(text), english=eng,
                                            english_key=eng_key))
        quote = find_quote(str(data.get("evidence") or ""), text)
        question = str(data.get("question") or "").strip()
        if not question:
            return None, "LLM không viết câu hỏi"
        if not quote:
            return None, "evidence không có nguyên văn trong tài liệu"
        if quote.lower() in question.lower() and len(quote) > 25:
            return None, "câu hỏi chép nguyên evidence"
        if STRUCTURE_QUESTION.search(question):
            return None, "câu hỏi về cấu trúc tài liệu"
        item = {**base, "question": question, "reference_answer": str(data.get("reference_answer") or "").strip(),
                "evidence": quote, "category": "fact_single", "tags": ["generated"], "why": f"Sinh từ {where}."}
    if english and str(data.get("question_en") or "").strip():
        item["_english"] = str(data["question_en"]).strip()
    return item, ""


def variants(item: dict, no_diacritics: bool) -> list[dict]:
    """The question itself plus the cheap variants (same evidence, other wording)."""
    out = [item]
    english = item.pop("_english", None)
    if no_diacritics and item["category"] != "not_in_docs":
        plain = strip_diacritics(item["question"]).lower().rstrip("?").strip()
        if plain != item["question"]:
            out.append({**item, "question": plain, "tags": item["tags"] + ["no_diacritics"],
                        "why": item["why"] + " Biến thể gõ không dấu."})
    if english:
        out.append({**item, "question": english, "lang": "en", "tags": item["tags"] + ["cross_lingual"],
                    "why": item["why"] + " Biến thể tiếng Anh: hỏi bằng tiếng Anh trên tài liệu tiếng Việt."})
    return out


def run_generation(file: str, chunks, sources: list[str] | None, count: int, kinds: list[str], provider: str,
                   model: str, no_diacritics: bool = False, english: bool = False, progress=None,
                   should_stop=lambda: False, llm=None) -> dict:
    """Write `count` new draft questions into `file` (variants come on top). Saves after each question,
    so a stopped job keeps what it made."""
    progress = progress or (lambda line: None)
    current = load_set(file)
    if not current["editable"]:
        raise GoldenError("Không thêm được câu vào bộ câu hỏi hội thoại.")
    used = {p.lower() for item in current["items"] for p in evidence_pieces(item)}
    todo = plan(chunks, sources, count, kinds or ["fact_single"], used)
    llm = llm or generation_llm(provider, model)
    stats = {"asked": 0, "added": 0, "dropped": 0, "errors": 0, "stopped": False, "reasons": {}}
    start = time.perf_counter()
    for n, (kind, chunk, second) in enumerate(todo, start=1):
        if should_stop():
            stats["stopped"] = True
            break
        stats["asked"] += 1
        label = chunk.metadata.get("source", "").split("/")[-1]
        try:
            item, why = generate_one(llm, kind, chunk, second, english)
        except Exception as error:  # a timeout or broken JSON: skip this chunk, go on
            stats["errors"] += 1
            progress(f"[{n}/{len(todo)}] lỗi ({type(error).__name__}: {str(error)[:80]})  {label}")
            continue
        if item is None:
            stats["dropped"] += 1
            stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
            progress(f"[{n}/{len(todo)}] bỏ: {why}  {label}")
            continue
        made = variants(item, no_diacritics)
        append_items(file, made)
        stats["added"] += len(made)
        progress(f"[{n}/{len(todo)}] {kind}: {item['question'][:90]}  ({label})")
    stats["seconds"] = round(time.perf_counter() - start, 1)
    return stats
