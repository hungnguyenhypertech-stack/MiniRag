"""
minirag/datastore.py: add, list and remove the documents in data/, and tell whether the golden sets
still match them.

The app's "Dữ liệu" screen (api/routes/data.py) calls these functions. The lessons only read data/,
they never change it.

Adding a document
-----------------
The loader (basics.load_documents) reads .md, .txt, .html and .htm. An upload in one of those types
is saved as it is. A PDF or Word file is turned into Markdown first (one "# page n" heading per PDF
page, Word headings become # headings), so the loader and the chunkers see plain text. A web page
fetched from a URL is saved as .html.

Removing a document
-------------------
The file is moved to var/trash/<time>/, not deleted, so a wrong click can be undone by moving it back.

Golden set status
-----------------
A golden set is only right for the documents it was written against. Three checks:

  1. "source" of a question names a file that is no longer in data/            -> outdated
  2. an evidence snippet is no longer in its document (or in any document)     -> outdated
     The eval counts a question as found when a retrieved chunk contains its evidence, so a
     missing snippet makes that question fail whatever the pipeline does.
  3. documents changed since the golden sets were last checked by a person     -> review
     eval/golden/data_snapshot.json keeps the sha1 of every document at that moment. A document
     that is new, changed or removed since then may need new or changed questions.
     "Đánh dấu đã cập nhật" (mark_verified) writes a new snapshot.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import time
import unicodedata
from pathlib import Path

from minirag import basics as step01
from minirag.common import GOLDEN_DIR, PROJECT_DIR
from minirag.evaluation.metrics import NO_EVIDENCE_CATEGORIES, evidence_pieces

DATA_DIR = step01.DATA_DIR
TRASH_DIR = PROJECT_DIR / "var" / "trash"
SNAPSHOT_FILE = GOLDEN_DIR / "data_snapshot.json"
# The golden set the app's eval runs use (api/routes/evals.py, eval_cli.py).
PRIMARY_GOLDEN = "golden_set_all_vi.json"

SAVED_AS_IS = set(step01.SUPPORTED_TYPES)        # .md .txt .html .htm
CONVERTED = {".pdf", ".docx"}                     # turned into .md on upload
UPLOAD_TYPES = SAVED_AS_IS | CONVERTED
MAX_BYTES = 20 * 1024 * 1024                      # 20 MB per file


class DataError(ValueError):
    """A request the user can fix (bad name, wrong type, file exists...). The API turns it into 400/409."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# --- Names and paths ---------------------------------------------------------------

def clean_name(name: str) -> str:
    """A safe file or folder name: no path parts, no control characters, no leading dot."""
    name = unicodedata.normalize("NFC", name).replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f<>:\"|?*]", "", name).strip().lstrip(".")
    return name[:120]


def clean_folder(folder: str | None) -> str:
    """'chapter 06 - new' or 'a/b': each part cleaned, '..' and empty parts dropped."""
    if not folder:
        return ""
    parts = [clean_name(p) for p in unicodedata.normalize("NFC", folder).replace("\\", "/").split("/")]
    return "/".join(p for p in parts if p and p not in (".", ".."))


def path_of(source: str) -> Path:
    """The file of a source label ("chapter 02 - matrices/01-x.html"), refusing anything outside data/."""
    path = (DATA_DIR / source).resolve()
    if not path.is_relative_to(DATA_DIR.resolve()) or path == DATA_DIR.resolve():
        raise DataError("Đường dẫn nằm ngoài thư mục data/.")
    return path


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


# --- Listing -------------------------------------------------------------------------

def is_skipped(source: str) -> bool:
    """Files in a folder starting with "_" (data/_test/) are only loaded with RAG_INCLUDE_TEST_DATA=1."""
    return not step01.INCLUDE_TEST_DATA and any(p.startswith("_") for p in source.split("/")[:-1])


def files() -> list[dict]:
    """Every file in data/ the loader can read, with size, time and whether the app loads it."""
    out = []
    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SAVED_AS_IS:
            continue
        source = path.relative_to(DATA_DIR).as_posix()
        stat = path.stat()
        out.append({"source": source, "file": path.name, "folder": path.parent.relative_to(DATA_DIR).as_posix()
                    if path.parent != DATA_DIR else "", "type": path.suffix.lower().lstrip("."),
                    "bytes": stat.st_size, "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
                    "loaded": not is_skipped(source)})
    return out


def folders() -> list[str]:
    return sorted(p.relative_to(DATA_DIR).as_posix() for p in DATA_DIR.rglob("*") if p.is_dir())


def document_hashes() -> dict[str, str]:
    """sha1 of the text of every document the app loads (after HTML is turned into text).
    Hashing the text, not the bytes, means saving an HTML file again with the same content changes nothing."""
    return {d.metadata["source"]: _sha1(d.page_content.encode("utf-8")) for d in step01.load_documents()}


# --- Adding ----------------------------------------------------------------------------

def pdf_to_markdown(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    if not any(pages):
        raise DataError("PDF không có chữ đọc được (có thể là ảnh scan). App chưa có OCR.")
    return "\n\n".join(f"# Trang {n}\n\n{text}" for n, text in enumerate(pages, start=1) if text)


def docx_to_markdown(data: bytes) -> str:
    from docx import Document as WordDocument

    lines = []
    for para in WordDocument(io.BytesIO(data)).paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style = (para.style.name or "").lower() if para.style is not None else ""
        level = re.search(r"heading (\d)", style)
        lines.append(("#" * min(int(level.group(1)), 3) + " " + text) if level else text)
    if not lines:
        raise DataError("File Word không có chữ.")
    return "\n\n".join(lines)


def save_document(name: str, data: bytes, folder: str | None = None, overwrite: bool = False) -> dict:
    """Save one uploaded file into data/<folder>/. Returns {"source", "converted"}."""
    name = clean_name(name)
    suffix = Path(name).suffix.lower()
    if not name or not Path(name).stem:
        raise DataError("Tên file không hợp lệ.")
    if suffix not in UPLOAD_TYPES:
        raise DataError(f"Chưa hỗ trợ file {suffix or '(không có đuôi)'}. "
                        f"Hỗ trợ: {', '.join(sorted(UPLOAD_TYPES))}.")
    if len(data) > MAX_BYTES:
        raise DataError(f"File lớn hơn {MAX_BYTES // 1024 // 1024} MB.")
    if not data.strip():
        raise DataError("File rỗng.")
    converted = suffix in CONVERTED
    if converted:
        text = pdf_to_markdown(data) if suffix == ".pdf" else docx_to_markdown(data)
        data, name = text.encode("utf-8"), Path(name).stem + ".md"
    else:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            raise DataError("File không phải văn bản UTF-8.") from None
    folder = clean_folder(folder)
    target = path_of(f"{folder}/{name}" if folder else name)
    if target.exists() and not overwrite:
        raise DataError(f"Đã có file {target.relative_to(DATA_DIR).as_posix()}. Chọn ghi đè nếu muốn thay nó.", 409)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"source": target.relative_to(DATA_DIR).as_posix(), "converted": converted}


def _name_from_url(url: str, title: str | None, suffix: str) -> str:
    base = title or url.rstrip("/").split("/")[-1].split("?")[0] or "trang-web"
    base = re.sub(r"\.(html?|md|txt|pdf|docx)$", "", base, flags=re.I)
    base = re.sub(r"\s+", " ", clean_name(base)).strip()[:80] or "trang-web"
    return base + suffix


def import_url(url: str, folder: str | None = None, overwrite: bool = False) -> dict:
    """Fetch a web page (or a .pdf, .md, .txt link) and save it into data/."""
    import httpx

    if not re.match(r"^https?://", url.strip(), re.I):
        raise DataError("URL phải bắt đầu bằng http:// hoặc https://.")
    try:
        with httpx.Client(follow_redirects=True, timeout=20,
                          headers={"user-agent": "MiniRag/1.0 (local document loader)"}) as client:
            response = client.get(url.strip())
    except httpx.HTTPError as error:
        raise DataError(f"Không tải được URL: {type(error).__name__}: {error}") from None
    if response.status_code >= 400:
        raise DataError(f"URL trả về lỗi {response.status_code}.")
    data = response.content
    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind == "application/pdf" or url.lower().split("?")[0].endswith(".pdf"):
        suffix, title = ".pdf", None
    elif kind in ("text/markdown", "text/x-markdown") or url.lower().split("?")[0].endswith(".md"):
        suffix, title = ".md", None
    elif kind == "text/plain":
        suffix, title = ".txt", None
    elif "html" in kind or not kind:
        suffix = ".html"
        match = re.search(r"<title[^>]*>(.*?)</title>", response.text, re.I | re.S)
        title = re.sub(r"\s+", " ", match.group(1)).strip() if match else None
        data = response.text.encode("utf-8")  # save as UTF-8 whatever the page's charset was
    else:
        raise DataError(f"URL trả về loại nội dung {kind}, app chưa đọc được loại này.")
    saved = save_document(_name_from_url(url, title, suffix), data, folder, overwrite)
    return {**saved, "url": url}


# --- Removing ------------------------------------------------------------------------------

def remove_document(source: str) -> dict:
    """Move a document to var/trash/<time>/<source> (not a hard delete)."""
    path = path_of(source)
    if not path.is_file():
        raise DataError(f"Không có file {source}.", 404)
    target = TRASH_DIR / time.strftime("%Y%m%d-%H%M%S") / path.relative_to(DATA_DIR.resolve())
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(path), str(target))
    # Drop folders left empty (never data/ itself).
    parent = path.parent
    while parent != DATA_DIR.resolve() and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
    return {"source": source, "trash": target.relative_to(PROJECT_DIR).as_posix()}


# --- Golden set status ------------------------------------------------------------------------

def _golden_items(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get("items", []) if isinstance(raw, dict) else raw


def load_snapshot() -> dict | None:
    if not SNAPSHOT_FILE.exists():
        return None
    return json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))


def mark_verified(note: str = "") -> dict:
    """Record that a person checked the golden sets against the documents as they are now."""
    snap = {"verified_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": note,
            "documents": document_hashes(),
            "golden": {p.name: _sha1(p.read_bytes()) for p in sorted(GOLDEN_DIR.glob("golden_set_*.json"))}}
    SNAPSHOT_FILE.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return snap


def data_changes(hashes: dict[str, str], snapshot: dict | None) -> dict:
    """Documents added, changed and removed since the snapshot."""
    if not snapshot:
        return {"added": [], "changed": [], "removed": [], "no_snapshot": True}
    old = snapshot.get("documents", {})
    return {"added": sorted(s for s in hashes if s not in old),
            "changed": sorted(s for s in hashes if s in old and old[s] != hashes[s]),
            "removed": sorted(s for s in old if s not in hashes),
            "no_snapshot": False}


def resolve_source(name: str, texts: dict[str, str]) -> str | None:
    """The document a golden "source" names. Golden sets write the path inside the corpus folder
    ("chapter 05 - probability/04-bayesian.html"), the loader the path inside data/
    ("cognition-compendium/chapter 05 - probability/04-bayesian.html"), so a suffix match is enough."""
    if name in texts:
        return name
    return next((s for s in texts if s.endswith("/" + name)), None)


def golden_set_status(path: Path, texts: dict[str, str], changes: dict) -> dict:
    """Status of one golden set file against the documents (texts: source -> lowercased text)."""
    items = _golden_items(path)
    missing_source, missing_evidence, touched = [], [], set()
    referenced: set[str] = set()
    for n, item in enumerate(items, start=1):
        qid = item.get("id") or f"#{n}"
        named = item.get("source") or []
        named = [named] if isinstance(named, str) else named
        sources = []
        for s in named:
            found = resolve_source(s, texts)
            if found:
                sources.append(found)
            elif is_skipped(s) and (DATA_DIR / s).is_file():
                continue  # a test file (data/_test/) that exists but is only loaded with RAG_INCLUDE_TEST_DATA=1
            else:
                missing_source.append({"id": qid, "question": item.get("question", ""), "source": s})
        referenced.update(sources)
        if item.get("category") in NO_EVIDENCE_CATEGORIES:
            continue
        pieces = evidence_pieces(item)
        # Look in the question's own documents when it names them, else in every document.
        where = [texts[s] for s in sources if s in texts] or list(texts.values())
        for piece in pieces:
            if not any(piece.lower() in text for text in where):
                missing_evidence.append({"id": qid, "question": item.get("question", ""), "evidence": piece,
                                         "source": ", ".join(sources)})
        touched.update(s for s in sources if s in changes["changed"])

    reasons = []
    if missing_source:
        reasons.append(f"{len({m['id'] for m in missing_source})} câu trỏ tới tài liệu đã bị xoá")
    if missing_evidence:
        reasons.append(f"{len({m['id'] for m in missing_evidence})} câu có evidence không còn trong tài liệu")
    review = []
    if touched:
        review.append(f"{len(touched)} tài liệu mà golden set dùng đã sửa sau lần kiểm tra cuối")
    uncovered = []
    if path.name == PRIMARY_GOLDEN:
        uncovered = sorted(s for s in texts if s not in referenced)
        new_uncovered = [s for s in changes["added"] if s not in referenced]
        if new_uncovered:
            review.append(f"{len(new_uncovered)} tài liệu mới chưa có câu hỏi nào")
    state = "outdated" if reasons else "review" if review else "ok"
    return {"file": path.name, "primary": path.name == PRIMARY_GOLDEN, "items": len(items),
            "has_sources": bool(referenced), "state": state, "reasons": reasons + review,
            "missing_source": missing_source, "missing_evidence": missing_evidence,
            "changed_sources": sorted(touched), "uncovered_documents": uncovered,
            "modified": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(path.stat().st_mtime))}


def golden_status() -> dict:
    """Status of every golden set in eval/golden/, worst first, plus the overall state."""
    docs = step01.load_documents()
    texts = {d.metadata["source"]: d.page_content.lower() for d in docs}
    hashes = {d.metadata["source"]: _sha1(d.page_content.encode("utf-8")) for d in docs}
    snapshot = load_snapshot()
    changes = data_changes(hashes, snapshot)
    sets = [golden_set_status(p, texts, changes) for p in sorted(GOLDEN_DIR.glob("golden_set_*.json"))]
    order = {"outdated": 0, "review": 1, "ok": 2}
    sets.sort(key=lambda s: (order[s["state"]], not s["primary"], s["file"]))
    primary = next((s for s in sets if s["primary"]), None)
    worst = min((s["state"] for s in sets), key=order.get, default="ok")
    if changes["no_snapshot"] and worst == "ok":
        worst = "review"
    return {"state": worst, "primary": primary, "sets": sets, "changes": changes,
            "verified_at": (snapshot or {}).get("verified_at"), "documents": len(docs)}
