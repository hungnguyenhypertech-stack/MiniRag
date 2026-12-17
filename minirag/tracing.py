"""
Ghi trace cho pipeline RAG (dùng ở trang bonus 08).

Ý tưởng:
  * Mỗi câu hỏi tạo ra một TRACE, có trace_id riêng.
  * Mỗi tầng của pipeline (BM25, vector, RRF, rerank, ghép context, gọi LLM) ghi một SPAN
    nằm trong trace đó. Span lưu đầu vào, đầu ra, thời gian chạy và lỗi nếu có.
  * Hết câu hỏi thì cả trace được ghi thành MỘT dòng JSON vào logs/traces.jsonl.

Dùng như sau:

    tracer = Tracer("rag_query", k=4)
    with tracer.span("retrieve.bm25", k=20) as out:
        results = index.search_with_scores(question, k=20)
        out["results"] = [chunk_ref(doc, rank, score) for rank, (doc, score) in enumerate(results, 1)]
    trace = tracer.finish()
    save_trace(trace)

Định dạng JSONL (mỗi dòng một object JSON) dễ đọc bằng pandas, jq, hoặc gửi sang công cụ
như Langfuse, Phoenix. Muốn đổi sang OpenTelemetry thì mỗi span ở đây tương ứng một span
của OpenTelemetry, chỉ cần thay phần ghi file.
"""

import hashlib
import json
import logging
import re
import time
import unicodedata
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
TRACE_FILE = LOG_DIR / "traces.jsonl"

# Logger thường của Python: in một dòng ngắn ra terminal cho mỗi span, để khi chạy
# "streamlit run" bạn vẫn thấy pipeline đang ở đâu. Chi tiết đầy đủ nằm trong file JSONL.
logger = logging.getLogger("minirag")
if not logger.handlers:  # Streamlit chạy lại file nhiều lần, chỉ gắn handler một lần
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-5s %(name)s | %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# --- Che thông tin cá nhân trước khi ghi log ------------------------------------
# Log chứa câu hỏi của người dùng. Câu hỏi có thể chứa email, số điện thoại.
# Che trước khi ghi, vì file log thường được nhiều người đọc hơn dữ liệu gốc.
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\d)(?:\+84|0)(?:[\s.-]?\d){9,10}(?!\d)")
CARD = re.compile(r"(?<!\d)(?:\d[\s-]?){13,16}(?!\d)")


def mask_pii(text: str) -> str:
    """Thay email, số điện thoại, số thẻ bằng nhãn. Đây là bản tối giản để minh hoạ,
    hệ thống thật nên dùng thư viện chuyên dụng (ví dụ Microsoft Presidio)."""
    text = EMAIL.sub("[EMAIL]", text)
    text = CARD.sub("[SỐ THẺ]", text)
    return PHONE.sub("[SĐT]", text)


def normalize(text: str) -> str:
    """Chuẩn hoá để so khớp: NFC, chữ thường, gộp khoảng trắng."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def chunk_id(doc) -> str:
    """Mã ngắn của một chunk, tính từ nội dung. Cùng nội dung thì cùng mã,
    nên so được chunk giữa các tầng và giữa các lần chạy."""
    return hashlib.sha1(doc.page_content.encode("utf-8")).hexdigest()[:10]


def chunk_ref(doc, rank: int, score=None, expected: str = "") -> dict:
    """Thông tin của một chunk để ghi vào span. Không ghi cả nội dung chunk:
    mã chunk và 80 ký tự đầu là đủ để tra lại, mà file log không phình to."""
    ref = {
        "rank": rank,
        "chunk_id": chunk_id(doc),
        "source": doc.metadata.get("source", "?"),
        "section": doc.metadata.get("section", ""),
        "score": None if score is None else round(float(score), 4),
        "preview": " ".join(doc.page_content.split())[:80],
    }
    if expected:  # chỉ có khi chạy với golden set: chunk này có chứa bằng chứng không
        ref["has_evidence"] = normalize(expected) in normalize(doc.page_content)
    return ref


class Tracer:
    """Gom các span của một câu hỏi thành một trace."""

    def __init__(self, name: str, **attributes):
        self._start = time.perf_counter()
        self.trace = {
            "trace_id": uuid.uuid4().hex[:12],
            "name": name,
            "time": datetime.now().isoformat(timespec="seconds"),
            "attributes": attributes,  # thiết lập của lần chạy: model, k, chunking, version...
            "status": "ok",
            "spans": [],
        }

    def _ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 1)

    @contextmanager
    def span(self, name: str, **inputs):
        """Đo một tầng. Code trong khối "with" ghi kết quả vào dict được trả về.
        Nếu khối đó ném lỗi, span ghi lại lỗi rồi ném tiếp, để code gọi tự quyết định."""
        span = {"name": name, "start_ms": self._ms(), "inputs": inputs, "outputs": {}, "status": "ok"}
        self.trace["spans"].append(span)
        try:
            yield span["outputs"]
        except Exception as error:
            span["status"] = "error"
            span["error"] = f"{type(error).__name__}: {error}"
            self.trace["status"] = "error"
            raise
        finally:
            span["duration_ms"] = round(self._ms() - span["start_ms"], 1)
            level = logging.ERROR if span["status"] == "error" else logging.INFO
            logger.log(level, "trace=%s span=%-16s status=%-5s %7.1f ms%s",
                       self.trace["trace_id"], name, span["status"], span["duration_ms"],
                       f" | {span['error']}" if "error" in span else "")

    def finish(self, **outputs) -> dict:
        self.trace["total_ms"] = self._ms()
        self.trace.update(outputs)
        return self.trace


def save_trace(trace: dict, path: Path = TRACE_FILE) -> None:
    """Ghi thêm một dòng vào file JSONL (không ghi đè các trace cũ)."""
    path.parent.mkdir(exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        # ensure_ascii=False giữ nguyên tiếng Việt; default=str đổi mọi kiểu lạ thành chuỗi.
        file.write(json.dumps(trace, ensure_ascii=False, default=str) + "\n")


def load_traces(path: Path = TRACE_FILE, limit: int = 500) -> list[dict]:
    """Đọc các trace mới nhất (mới nhất đứng đầu). Bỏ qua dòng hỏng thay vì dừng cả trang."""
    if not path.exists():
        return []
    traces = []
    for line in path.read_text(encoding="utf-8").splitlines()[-limit:]:
        try:
            traces.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("Bỏ qua một dòng hỏng trong %s", path.name)
    return traces[::-1]


def clear_traces(path: Path = TRACE_FILE) -> None:
    if path.exists():
        path.unlink()
