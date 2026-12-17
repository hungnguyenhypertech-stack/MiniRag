# Kế hoạch đưa DeepEval vào MiniRag

File này là plan để review, chưa có dòng code nào bị sửa. Phần học các metric của Ragas nằm ở file riêng: [RAGAS_METRICS_vi.md](RAGAS_METRICS_vi.md).

Phiên bản tra ngày 16/12/2026:

| Thư viện | Bản mới nhất | Ngày ra | Python |
|---|---|---|---|
| `deepeval` | 4.3.7 | 01/12/2026 | 3.10 đến 3.x |
| `ragas` | 0.4.4 | 14/11/2026 | từ 3.9 |

MiniRag chạy Python 3.12 nên cài được cả hai. Các đoạn code bên dưới viết theo docs hiện tại. Chỗ nào mình chưa chắc tên hàm thì có ghi chú **(kiểm tra ở bước 0)**.

---

## 1. Vì sao thêm DeepEval khi đã có trang 06

Trang 06 hiện chấm bằng **một lần gọi judge cho mỗi câu**: judge trả về `faithfulness` và `relevance` dưới dạng yes, partial, no. Cách này nhanh trên CPU nhưng có ba giới hạn:

1. **Điểm thô.** Chỉ có ba mức 1, 0,5, 0. Câu trả lời có 5 ý mà sai 1 ý vẫn bị chấm "partial" như câu sai 3 ý.
2. **Không chấm retriever bằng LLM.** Hit@k và MRR chỉ biết đoạn `evidence` có nằm trong top k hay không. Chúng không biết các chunk còn lại có nhiễu không, hay chunk đúng có đủ ý để trả lời không.
3. **Chưa chạy được như test.** Chưa có cách nói "nếu faithfulness dưới 0,8 thì fail" để chạy lại sau mỗi lần sửa code.

DeepEval giải quyết cả ba. Mỗi metric tách câu trả lời thành từng claim rồi chấm từng claim, nên điểm là một tỉ lệ liên tục. Có sẵn ba metric cho retriever. Và DeepEval chạy được bằng `pytest`, mỗi câu hỏi là một test case có ngưỡng pass/fail.

Cái giá phải trả là **số lần gọi LLM tăng mạnh**. Một metric của DeepEval thường gọi LLM 2 đến 4 lần cho mỗi câu (tách claim, chấm từng claim, viết lý do). Năm metric cho 14 câu có thể là khoảng 200 lần gọi gemma4 trên máy Mac. Vì vậy plan này giữ trang 06 làm "đo nhanh", còn DeepEval là "đo sâu" chạy từ terminal.

---

## 2. Chỗ đứng trong UPGRADE_PLAN_vi.md

Plan này nằm trong **cấp 2 (Nền đo lường)** và thay một phần việc tự viết ở đó:

| Mục trong cấp 2 | Trước đây định tự viết | Với DeepEval |
|---|---|---|
| 2.1 Golden set 60 câu | Format JSON riêng | Giữ JSON, chỉ thêm hàm đổi sang `Golden` của DeepEval |
| 2.2 recall@k, nDCG@10 | Tự viết trong `rag_lib.py` | Vẫn tự viết (không cần LLM, chạy trong vài giây). Gói thành custom metric để chung một báo cáo |
| 2.3 Judge phải trích dẫn | Sửa `JUDGE_PROMPT` | Thay bằng `FaithfulnessMetric` (chấm theo từng claim). Vẫn giữ judge cũ để so |
| 2.4 `eval_cli.py` | Tự viết toàn bộ | Dùng `deepeval test run` với ngưỡng, chỉ viết phần sinh câu trả lời |
| 2.5 Baseline và độ nhiễu | Chạy 2 lần | Giữ nguyên, chạy bằng DeepEval |

Các cấp 3 đến 7 không đổi gì. Chúng chỉ đọc số đo mà cấp 2 tạo ra.

---

## 3. Thiết kế chung

### 3.1 Sinh một lần, chấm nhiều lần

Đây là quyết định quan trọng nhất của plan. Trên CPU, sinh câu trả lời và chấm điểm đều chậm. Nếu gộp chung, mỗi lần muốn thử một metric mới lại phải chờ gemma4 trả lời lại từ đầu.

Nên tách thành hai bước:

```
Bước A. export_answers.py   golden set  →  chạy pipeline  →  eval_runs/answers_<thời gian>.jsonl
Bước B. deepeval_run.py      đọc file JSONL  →  chấm bằng DeepEval
        ragas_run.py         đọc cùng file JSONL  →  chấm bằng Ragas
```

Mỗi dòng của file JSONL là một câu:

```json
{"id": "g01", "category": "general", "question": "...", "reference_answer": "...",
 "evidence": "...", "answer": "...", "retrieved_contexts": ["chunk 1", "chunk 2", "..."],
 "rank": 2, "refused": false, "config": {"strategy": "C", "k": 4, "reranker": "..."}}
```

Lợi ích: DeepEval và Ragas chấm **đúng cùng một bộ câu trả lời**, nên so sánh hai framework mới có ý nghĩa. Muốn đổi judge hay thêm metric thì chỉ chạy lại bước B.

### 3.2 Đổi golden set sang khái niệm của DeepEval

| Trường trong `golden_set_*_vi.json` | Trường của DeepEval | Ghi chú |
|---|---|---|
| `question` | `input` | Câu hỏi gốc, không phải cả prompt |
| `reference_answer` | `expected_output` | Contextual precision và recall cần trường này |
| `evidence` | `context` (list) | "Context lý tưởng". DeepEval dùng cho `HallucinationMetric` |
| `category`, `why` | `additional_metadata` | Để chia điểm theo nhóm câu |
| (từ pipeline) câu trả lời | `actual_output` | |
| (từ pipeline) các chunk đã retrieve | `retrieval_context` (list) | |

Câu **không có đáp án** (`evidence` rỗng) cần xử lý riêng, xem giai đoạn 3.

### 3.3 Cấu trúc file đề xuất

```
MiniRag/
  eval/
    __init__.py
    judge_models.py        # tạo OllamaModel cho DeepEval, llm và embeddings cho Ragas
    export_answers.py      # bước A
    deepeval_run.py        # bước B, chạy bằng evaluate() và in bảng
    test_rag_deepeval.py   # bước B, chạy bằng pytest, có ngưỡng pass/fail
    metrics_custom.py      # hit@k, MRR, refusal dưới dạng metric của DeepEval
    ragas_run.py           # bước B cho Ragas (giai đoạn 5)
  eval_runs/               # đã có, đã nằm trong .gitignore
```

Đặt trong thư mục `eval/` để không lẫn với các trang Streamlit.

---

## 4. Judge: dùng Ollama gemma4

MiniRag không có key Anthropic hay OpenAI, nên judge là gemma4 qua Ollama.

### 4.1 DeepEval

Có hai cách, theo [docs Ollama của DeepEval](https://deepeval.com/integrations/models/ollama).

Cách 1, đặt mặc định cho mọi metric bằng CLI:

```bash
deepeval set-ollama --model=gemma4 --base-url="http://localhost:11434" --save
```

Cách 2, truyền model vào từng metric trong code. MiniRag nên dùng cách này, vì tên model và URL đã có trong `.env`:

```python
# eval/judge_models.py
import os
from deepeval.models import OllamaModel

def deepeval_judge():
    return OllamaModel(
        model=os.getenv("OLLAMA_MODEL", "gemma4"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        temperature=0,
        # chuyển thẳng vào options của Ollama. num_ctx để prompt dài không bị cắt (xem cấp 1.2)
        generation_kwargs={"num_ctx": int(os.getenv("ANSWER_NUM_CTX", "8192"))},
    )
```

### 4.2 Ragas

Ragas 0.4 gọi Ollama qua API tương thích OpenAI (theo [docs LLM adapters](https://docs.ragas.io/en/latest/howtos/llm-adapters/)). Cần cài thêm gói `openai`, nhưng không cần key thật:

```python
from openai import AsyncOpenAI
from ragas.llms import llm_factory

client = AsyncOpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
ragas_llm = llm_factory("gemma4", provider="openai", client=client)
# Nếu Ollama báo lỗi với response_format, thêm: mode=instructor.Mode.MD_JSON
```

### 4.3 Rủi ro của judge nhỏ

Các framework này được thiết kế với judge cỡ GPT-4o. Với gemma4 chạy local cần để ý:

- **JSON lỗi.** Metric nào cũng bắt judge trả JSON theo schema. Model nhỏ hay thêm chữ thừa hoặc bị cắt giữa chừng. Khi JSON lỗi, ghi nhận đó là **lỗi**, không tính là điểm 0. Nếu tính là 0 thì điểm trung bình sẽ tụt mà không ai biết vì sao.
- **Prompt tiếng Anh, dữ liệu tiếng Việt.** Prompt của DeepEval và Ragas đều bằng tiếng Anh, còn câu hỏi và chunk bằng tiếng Việt. Bước tách claim có thể dịch claim sang tiếng Anh. Thường vẫn chấm được, nhưng cần đọc tay vài lý do ở bước 0.
- **Chấm lệch.** Judge nhỏ hay dễ dãi. Giai đoạn 6 có bước đối chiếu với nhãn tay để biết judge sai bao nhiêu.
- **Chậm.** Giảm số request song song xuống 1 (Ollama trên Mac xử lý tuần tự là chính), tắt `include_reason` khi không cần, và bật cache.

---

## 5. Các giai đoạn

### Giai đoạn 0. Thử nhanh (S, khoảng một buổi)

**Mục tiêu.** Biết DeepEval có chạy được với gemma4 trên dữ liệu tiếng Việt không, trước khi viết code thật.

**Việc cần làm.**
1. Tạo nhánh git `eval-deepeval`.
2. Kiểm tra xung đột thư viện trước khi cài: `pip install --dry-run deepeval ragas openai`. MiniRag đang dùng `langchain-core` 1.8 và `langgraph` 1.2. Nếu `ragas` đòi bản LangChain cũ hơn thì tạo môi trường riêng `.venv-eval` cho Ragas.
3. Tắt telemetry. Cả hai thư viện mặc định gửi số liệu sử dụng ẩn danh. Thêm vào `.env`:
   ```
   DEEPEVAL_TELEMETRY_OPT_OUT=1
   RAGAS_DO_NOT_TRACK=true
   ```
   **(kiểm tra ở bước 0)** tên biến trong docs của bản đang cài.
4. Viết một script 20 dòng: lấy **một** câu (ví dụ "Phân kỳ KL có đối xứng không?"), câu trả lời và chunk chép tay, chạy `FaithfulnessMetric` và `AnswerRelevancyMetric` với `include_reason=True` và `verbose_mode=True`. Chế độ verbose in ra từng bước trung gian (danh sách claim, phán quyết từng claim).
5. Ghi lại: mất bao nhiêu giây, JSON có lỗi không, claim tách ra có đúng ý không.

**Xong khi.** Một metric chạy được hết với gemma4, và thời gian mỗi metric cho mỗi câu đã có số đo. Nếu gemma4 trả JSON lỗi liên tục thì dừng lại bàn tiếp, có thể thử model khác trong `ollama list` làm judge.

### Giai đoạn 1. Xuất câu trả lời ra JSONL (S)

**Việc cần làm.** Viết `eval/export_answers.py`, dùng lại đúng pipeline của trang 06 (`retrieve`, `call_llm` từ trang 05, `first_rank`, `is_refusal`).

**Cần để ý.** Các hàm đó đang nằm trong file trang Streamlit và một số dùng `@st.cache_resource`. Gọi từ script thường vẫn chạy (Streamlit in cảnh báo "missing ScriptRunContext"), nhưng không gọn. Có hai lựa chọn:
- **Nhanh:** import thẳng từ `app_06_evaluation` và chấp nhận cảnh báo.
- **Gọn:** chuyển phần pipeline (không có UI) sang `rag_lib.py` hoặc `eval/pipeline.py`, rồi để cả trang 06 và script cùng gọi. Việc này đụng vào code đang chạy nên làm sau, khi đã quen DeepEval.

Mình đề xuất làm cách nhanh trước.

Tham số dòng lệnh: `--set golden_set_vi.json`, `--limit 4`, `--k 4`. Mặc định giống thanh bên của trang 06.

**Xong khi.** Chạy `python -m eval.export_answers --limit 4` ra một file JSONL có đủ trường như mục 3.1.

### Giai đoạn 2. Chấm bằng DeepEval (M, 1 đến 2 ngày)

**Việc cần làm.** Viết `eval/deepeval_run.py`: đọc JSONL, tạo `LLMTestCase`, chạy 5 metric RAG.

```python
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig            # (kiểm tra ở bước 0)
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric, FaithfulnessMetric,
    ContextualPrecisionMetric, ContextualRecallMetric, ContextualRelevancyMetric,
)
from eval.judge_models import deepeval_judge

judge = deepeval_judge()
metrics = [
    FaithfulnessMetric(model=judge, threshold=0.8, include_reason=False),
    AnswerRelevancyMetric(model=judge, threshold=0.7, include_reason=False),
    ContextualPrecisionMetric(model=judge, threshold=0.7, include_reason=False),
    ContextualRecallMetric(model=judge, threshold=0.7, include_reason=False),
    ContextualRelevancyMetric(model=judge, threshold=0.5, include_reason=False),
]

test_cases = [
    LLMTestCase(
        input=row["question"],
        actual_output=row["answer"],
        expected_output=row["reference_answer"],
        retrieval_context=row["retrieved_contexts"],
        context=[row["evidence"]],
        additional_metadata={"id": row["id"], "category": row["category"]},
    )
    for row in rows if row["evidence"]          # câu không có đáp án xử lý riêng, xem giai đoạn 3
]

result = evaluate(test_cases=test_cases, metrics=metrics,
                  async_config=AsyncConfig(max_concurrent=1))
```

Năm metric này đo gì, viết ngắn (giải thích kỹ trong file Ragas, mục so sánh):

| Metric | Phần được chấm | Cách tính | Cần trường |
|---|---|---|---|
| `FaithfulnessMetric` | Generator | Số claim không mâu thuẫn với chunk chia cho tổng số claim | `actual_output`, `retrieval_context` |
| `AnswerRelevancyMetric` | Generator | Số câu (statement) liên quan đến câu hỏi chia cho tổng số câu trong câu trả lời | `input`, `actual_output` |
| `ContextualPrecisionMetric` | Reranker | Chunk liên quan có đứng trên chunk không liên quan không (precision cộng dồn có trọng số) | `input`, `expected_output`, `retrieval_context` |
| `ContextualRecallMetric` | Embedding, retriever | Số câu trong đáp án mẫu tìm được căn cứ trong chunk, chia cho tổng số câu của đáp án mẫu | `expected_output`, `retrieval_context` |
| `ContextualRelevancyMetric` | Chunk size, top k | Số statement trong các chunk có liên quan đến câu hỏi chia cho tổng số statement | `input`, `retrieval_context` |

Ngưỡng ở trên chỉ là điểm khởi đầu. Sau khi có baseline (cấp 2.5) thì chỉnh lại cho sát.

**Lưu kết quả.** Ghi mỗi lần chạy vào `eval_runs/deepeval_<thời gian>.json` cùng format với `save_run` của trang 06 (thêm cột cho 5 metric), với tên model kiểu `deepeval · gemma4`. Như vậy phần so sánh ở cuối trang 06 đọc được luôn mà gần như không phải sửa.

**In bảng theo nhóm câu.** Dùng `category` trong metadata để in điểm trung bình theo nhóm (`exact_term`, `cross_lingual`, ...). Cấp 2 của UPGRADE_PLAN cần đúng bảng này.

**Xong khi.** Chạy `python -m eval.deepeval_run eval_runs/answers_xxx.jsonl` in được bảng điểm theo câu và theo nhóm, và lưu được file.

### Giai đoạn 3. Metric riêng: retrieval không cần LLM và từ chối (S)

DeepEval cho viết metric riêng bằng cách kế thừa `BaseMetric`. Mình dùng để đưa các số đo sẵn có của MiniRag vào chung một báo cáo.

**Hit@k và MRR.** Metric không gọi LLM, tính từ `rank` trong JSONL (hoặc tìm `evidence` trong `retrieval_context`). Chạy rất nhanh, nên luôn bật.

```python
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

class ReciprocalRankMetric(BaseMetric):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def measure(self, test_case: LLMTestCase) -> float:
        evidence = test_case.context[0]
        rank = next((i for i, chunk in enumerate(test_case.retrieval_context, 1)
                     if evidence in chunk), None)
        self.score = 1 / rank if rank else 0.0
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    @property
    def __name__(self):
        return "Reciprocal rank"
```

**Câu không có đáp án.** Với các câu này, đáp án đúng là từ chối. Contextual recall và precision không có nghĩa vì không có `expected_output` thật. Cách xử lý:
- Viết `RefusalMetric` không cần LLM: dùng `is_refusal` của trang 06. Câu không có đáp án thì từ chối được 1 điểm. Câu có đáp án mà từ chối thì 0 điểm (từ chối sai).
- Chỉ chạy `RefusalMetric` và `FaithfulnessMetric` cho nhóm câu này.

**GEval cho "đúng so với đáp án mẫu".** Năm metric RAG không có metric nào so câu trả lời với `reference_answer` để xem có đúng không. Trang 06 đang gọi việc này là `relevance`. DeepEval có `GEval`: mình viết tiêu chí bằng lời, judge tự sinh các bước chấm.

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

correctness = GEval(
    name="Correctness",
    criteria=("Compare the actual output with the expected output. The answer is in Vietnamese. "
              "Penalize wrong facts, wrong formulas or numbers. Missing minor details is OK."),
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT,
                       LLMTestCaseParams.EXPECTED_OUTPUT],
    model=judge, threshold=0.6,
)
```

Nên ghi cố định danh sách bước chấm bằng `evaluation_steps=[...]` thay cho `criteria`, để judge không sinh bước mới mỗi lần chạy. Điểm ổn định hơn.

**Xong khi.** Báo cáo có thêm cột Reciprocal rank, Refusal, Correctness, và câu không có đáp án không còn làm sai điểm trung bình.

### Giai đoạn 4. Chạy như test với pytest (S)

**Việc cần làm.** Viết `eval/test_rag_deepeval.py`. Mỗi câu trong JSONL là một test.

```python
import pytest
from deepeval import assert_test

@pytest.mark.parametrize("test_case", load_test_cases(), ids=lambda tc: tc.additional_metadata["id"])
def test_rag(test_case):
    assert_test(test_case, metrics)
```

Chạy:

```bash
deepeval test run eval/test_rag_deepeval.py -c     # -c: dùng cache, câu nào đã chấm thì không chấm lại
```

**(kiểm tra ở bước 0)** cờ cache `-c` và cờ chạy song song `-n` trong bản 4.3.

Sau khi đổi một thứ trong pipeline (ví dụ chunk size), chỉ cần chạy lại bước A rồi lệnh trên. Test nào fail thì đó là câu bị kém đi.

**Xong khi.** `deepeval test run` chạy được và in bảng pass/fail. Đây là bản thay cho `eval_cli.py` ở cấp 2.4.

### Giai đoạn 5. Thêm Ragas để học và so sánh (M, 1 đến 2 ngày)

**Việc cần làm.** Viết `eval/ragas_run.py` đọc cùng file JSONL, chạy các metric Ragas tương ứng và in bảng đặt cạnh điểm DeepEval.

```python
from ragas.metrics.collections import (
    Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall, ContextRelevance,
)

faithfulness = Faithfulness(llm=ragas_llm)
result = await faithfulness.ascore(
    user_input=row["question"], response=row["answer"],
    retrieved_contexts=row["retrieved_contexts"],
)
print(result.value, result.reason)
```

Ragas 0.4 đã bỏ `evaluate()` (vẫn chạy nhưng đã deprecated) và khuyên dùng `ascore()` cho từng metric hoặc decorator `@experiment`. Với MiniRag, một vòng `for` gọi `ascore` từng câu là dễ hiểu nhất.

**Embedding cho `AnswerRelevancy`.** Metric này cần embedding. Dùng lại `intfloat/multilingual-e5-small`, nhưng e5 cần tiền tố `"query: "` hoặc `"passage: "`. AnswerRelevancy so câu hỏi gốc với các câu hỏi do LLM sinh ra, nên cả hai phía đều dùng `"query: "`. Cần viết một lớp bọc nhỏ, vì lớp HuggingFace có sẵn của Ragas không tự thêm tiền tố. **(kiểm tra ở bước 0)** tên lớp `HuggingFaceEmbeddings` trong `ragas.embeddings` và hai hàm `embed_text`, `embed_texts`.

**Có một lối tắt nhưng không nên dùng lúc học.** DeepEval có module bọc sẵn metric của Ragas. Tiện, nhưng che mất cách Ragas thật sự chạy. Dùng thẳng Ragas thì học được nhiều hơn.

**Xong khi.** Có bảng so sánh, mỗi metric một dòng, điểm DeepEval và Ragas đặt cạnh nhau trên cùng bộ câu trả lời, kèm vài dòng nhận xét vì sao hai bên lệch nhau (ví dụ faithfulness của DeepEval chỉ phạt claim **mâu thuẫn**, còn Ragas phạt cả claim **không có căn cứ**).

### Giai đoạn 6. Kiểm tra lại chính judge (S đến M)

Judge là LLM nên cũng có thể chấm sai. Trước khi tin điểm, cần biết nó sai bao nhiêu.

**Việc cần làm.**
1. Chọn 20 câu trả lời trong JSONL, gồm cả câu tốt và câu kém.
2. Tự chấm tay: faithful hay không, đúng hay không. Lưu vào `eval/human_labels_vi.json`.
3. So nhãn tay với ba judge: judge cũ của trang 06, DeepEval, Ragas. Tính tỉ lệ đồng ý.
4. Ghi vào lab note `docs/labs/01-judge-agreement.md`.

**Xong khi.** Biết judge nào gần với mình nhất. Nếu tỉ lệ đồng ý dưới khoảng 70% thì điểm của judge đó chỉ nên xem như tham khảo.

### Giai đoạn 7. Hiện kết quả trên trang 06 (tùy chọn, S)

Thêm một expander "Kết quả DeepEval và Ragas" ở trang 06, đọc các file `deepeval_*.json` và `ragas_*.json` trong `eval_runs/`. **Không chạy** DeepEval từ trong Streamlit, vì một lần chạy có thể mất hàng chục phút. Chỉ đọc kết quả đã có.

---

## 6. Tóm tắt công sức

| Giai đoạn | Công sức | Có sửa code cũ không |
|---|---|---|
| 0. Thử nhanh | S | Không, chỉ thêm biến vào `.env` |
| 1. Xuất JSONL | S | Không (cách nhanh) |
| 2. Chấm bằng DeepEval | M | Không |
| 3. Metric riêng và GEval | S | Không |
| 4. pytest | S | Không |
| 5. Ragas để so sánh | M | Không |
| 6. Kiểm tra judge | S đến M | Không |
| 7. Hiện trên trang 06 | S | Có, thêm một expander |

Tổng khoảng 5 đến 7 buổi part-time. Giai đoạn 0 đến 4 là phần chính. Giai đoạn 5 và 6 phục vụ việc học và để tin được số đo.

---

## 7. Những điều cần chốt khi review

1. **Môi trường.** Cài chung vào `.venv` hiện tại, hay tách `.venv-eval` nếu Ragas đụng phiên bản LangChain? Mình đề xuất thử `--dry-run` trước rồi mới quyết.
2. **Judge.** Dùng chính gemma4 (vừa trả lời vừa chấm) hay một model khác trong `ollama list`? Cùng một model tự chấm bài của mình thường dễ dãi hơn. Nếu máy có model thứ hai thì nên dùng làm judge.
3. **Refactor pipeline.** Đồng ý làm cách nhanh trước (import từ file trang), để việc chuyển pipeline sang `rag_lib.py` lại sau?
4. **Số câu.** Bắt đầu với 4 câu để đo thời gian, rồi mới chạy cả bộ 14 câu và sau đó 60 câu của cấp 2.1.

---

## Nguồn

- [deepeval trên PyPI](https://pypi.org/project/deepeval)
- [DeepEval: dùng Ollama làm judge](https://deepeval.com/integrations/models/ollama)
- [DeepEval: hướng dẫn đánh giá RAG](https://deepeval.com/docs/guides-rag-evaluation)
- [DeepEval changelog 2026](https://deepeval.com/changelog/changelog-2026)
- [ragas trên PyPI](https://pypi.org/project/ragas/)
- [Ragas: chuyển từ v0.3 sang v0.4](https://docs.ragas.io/en/latest/howtos/migrations/migrate_from_v03_to_v04/)
- [Ragas: LLM adapters (ví dụ Ollama)](https://docs.ragas.io/en/latest/howtos/llm-adapters/)
- [Chấm RAG bằng LLM local hay trả JSON lỗi (OneUptime)](https://oneuptime.com/blog/post/2026-08-31-ragas-local-llm-invalid-json/markdown)
