# Redesign MiniRag: tách phần học và app chạy thật trên FastAPI + React

Viết ngày 17/12/2026. Hưng đã duyệt ngày 17/12/2026 với 4 quyết định ở [mục 9](#9-quyết-định-đã-chốt-17122026). Cấp 6 đã commit (`a2fd49a`), nên code bắt đầu đổi từ giai đoạn 0. Cấp 7 (chat nhiều lượt) được gộp vào redesign này.

---

## Tóm tắt

- **Một lõi, hai khu trong cùng một app.** Code RAG hiện nằm rải ở `rag_lib.py`, `01_minimal_rag.py`, `vector_db.py` và trong chính các trang Streamlit. Toàn bộ được gom vào một package Python `minirag/` (lõi dùng chung). App mới là FastAPI + React, có hai khu tách riêng: **Learn** (các bài học 01 đến 10) và **Studio** (app chạy thật). Hai khu dùng chung API, `data/`, Qdrant và kho log SQLite.
- **Agent giữ nguyên graph LangGraph hiện tại.** Không thêm, bớt hay đổi node nào của graph cấp 6. Studio chỉ hiển thị mỗi node như một bước của agent, kèm prompt và số liệu riêng. Cấp 7 thêm một bước viết lại câu hỏi theo lịch sử **trước khi** gọi graph, nên graph vẫn y nguyên.
- **Mỗi lần chạy đều để lại dấu vết.** Mọi câu hỏi tạo một run trong SQLite, gồm span của từng agent, từng lần gọi LLM (prompt, token, thời gian) và kết quả retrieve. UI xem được live khi đang chạy và xem lại sau.
- **Dashboard có hai lớp số đo.** Lớp online đo mọi run, không cần đáp án mẫu: latency, token, số vòng retry, tỉ lệ grounding pass, tỉ lệ từ chối. Lớp offline chạy golden set: recall@k, MRR, nDCG, faithfulness, correctness, từ chối đúng/sai, selective accuracy, coverage, chia theo tag và so với run trước.
- **UI dùng Lucian UX/UI**, ưu tiên các element có animation: agent task steps, streaming answer, câu trả lời có nguồn hover được, waterfall cho trace, rolling digits cho KPI, radar cho điểm theo tiêu chí.
- **Đã chốt** ([mục 9](#9-quyết-định-đã-chốt-17122026)): FastAPI + React cho cả hai khu, LangGraph giữ nguyên, log trên SQLite. Streamlit chạy song song tới khi bài học tương ứng đã có trên React.

---

## 1. Hiện trạng và vấn đề

| Hiện trạng | Vấn đề khi làm app chạy thật |
|---|---|
| 10 trang Streamlit, mỗi file 400 đến 1.185 dòng, logic RAG nằm lẫn với UI (ví dụ graph agent nằm trong `app_07_agentic.py`) | Muốn dùng graph ở chỗ khác thì phải import từ một file trang Streamlit |
| `rag_lib.py` 1.088 dòng, `01_minimal_rag.py` phải nạp bằng `importlib` vì tên bắt đầu bằng số | Khó tìm, khó test, khó tách quyền sở hữu |
| `eval_cli.py` tự dựng lại pipeline, trang 06 và 07 cũng tự dựng | Ba nơi dựng pipeline thì dễ lệch cấu hình, số đo không còn so sánh được với nhau |
| Trace ghi vào `logs/traces.jsonl`, eval ghi vào `eval_runs/*.json`, hai định dạng khác nhau | Không có chỗ nào xem chung "run này dùng cấu hình gì, tốn bao lâu, điểm bao nhiêu" |
| Streamlit chạy lại cả file mỗi lần bấm | Hợp để học, nhưng khó làm UI có animation, streaming từng token và cập nhật live |

Theo quyết định ở mục 9, phần học cũng chuyển sang React. Streamlit không bị xoá ngay: trang nào đã có bản React đầy đủ thì mới bỏ bản Streamlit, để lúc nào cũng có một bản chạy được.

---

## 2. Kiến trúc tổng thể

```mermaid
flowchart TB
    subgraph web["web/ (React + Vite + TypeScript, Lucian UX/UI)"]
        L1["Khu Learn<br/>bài 01 đến 10"]
        ST["Khu Studio<br/>Chat, Runs, Evaluation, ..."]
    end
    A["api/ FastAPI<br/>REST + SSE"]
    L1 <-->|"HTTP"| A
    ST <-->|"HTTP, SSE stream"| A
    subgraph core["minirag/ (lõi dùng chung)"]
        AG["agents/<br/>graph LangGraph hiện tại"]
        RT["retrieval/<br/>hybrid, rerank, MMR"]
        EV["evaluation/<br/>metric, judge, runner"]
        OB["observability/<br/>tracer, run store"]
        CF["config + profiles"]
    end
    A --> core
    SL["Streamlit cũ<br/>(chạy song song, bỏ dần)"] --> core
    CLI["eval_cli.py<br/>(giữ lệnh cũ)"] --> core
    core --> D[("data/<br/>bài học")]
    core --> Q[("Qdrant")]
    core --> S[("var/minirag.db<br/>SQLite: runs, spans, eval")]
    core --> O["Ollama gemma4"]
```

Quy tắc phụ thuộc chỉ có một chiều: `api/`, Streamlit và `eval_cli.py` được import `minirag/`, còn `minirag/` không bao giờ import Streamlit hay FastAPI. Nhờ vậy lõi chạy được trong terminal, trong test và từ mọi giao diện.

Learn và Studio là hai khu trong cùng một app React, có thanh điều hướng riêng và route riêng (`/learn/...`, `/studio/...`). Chúng tách nhau ở UI nhưng gọi chung một API. Ví dụ bài 07 trong Learn và màn Chat trong Studio chạy đúng cùng một graph, chỉ khác cách trình bày: bài học mở rộng từng bước kèm giải thích, Studio thì gọn và đo đạc.

### 2.1 Profile cấu hình dùng chung

Hiện mỗi trang tự đặt giá trị mặc định. Đề xuất thêm **profile**: một bộ cấu hình có tên, lưu trong `config/profiles.toml` (Python 3.12 đọc TOML sẵn bằng `tomllib`, không cần thêm thư viện).

```toml
[profiles.default]           # đúng mặc định hiện tại sau cấp 3 đến 6
embedding = "Qwen/Qwen3-Embedding-0.6B"
reranker = "BAAI/bge-reranker-v2-m3"
chunking = { strategy = "C", size = 800, overlap = 100 }
retrieval = { hybrid_backend = "python", k = 4, candidates = 20, rerank_threshold = 0.1, rerank_floor = 0.03 }
agent = { grader = "sufficiency", expansions = [], max_retries = 2 }
llm = { provider = "ollama", model = "gemma4", num_ctx = 8192 }

[profiles.fast]              # e5-small + mmarco cho máy yếu
embedding = "intfloat/multilingual-e5-small"
reranker = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
```

Mỗi run lưu tên profile và hash của cấu hình đã dùng. Dashboard nhóm và so sánh theo hash này, nên hai run chỉ được đặt cạnh nhau khi biết chúng khác nhau ở đâu. Trang học vẫn cho chỉnh từng tham số, chỉ là giá trị ban đầu lấy từ profile.

---

## 3. Cấu trúc thư mục đề xuất

```
MiniRag/
├── minirag/                       # LÕI DÙNG CHUNG (package Python), xong ở giai đoạn 0
│   ├── basics.py                  # bản dùng chung của 01_minimal_rag.py: settings, loader, embedding, LLM
│   ├── common.py                  # rag_lib section 0: danh sách model, golden set, token budget
│   ├── chunking.py                # chiến lược A đến F, parent-child, neighbours, contextual chunking
│   ├── retrieval/
│   │   ├── keyword.py             # tokenize, BM25, RRF, HybridRetriever
│   │   ├── rerank.py              # Reranker, threshold, MMR
│   │   └── pipeline.py            # hybrid + rerank + threshold như trang 03 đến 05 và graph đang chạy
│   ├── store.py                   # vector_db.py cũ (Qdrant)
│   ├── generation.py              # câu trả lời có trích dẫn qua Anthropic SDK
│   ├── citations.py               # prompt có nguồn đánh số, kiểm tra trích dẫn (trang 05)
│   ├── agents/graph.py            # graph LangGraph cấp 6, chuyển nguyên từ app_07_agentic.py
│   ├── evaluation/
│   │   ├── metrics.py             # hit, recall@k, MRR, nDCG
│   │   ├── judge.py               # judge và lưu lần chạy (trang 06)
│   │   └── agentic.py             # chấm một câu chạy qua graph
│   ├── tracing.py                 # rag_trace.py cũ
│   └── runstore.py                # giai đoạn 1: SQLite cho run, span, LLM call, eval run
├── api/                           # FastAPI
│   ├── main.py                    # uvicorn api.main:app
│   ├── routes/ chat.py, runs.py, eval.py, kb.py, agents.py, health.py, learn.py
│   ├── jobs.py                    # job nền: ingest, eval run
│   └── schemas.py                 # Pydantic model cho request/response
├── web/                           # Vite + React + TypeScript
│   └── src/
│       ├── learn/                 # khu Learn: Lesson01 … Lesson10
│       ├── studio/                # khu Studio: Chat, Runs, RunDetail, Evaluation, Compare, Knowledge, Agents, Health
│       ├── components/lucian/     # element port từ Lucian, giữ dòng license ở đầu file
│       ├── components/charts/
│       ├── lib/api.ts, lib/sse.ts
│       └── styles/tokens.css      # --ux-* light/dark
├── legacy_streamlit/              # các trang Streamlit hiện tại, bỏ dần khi bài React tương ứng xong
├── scripts/                       # 01_minimal_rag.py … 07_agentic_rag.py, script học chạy trong terminal
├── eval/golden/*.json             # các golden set (chuyển từ thư mục gốc)
├── config/profiles.toml
├── data/                          # dữ liệu dùng chung, giữ nguyên
├── var/                           # .gitignore: minirag.db, qdrant_local/, logs/, eval_runs/
├── eval_cli.py                    # giữ ở gốc, chỉ gọi minirag.evaluation, để lệnh trong labs vẫn chạy
└── docs/
```

Vài điểm cần nói rõ:

- **Lệnh cũ vẫn chạy.** `eval_cli.py` ở gốc trở thành file mỏng gọi vào `minirag/`, nên các lệnh ghi trong `docs/labs/*.md` không phải sửa. `streamlit run app.py` vẫn chạy trong lúc chuyển, cho tới khi khu Learn trên React có đủ 10 bài.
- **`eval/` khớp với [EVAL_PLAN_vi.md](EVAL_PLAN_vi.md).** Plan DeepEval đặt script trong `eval/`. Ở đây phần lõi (metric, runner) vào `minirag/evaluation/`, còn script DeepEval và Ragas vẫn để trong `eval/` và đọc dữ liệu từ run store. Nguyên tắc "sinh một lần, chấm nhiều lần" giữ nguyên.
- **Dữ liệu sinh ra gom vào `var/`.** `qdrant_local/`, `logs/`, `eval_runs/` hiện nằm rải ở gốc. Gom lại thì `.gitignore` chỉ cần một dòng. Các file `eval_runs/*.json` cũ được import một lần vào SQLite để dashboard có lịch sử ngay từ đầu.

---

## 4. Thiết kế agent

### 4.1 Graph giữ nguyên

Theo quyết định của Hưng, graph LangGraph của cấp 6 **không đổi gì**: cùng node, cùng cạnh, cùng prompt, cùng tùy chọn (grader `sufficiency` hoặc `relevance`, HyDE, step-back, decomposition, số lần thử lại). Giai đoạn 0 chỉ chuyển `build_graph()` và các prompt từ `app_07_agentic.py` sang `minirag/agents/` để API dùng được. Cách kiểm tra là chạy `eval_cli.py --agentic` trên cùng tập câu trước và sau khi chuyển.

Trên Studio, mỗi node được hiện như một bước của agent:

| Node trong graph | Tên hiển thị | Gọi LLM? | Việc |
|---|---|---|---|
| `route` | Router | Có | Chọn trả lời thẳng (chào hỏi, hỏi về trợ lý) hay tìm trong tài liệu |
| `answer_direct` | Trả lời thẳng | Có | Trả lời không cần tài liệu |
| `hyde`, `step_back`, `decompose` | Mở rộng câu hỏi | Có | Chỉ chạy khi bật trong profile |
| `rewrite_query` | Viết lại câu hỏi | Có | Tạo câu tìm kiếm, có phản hồi từ grader khi thử lại |
| `retrieve` | Retriever | Không | Hybrid + rerank + threshold |
| `grade_documents` | Grader | Có | "Các nguồn này đã đủ để trả lời trọn vẹn chưa", chưa đủ thì tìm lại, hết lượt thì từ chối |
| `generate` | Answerer | Có | Viết câu trả lời có trích dẫn |
| `check_grounding` | Verifier | Có | Kiểm tra câu trả lời có nguồn đỡ, không đạt thì viết lại |

**Cấp 7 nằm ngoài graph.** Bước viết lại câu hỏi theo lịch sử chạy trước khi gọi graph: lượt đầu bỏ qua, các lượt sau viết lại câu hỏi thành câu đứng độc lập rồi đưa vào graph như một câu hỏi bình thường. Lỗi thì dùng câu gốc. Nhờ vậy graph không đổi, và số đo cấp 6 vẫn dùng được.

**Evaluator** cũng nằm ngoài graph: đây là judge của trang 06, chạy trong eval run.

### 4.2 Vì sao giữ graph thay vì để agent tự gọi tool

- **Graph (LangGraph StateGraph):** đường đi do code định sẵn, LLM chỉ ra quyết định nhỏ ở mỗi nút (trả JSON). Đây là cách trang 07 đang làm, và là cách được giữ.
- **Tool-calling (ReAct):** đưa cho LLM một danh sách tool, LLM tự quyết gọi tool nào, bao nhiêu lần.

Với gemma4 chạy local, graph hợp hơn: model nhỏ ra quyết định JSON đơn giản ổn định hơn tự lên kế hoạch nhiều bước, và [MASTRA_REVIEW_vi.md](MASTRA_REVIEW_vi.md) cũng ghi nhận tool calling của gemma4 qua Ollama đôi khi bị client bỏ sót. Đường đi cố định còn giúp số đo của các run so sánh được với nhau.

### 4.3 Quan hệ với Mastra

API có endpoint `POST /api/retrieve`, nên sau này một agent Mastra vẫn gọi được vào đúng pipeline Python để làm thí nghiệm riêng. App chính dùng LangGraph.

### 4.4 Agent hiện trên UI ra sao

Màn **Agents** liệt kê từng node: mô tả, prompt hiện tại, model đang dùng, và số liệu 7 ngày gần nhất (số lần gọi, latency p50/p95, tỉ lệ lỗi parse JSON, token trung bình). Mỗi run lưu hash của prompt từng node, nên nếu sau này sửa prompt thì dashboard vẫn tách được điểm trước và sau.

---

## 5. Log chi tiết cho mỗi lần chạy

### 5.1 Ghi gì

Mỗi câu hỏi tạo một **run**. `Tracer` hiện tại đã có span; cần thêm span lồng nhau (span của agent chứa span của LLM call và của retrieval) và vài trường mới.

| Mức | Trường |
|---|---|
| Run | `run_id`, `conversation_id`, `turn`, thời điểm, nguồn (`studio`, `learn`, `eval`), tên profile, hash cấu hình, câu hỏi gốc, câu hỏi sau khi viết lại, câu trả lời, nguồn đã trích, trạng thái, tổng thời gian, thời gian tới token đầu |
| Span agent | tên node, hash của prompt, đầu vào và đầu ra rút gọn, quyết định (ví dụ Grader: "chưa đủ, thiếu công thức"), thời gian, lỗi |
| LLM call | prompt đầy đủ, response, model, `prompt_eval_count`, `eval_count`, `num_ctx`, cảnh báo khi prompt gần chạm `num_ctx`, parse JSON thành công hay không |
| Retrieval | từng chunk: hạng BM25, hạng vector, điểm RRF, điểm rerank, có bị threshold loại không, có bị cắt vì `build_context` không (`dropped_chunks`) |
| Feedback | người dùng bấm thích/không thích, kèm ghi chú |

Câu hỏi vẫn đi qua `mask_pii` trước khi ghi, như `rag_trace.py` đang làm.

### 5.2 Lưu ở đâu

Đề xuất SQLite (`var/minirag.db`, dùng module `sqlite3` có sẵn của Python). Lý do: một file, không cần server, lọc và tổng hợp bằng SQL cho dashboard được ngay. JSONL vẫn xuất ra được để trang 08 tiếp tục dạy về trace, và để cấp 8.2 (OpenTelemetry sang Langfuse hoặc Phoenix) chỉ cần thêm một exporter.

Các bảng chính: `runs`, `spans`, `llm_calls`, `retrievals`, `feedback`, `eval_runs`, `eval_items`, `conversations`.

### 5.3 Xem live khi đang chạy

API stream sự kiện qua SSE (Server-Sent Events): `agent_start`, `agent_end`, `retrieval`, `token`, `final`. LangGraph có sẵn `astream` với `stream_mode` gồm `updates`, `messages` và `custom`, nên không phải tự viết lại vòng lặp. Trên UI, danh sách bước của agent sáng dần theo từng sự kiện, câu trả lời chạy ra từng chữ.

---

## 6. Dashboard và tiêu chí đánh giá

Có hai lớp số đo, khác nhau ở chỗ có cần đáp án mẫu hay không.

### 6.1 Online: mọi run, không cần đáp án mẫu

| Nhóm | Chỉ số |
|---|---|
| Tốc độ | latency p50/p95 cả run và theo agent, thời gian tới token đầu |
| Chi phí | số lần gọi LLM mỗi run, prompt token và output token, số run có prompt gần chạm `num_ctx` |
| Hành vi agent | phân bố route, số vòng retry trung bình, tỉ lệ Grader nói "chưa đủ", các node mở rộng câu hỏi đã chạy (HyDE, step-back, decomposition) |
| Chất lượng ước lượng | tỉ lệ Verifier đạt ngay lần đầu, tỉ lệ từ chối, điểm rerank cao nhất (thấp là dấu hiệu tài liệu không có), số nguồn trích mỗi câu trả lời |
| Người dùng | tỉ lệ thích/không thích, các câu bị chê gần nhất |
| Lỗi | tỉ lệ lỗi theo agent, lỗi parse JSON, Ollama timeout |

### 6.2 Offline: eval run trên golden set

Eval run chạy như job nền, có thanh tiến độ, và dùng đúng graph mà app dùng.

| Nhóm | Chỉ số | Đã có trong code? |
|---|---|---|
| Retrieval | hit@1, hit@k, recall@1/5/10, MRR, nDCG@10 | Có (`evaluate_retrieval`, `eval_cli`) |
| Sinh câu trả lời | faithfulness (judge phải trích dẫn), answer correctness so với `reference` | Một phần; judge có trích dẫn là cấp 2.3, chưa làm |
| Từ chối | tỉ lệ từ chối đúng (câu `not_in_docs`), tỉ lệ từ chối sai (câu có đáp án) | Có (`refusal_rates`) |
| Agent | selective accuracy, coverage, số lần gọi LLM, độ trễ thêm của HyDE/step-back/decomposition | Có từ cấp 6 |
| Nhiều lượt | độ chính xác câu nhiều lượt so với câu một lượt | Mới, cấp 7 |
| Tài nguyên | RAM đỉnh, thời gian embed | Có (`rss_mb`, `peak_rss_mb`) |

Mọi chỉ số đều **chia theo tag** (`general`, `exact_term`, `cross_lingual`, `multi_hop`, `not_in_docs`...) và **so với run trước** cùng golden set.

Dashboard vẽ thêm **dải nhiễu** đo ở cấp 2: chênh lệch nhỏ hơn một câu (khoảng 0,021 recall@5 trên 48 câu có chấm) được tô xám, để không ai đọc nhầm nhiễu thành cải thiện. Luật chặn của `eval_cli` (recall@5 giảm, hoặc faithfulness giảm quá 0,02) hiện thành nhãn "regression" màu đỏ trên run đó.

---

## 7. Các màn hình của Studio và element Lucian

Mỗi element dưới đây mình đã tìm thấy trong catalog Lucian (480 element, bản 1.2.0). Khi làm thật, element sẽ được `get` về và port sang React theo `references/porting.md` của plugin: giữ nguyên hình dạng và thông số animation (thời lượng, easing, delay), chỉ đổi framework, dữ liệu và màu theo token `--ux-*`. Element nào cũng tôn trọng `prefers-reduced-motion`.

| Màn hình | Nội dung | Element Lucian dự kiến |
|---|---|---|
| **Khung app** | Sidebar thu gọn được, ⌘K để nhảy trang hoặc tìm run, đổi light/dark, toast thông báo | #417 Collapsible sidebar, #046 Command palette, #471 Command K button, #447 Day–night dark mode toggle, #435 Toast notifications |
| **Chat** (màn chính) | Ô hỏi có câu ví dụ tự gõ khi trống; các bước agent sáng dần khi đang chạy; câu trả lời stream ra; số trích dẫn hover thì hiện nguồn; nút thích/không thích; chọn profile và chương | #233 Rotating-example AI prompt box, #454 Agent task steps, #086 Streaming AI answer, #224 AI answer with traceable sources, #263 Flowing gradient thinking text, #005 Paper plane send button, #416 Tabs |
| **Runs** (log) | Bảng run mới chạy trượt vào từ trên; lọc chỉ lỗi; sắp xếp thì các dòng bay về chỗ mới; bấm dòng thì panel chi tiết trượt ra | #227 Live table with incoming orders, #166 Log error filter, #317 Sort list with flying rows, #273 Detail side panel from a list row, #449 Pagination |
| **Run detail** (trace) | Waterfall thời gian theo agent và LLM call; đường đi trong graph phát sáng theo thứ tự; xem input/output dạng cây JSON; xem lại run từng bước | #168 Request timing waterfall, #201 Step-by-step automation flow, #146 JSON value tree, #191 Event replay tape |
| **Evaluation** (dashboard) | KPI số cuộn khi đổi; đổi khoảng thời gian thì đường biểu đồ uốn sang dạng mới; bốn biểu đồ nhỏ chung trục thời gian; radar điểm theo tiêu chí; heatmap số run theo ngày | #098 Live metric with rolling digits, #426 Stats, #047 Period segmented control, #400 Synced-cursor small multiples, #154 Overlapping skill radar, #151 Weekly contribution grid, #095 Bar chart that changes shape |
| **Compare** | Chọn 2 run, slope chart cho điểm từng tag trước và sau, bullet chart so với ngưỡng | #359 Score-or-rank slope chart, #163 Bullet chart target, #293 Product compare tray |
| **Knowledge** | Cây thư mục `data/`, xem chunk của từng bài, upload file mới (cấp 8), tiến độ ingest | #102 Nested file tree, #432 File upload, #075 Upload progress panel, #439 Skeleton card |
| **Agents** | Thẻ từng agent với prompt, version, số liệu; xem khác biệt giữa hai version prompt | #044 FAQ accordion, #127 Change hunk review, #098 Live metric with rolling digits |
| **Health** (doctor) | Ollama, model, Qdrant, embedding đã tải chưa, mỗi dịch vụ một thanh trạng thái; widget lỗi tự thử lại | #238 Status page with uptime bars, #090 Error widget that plugs back in, #440 First-run empty state |

Element không có sẵn thì tự viết, dùng cùng token `--ux-*` để nhìn đồng bộ. Ví dụ biểu đồ hai đường có dải nhiễu: Lucian có #165 Forecast confidence band gần giống, có thể port lại để vẽ dải nhiễu.

### 7.1 Khu Learn trên React

Mỗi bài học trên Streamlit trở thành một trang trong khu Learn, giữ nguyên nội dung giải thích và các thí nghiệm. Phần tính toán của bài (so sánh chunking, so sánh hybrid, rerank, eval...) gọi API `/api/learn/...`, API gọi vào lõi. Element Lucian cũng dùng ở đây, ví dụ #042 Step-by-step wizard để đi qua các bước pipeline, #044 FAQ accordion cho phần thuật ngữ (nội dung `ui_help.py`), #076 Gliding tooltip cho icon "?" cạnh mỗi thiết lập.

Vì dùng chung run store, hai khu nối với nhau được:

- Bài 08 (logging) có nút "Mở trace này trong Studio".
- Mỗi bước agent trên Studio có link "Học thêm" về bài tương ứng (Retriever về bài 03 và 04, Grader về bài 07, Evaluator về bài 06).
- Eval run chạy từ `eval_cli`, từ bài 06 hay từ Studio đều hiện trên dashboard, có nhãn nguồn.

---

## 8. API

| Method | Path | Việc |
|---|---|---|
| `POST` | `/api/chat` | Gửi câu hỏi (kèm `conversation_id`, `profile`, `chapter`), trả về SSE stream |
| `GET` | `/api/conversations/{id}` | Lịch sử một cuộc hội thoại |
| `POST` | `/api/retrieve` | Chỉ chạy Retriever, cho thí nghiệm (Mastra, so sánh) |
| `GET` | `/api/runs`, `/api/runs/{id}` | Danh sách run có lọc, chi tiết một run kèm span |
| `POST` | `/api/runs/{id}/feedback` | Thích/không thích |
| `POST` | `/api/eval/runs` | Tạo eval run (golden set, profile, chế độ retrieval-only hay đầy đủ) |
| `GET` | `/api/eval/runs`, `/api/eval/runs/{id}`, `/api/eval/compare?a=&b=` | Kết quả, so sánh |
| `GET` | `/api/metrics/online?from=&to=&group_by=` | Số liệu tổng hợp cho dashboard |
| `GET` | `/api/agents`, `/api/agents/{name}` | Agent, prompt, số liệu |
| `GET` | `/api/kb/documents`, `/api/kb/chunks?doc=` | Tài liệu và chunk |
| `GET` | `/api/health` | Doctor: Ollama, model, Qdrant, embedding |
| `GET` | `/api/profiles` | Danh sách profile |
| `POST` | `/api/learn/...` | Các thí nghiệm của bài học (so chunking, so retrieval, rerank...), thêm dần theo bài |

Job dài (eval run, ingest) chạy trong một worker nền của chính FastAPI ở giai đoạn đầu. Chưa cần Celery hay Redis vì chỉ có một người dùng.

---

## 9. Quyết định đã chốt (17/12/2026)

| # | Câu hỏi | Hưng chốt |
|---|---|---|
| 1 | Stack | **FastAPI + React** (Vite, TypeScript) |
| 2 | Kiểu agent | **Giữ nguyên graph LangGraph hiện tại**, không thay đổi gì so với bản cấp 6 |
| 3 | Nơi lưu log và kết quả eval | **SQLite** |
| 4 | Phần học | **Cũng chuyển sang FastAPI + React**, cùng app với Studio |
| | Thời điểm | Chờ cấp 6 xong mới làm. Cấp 6 đã commit ở `a2fd49a` |

---

## 10. Lộ trình

> **Trạng thái (17/12/2026), branch `redesign`:** giai đoạn 0 đến 7 đã xong (commit `ab889a4` đến giai đoạn 6–7). Còn giai đoạn 8: chuyển 10 bài học sang React; trong lúc chờ, khu Learn mở trang Streamlit tương ứng.

> **Thay đổi ngày 17/12/2026 (Hưng):** phần học được tách hẳn khỏi app. App MiniRag (`./start_app.sh`, FastAPI + React) không còn khu Learn và không dùng từ ngữ của bài học. Phần học vẫn là Streamlit (`./start_learn.sh`), được thiết kế lại (menu theo nhóm, trang chủ, theme chung bảng màu với app) và nằm trong thư mục `learn/`. Giai đoạn 8 (viết lại bài học bằng React) bị bỏ. Cấu trúc thư mục mới nằm ở mục 7 của README.

Công sức ước lượng như UPGRADE_PLAN: **S** khoảng một buổi, **M** một đến hai ngày, **L** khoảng một tuần. Mỗi giai đoạn là một commit riêng.

| Giai đoạn | Việc | Công sức | Xong khi |
|---|---|---|---|
| 0 | Tách lõi `minirag/` từ `rag_lib.py`, `01_minimal_rag.py`, `vector_db.py`, `rag_trace.py` và graph trong `app_07_agentic.py` (chuyển nguyên, không đổi logic). Trang Streamlit đổi import sang lõi. Thêm `config/profiles.toml` | M đến L | `eval_cli --retrieval-only` cho **đúng y** số trước khi tách; mọi trang Streamlit vẫn mở được |
| 1 | Run store SQLite, tracer có span lồng nhau, ghi LLM call và token; import `eval_runs/*.json` cũ | M | Một câu hỏi qua graph tạo đủ run, span, LLM call trong DB |
| 2 | FastAPI: chat qua SSE, runs, health, profiles | M | Gọi `/api/chat` bằng `curl` thấy sự kiện stream ra |
| 3 | React: khung app (hai khu Learn và Studio) + màn Chat với element Lucian | M đến L | Hỏi trên web thấy các bước agent sáng dần, câu trả lời stream, hover trích dẫn ra nguồn; chạy được light/dark, màn 375px, bàn phím |
| 4 | Màn Runs và Run detail | M | Mở lại một run cũ, xem waterfall và quyết định của từng node |
| 5 | Evaluation: eval run nền, dashboard online/offline, Compare | M đến L | Chạy golden set từ UI, số khớp với `eval_cli`; so hai run thấy chênh theo tag và dải nhiễu |
| 6 | Cấp 7: viết lại câu hỏi theo lịch sử trước graph, lịch sử chat, 5 đến 8 câu nhiều lượt trong golden set | M đến L | Độ chính xác câu nhiều lượt gần bằng câu một lượt |
| 7 | Màn Agents, Knowledge, Health | M | Màn Agents hiện đúng số liệu từng node từ run store |
| 8 | Khu Learn: chuyển 10 bài từ Streamlit sang React, mỗi bài một commit, bỏ bản Streamlit khi bài React đủ | L đến 2L | Mỗi bài trên React làm được mọi thí nghiệm của bản Streamlit |

Tổng cộng khoảng 5 đến 7 tuần part-time, lâu hơn bản đề xuất đầu vì phần học cũng chuyển sang React. Giai đoạn 0 là quan trọng nhất và rủi ro nhất, nên nó có số eval trước và sau để chứng minh không có gì thay đổi hành vi.

---

## 11. Rủi ro

- **Đụng với việc khác.** Plan DeepEval (EVAL_PLAN_vi.md) nếu làm thì nên làm sau giai đoạn 1, để script đọc từ run store.
- **gemma4 chậm trên máy local.** Một câu hỏi qua đủ agent có thể gọi LLM 4 đến 7 lần. UI phải cho thấy đang chạy tới đâu (đây là lý do chọn #454 Agent task steps), và profile `fast` dùng embedding, reranker nhẹ hơn.
- **Element Lucian là demo.** Element có dữ liệu mẫu và đôi khi có hành vi không cần (ví dụ #227 tự thêm đơn hàng mỗi vài giây). Khi port phải nối vào dữ liệu thật và bỏ phần giả lập, nhưng giữ đúng animation. Mỗi file port giữ dòng license MIT ở đầu.
- **Lucian cần mạng khi `get`.** CLI lấy element từ lucianlabs.dev hoặc GitHub, rồi cache trong `~/.cache/lucian-uxui`. Sau khi port, code nằm trong repo nên app chạy offline được.
- **Hai bản phần học trong lúc chuyển.** Trong giai đoạn 8, một bài có thể có cả bản Streamlit và bản React. Logic chỉ nằm ở lõi nên hai bản không lệch nhau về pipeline; bản Streamlit được xoá ngay khi bản React đủ.
