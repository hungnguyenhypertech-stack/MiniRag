# Đánh giá Mastra để làm chatbot cho MiniRag

Tài liệu này chỉ để đọc và quyết định, chưa có code để chạy. Mọi phiên bản và tính năng được kiểm tra ngày 16/12/2026 trên npm, PyPI và docs chính thức của Mastra. Các đoạn TypeScript bên dưới lấy từ docs của Mastra, chỉ để minh hoạ cách đọc cú pháp.

---

## Tóm tắt

- **Mastra** là framework TypeScript để làm AI agent. Một package lo đủ phần agent, tool, memory, RAG, workflow, eval, và có sẵn giao diện chat để thử (**Studio**, chạy ở `localhost:4111`).
- **Chạy được với Ollama và gemma4**, không cần API key. Có hai cách nối, xem mục 4. Cần lưu ý: tool calling của gemma4 qua Ollama đôi khi bị client bỏ sót khi bật thinking mode.
- **Điểm mạnh nhất cho mục tiêu "làm chatbot"**: memory theo từng user và từng cuộc hội thoại có sẵn, lưu xuống file SQLite chỉ với vài dòng cấu hình. Ở MiniRag (Python), phần này mình phải tự làm (cấp 7 trong UPGRADE_PLAN).
- **Điểm yếu khi ghép với MiniRag**: Mastra không có BM25 và không có reranker kiểu cross-encoder như MiniRag đang dùng. Muốn có hybrid search và rerank như trang 03, 04 thì phải tự viết lại bằng TypeScript, hoặc để Python làm phần đó.
- **Khuyến nghị**: thử Mastra theo hướng "lai". Python giữ phần retrieval đã tinh chỉnh (Qdrant, e5, BM25, rerank) và mở thành một API nhỏ. Mastra làm phần chatbot: agent, memory, giao diện chat. Cách này học được Mastra mà không phải viết lại RAG. Chi tiết ở mục 6.

---

## 1. Mastra hiểu đơn giản là gì

Mastra hiểu đơn giản là "LangChain + LangGraph + LangSmith gộp lại, viết cho TypeScript". Mastra do nhóm từng làm Gatsby (framework web) xây dựng, mã nguồn mở theo Apache 2.0. Một số tính năng doanh nghiệp (SSO trong Studio, RBAC, Agent Builder) cần license riêng khi chạy production, còn khi học và dev thì dùng được hết.

Mastra chạy trên Node.js (môi trường chạy JavaScript/TypeScript ngoài trình duyệt), giống như Python chạy file `.py`.

### Phiên bản hiện tại

| Package | Bản mới nhất | Ngày ra | Dùng để |
|---|---|---|---|
| `@mastra/core` | 1.89.0 | 09/12/2026 | Agent, tool, workflow, Mastra instance |
| `mastra` (CLI) | 1.43.0 | 09/12/2026 | Lệnh `mastra dev` để chạy server và Studio |
| `@mastra/memory` | 1.44.0 | 09/12/2026 | Memory cho chatbot |
| `@mastra/rag` | 2.8.3 | 02/12/2026 | Chunking, vector query tool, rerank |
| `@mastra/evals` | 1.10.14 | 09/12/2026 | Scorer (chấm điểm) |
| `@mastra/qdrant` | 1.1.8 | 02/12/2026 | Nối Qdrant |
| `@mastra/fastembed` | 1.4.0 | 25/11/2026 | Embedding chạy local (ONNX) |
| `@mastra/libsql` | 1.34.0 | 09/12/2026 | Lưu memory vào file SQLite |
| `ollama-ai-provider-v2` | 4.1.0 | 22/10/2026 | Nối Ollama |

Tất cả cần **Node.js 22.13 trở lên**.

Để so sánh, phía Python của MiniRag: `langgraph` 1.3.3 (12/12/2026), `langchain-core` 1.9.5, `langchain-ollama` 1.2.0.

**Một điều cần biết về tốc độ.** Mastra 1.0 ra ngày 20/01/2026. Từ đó tới nay đã có khoảng 100 bản 1.x, tức gần hai bản mỗi tuần. Tính năng mới đến nhanh, nhưng docs và bài viết trên mạng cũng cũ đi rất nhanh. Khi học, nên đọc docs chính thức thay vì blog cũ, nhất là bài viết trước 2026 (thời bản 0.x, API khác nhiều).

---

## 2. Đọc TypeScript cho người mới

Phần này đủ để đọc được các ví dụ của Mastra. Đối chiếu với Python cho dễ nhớ.

| Ý | Python | TypeScript |
|---|---|---|
| Import | `from langgraph.graph import StateGraph` | `import { Agent } from '@mastra/core/agent'` |
| Biến | `agent = ...` | `const agent = ...` (không gán lại được) hoặc `let x = ...` (gán lại được) |
| Dict | `{"id": "a", "name": "A"}` | `{ id: 'a', name: 'A' }` (key không cần ngoặc kép) |
| Tạo object từ class | `Agent(id="a")` | `new Agent({ id: 'a' })` |
| Hàm ngắn | `lambda x: x * 2` | `(x) => x * 2` (gọi là arrow function) |
| Hàm async | `async def f(): ...` và `await f()` | `async () => { ... }` và `await f()` |
| Vòng lặp stream | `async for chunk in stream:` | `for await (const chunk of stream)` |
| Kiểu dữ liệu | `def f(x: str) -> int` | `function f(x: string): number` |
| Chuỗi có biến | `f"Xin chào {name}"` | `` `Xin chào ${name}` `` (dấu backtick) |
| Cho file khác dùng | (mặc định) | phải ghi `export` |
| Cài thư viện | `pip install ...` | `npm install ...` |
| File khai báo thư viện | `requirements.txt` | `package.json` |

**Zod** là thư viện mô tả "dữ liệu phải có hình dạng thế nào", giống Pydantic bên Python. Mastra dùng Zod để khai báo input và output của tool và workflow step. Ví dụ `z.object({ location: z.string() })` nghĩa là "một object có field `location` kiểu chuỗi".

### Đọc thử một agent

```typescript
import { Agent } from '@mastra/core/agent'      // lấy class Agent từ package

export const testAgent = new Agent({             // tạo agent, cho file khác dùng
  id: 'test-agent',                              // tên định danh, dùng để gọi lại
  name: 'Test Agent',
  instructions: 'You are a helpful assistant.',  // system prompt
  model: 'openai/gpt-...',                       // với Ollama sẽ khác, xem mục 4
})
```

Gọi agent:

```typescript
const response = await agent.generate('Help me organize my day')
console.log(response.text)                       // giống print() bên Python
```

Bên Python tương đương gần nhất là `create_agent(model, tools, system_prompt=...)` rồi `agent.invoke(...)`.

---

## 3. Các khối chính của Mastra

### 3.1 Agent

Agent là LLM được giao instructions và tools. Agent tự quyết định gọi tool nào, gọi mấy lần, khi nào dừng. Có hai cách gọi:

- `agent.generate(...)`: chờ xong hết rồi trả về `text`, `toolCalls`, `toolResults`, `steps`, `usage`.
- `agent.stream(...)`: trả về từng token, hợp với chatbot (chữ hiện ra dần).

Agent còn có structured output (trả về object đúng schema), guardrails, human-in-the-loop (dừng chờ người duyệt trước khi gọi tool), và supervisor agent (một agent điều phối nhiều agent con).

### 3.2 Tool

Tool là một hàm mà agent được phép gọi. Tạo bằng `createTool` với `id`, `description`, `inputSchema` (Zod), `outputSchema` và `execute`. Description viết rõ thì model chọn tool đúng hơn, giống tool của LangChain.

Mastra cũng gọi được tool từ **MCP server** (Model Context Protocol), nên có thể dùng lại các MCP server có sẵn.

### 3.3 Memory (phần đáng chú ý nhất cho chatbot)

Memory cần một nơi lưu (storage). Cách đơn giản nhất là `LibSQLStore` với `url: 'file:./local.db'`, tức một file SQLite trên máy. Có bốn lớp memory:

| Lớp | Hiểu đơn giản là | Bật mặc định |
|---|---|---|
| Message history | Giữ N tin nhắn gần nhất (ví dụ `lastMessages: 20`) | Có |
| Working memory | "Sổ tay" về user: tên, sở thích, mục tiêu. Mặc định nhớ xuyên mọi cuộc hội thoại của cùng user | Không |
| Semantic recall | RAG trên chính lịch sử chat: tìm tin nhắn cũ có nghĩa gần với câu hỏi mới | Không |
| Observational memory | Agent chạy nền tóm tắt tin cũ thành "nhật ký quan sát", giữ context nhỏ khi chat rất dài. Docs khuyên dùng | Không |

Mỗi lần gọi agent, truyền hai ID:

- `resource`: ai đang chat (ví dụ `user-123`).
- `thread`: cuộc hội thoại nào (ví dụ `conversation-123`).

Gọi lại với cùng hai ID thì agent nhớ những gì đã nói. Bên LangGraph tương đương là checkpointer và `thread_id`, nhưng working memory và semantic recall thì phải tự làm.

**Lưu ý với máy local.** Observational memory cần một model chạy nền có context từ 128.000 token và đủ nhanh. Docs chỉ thử với model cloud. Với gemma4 trên Ollama, sẽ chạy được về nguyên tắc, nhưng mỗi lần tóm tắt sẽ tốn thêm thời gian của chính model đang trả lời. Khi học, nên bắt đầu với message history và working memory trước.

### 3.4 RAG

Package `@mastra/rag` có:

- `MDocument.fromText / fromMarkdown / fromHTML` để nạp tài liệu.
- `doc.chunk(...)` với 9 chiến lược: `recursive`, `character`, `token`, `markdown`, `semantic-markdown`, `html`, `json`, `latex`, `sentence`. Dữ liệu MiniRag là HTML, nên chiến lược `html` có sẵn là điểm cộng.
- Vector store: Qdrant, pgvector, Pinecone, MongoDB, LibSQL, Chroma và nhiều loại khác.
- `createVectorQueryTool()`: biến vector store thành một tool cho agent tự gọi. Đây là cách làm "agentic RAG" nhanh nhất.
- Metadata filter (lọc theo payload), `rerank()`, và GraphRAG.

**Khác với MiniRag ở hai chỗ:**

1. **Không có BM25 / hybrid search có sẵn.** Docs gọi "vector + metadata filter" là hybrid, nhưng đó không phải hybrid theo nghĩa vector + keyword như trang 03. Muốn có BM25 thì phải tự làm hoặc dùng sparse vector của Qdrant.
2. **`rerank()` dùng LLM để chấm**, kết hợp với điểm vector và vị trí. MiniRag trang 04 dùng cross-encoder (`sentence-transformers`), nhanh hơn và không tốn lượt gọi LLM. Với gemma4 local, rerank bằng LLM sẽ chậm rõ.

### 3.5 Workflow

Workflow dùng khi các bước đã biết trước, cần kiểm soát thứ tự. Tạo bước bằng `createStep`, ghép bằng `createWorkflow(...).then(step1).then(step2).commit()`. Có `.parallel()`, `.branch()` (rẽ nhánh theo điều kiện), vòng lặp, `.foreach()`, suspend/resume (dừng chờ người duyệt), chạy theo lịch.

So với LangGraph: LangGraph vẽ graph bằng node và edge (`add_node`, `add_edge`, `add_conditional_edges`). Mastra viết theo kiểu chuỗi `.then()`, dễ đọc hơn khi luồng đi thẳng, nhưng vòng lặp kiểu "grade documents xong quay lại rewrite query" của trang 07 sẽ phải viết bằng vòng lặp `dowhile` thay vì một cạnh quay lui.

### 3.6 Evals (scorer)

Package `@mastra/evals` có 17 scorer dựng sẵn, trong đó có các chỉ số RAG quen thuộc: `faithfulness`, `hallucination`, `answer-relevancy`, `context-precision`, `context-relevance`, `completeness`, `tool-call-accuracy`, `multi-turn-judge`.

Điểm riêng: gắn scorer thẳng vào agent để chấm **trong lúc chạy thật** (live eval), có `sampling` để chỉ chấm một phần câu trả lời. Có thêm dataset và experiment để chạy lại cùng bộ câu hỏi và so kết quả.

Các chỉ số này trùng khá nhiều với DeepEval và Ragas trong `docs/EVAL_PLAN_vi.md`. Nếu chatbot làm bằng Mastra, có thể dùng scorer của Mastra cho phần chatbot, còn DeepEval vẫn giữ cho pipeline Python.

### 3.7 Studio và giao diện chat

- **Studio** (`mastra dev`, mở `localhost:4111`): chat thử với agent, xem từng tool call, đổi model và temperature, xem trace, xem memory của thread, chạy workflow. Đây gần như là một chatbot UI có sẵn để dev, không cần viết frontend.
- **REST API** tự sinh, ví dụ `POST /api/agents/:agentId/stream`. Nghĩa là Streamlit (Python) cũng gọi được agent Mastra qua HTTP.
- **Giao diện thật**: tích hợp với AI SDK UI (`useChat`), assistant-ui, CopilotKit, và các framework như Next.js, Vite + React.
- **Channels**: nối agent vào Slack, Discord, Telegram, WhatsApp, Microsoft Teams.

---

## 4. Chạy Mastra với Ollama và gemma4

### 4.1 Nối model chat

Model router của Mastra không hiểu chuỗi `ollama/gemma4`. Có hai cách:

| Cách | Làm thế nào | Ghi chú |
|---|---|---|
| A. Provider package | Cài `ollama-ai-provider-v2`, tạo model bằng `ollama('gemma4')` rồi truyền vào `model` của agent | Cách docs Mastra chỉ dẫn. Mặc định gọi `http://localhost:11434/api` |
| B. Endpoint kiểu OpenAI | `model: { id: 'custom/gemma4', url: 'http://localhost:11434/v1' }` | Không cần cài thêm gì. Docs ghi rõ phải dùng URL gốc `/v1`, không phải URL `/chat/completions` |

Ngoài ra có package cộng đồng `ai-sdk-ollama` (4.7.0, 06/12/2026), ghi là "reliable tool calling". Nếu cách A gặp lỗi tool call, đây là phương án thay.

### 4.2 Rủi ro với tool calling của gemma4

Gemma 4 hỗ trợ function calling. Tuy vậy, có báo cáo (issue của OpenCode, nhiều người gặp) rằng khi gemma4 bật thinking mode, Ollama trả kèm field `reasoning`, và client theo chuẩn OpenAI bỏ qua luôn phần `tool_calls`. Kết quả là agent trả lời "tôi không gọi được tool" thay vì gọi tool. Cách vòng được người dùng báo lại là tắt thinking (`reasoning_effort: "none"`). Đây là báo cáo của người dùng, chưa phải bản sửa chính thức.

Nghĩa là với MiniRag: bước đầu tiên khi thử Mastra nên là kiểm tra một tool đơn giản chạy được với gemma4, trước khi xây gì phức tạp.

### 4.3 Embedding tiếng Việt

MiniRag đang dùng `intfloat/multilingual-e5-small` (384 chiều, cần tiền tố `query: ` và `passage: `). Bên Mastra có ba lựa chọn:

1. **`@mastra/fastembed` với `multilingual-e5-large`**: có sẵn, tự thêm tiền tố query/passage. Nhưng là bản large (1024 chiều, nặng hơn), vector không dùng chung được với collection hiện có.
2. **`@mastra/fastembed` với model custom**: nạp file ONNX của e5-small từ Hugging Face. Về lý thuyết cho ra vector giống bên Python, cần kiểm tra bằng cách so vài vector.
3. **Không embed ở TypeScript**: để Python làm retrieval (mục 6, phương án lai). Cách này tránh được câu hỏi "vector hai bên có khớp không".

### 4.4 Qdrant

`@mastra/qdrant` nối được Qdrant đang chạy bằng Docker (`http://localhost:6333`). Nhưng collection của MiniRag (`chunks_<vân tay>`) được tạo bởi `vector_db.py` với payload riêng. Mastra đọc payload theo dạng `metadata` của nó, nên không chắc đọc được nguyên văn collection cũ. Nếu đi đường thuần TypeScript, nên ingest lại vào collection mới có tên riêng (ví dụ `mastra_chunks`).

---

## 5. So sánh với LangChain / LangGraph

| Tiêu chí | Mastra | LangChain + LangGraph (MiniRag đang dùng) |
|---|---|---|
| Ngôn ngữ | TypeScript | Python (có bản JS riêng là LangGraph.js) |
| Phong cách | Trọn gói: agent, memory, RAG, eval, UI dev trong một chỗ | Nhiều mảnh ghép, tự chọn và tự nối |
| Agent loop | `new Agent({...})`, tool bằng `createTool` | `create_agent(...)` hoặc tự vẽ graph |
| Workflow | `.then()`, `.branch()`, `.parallel()` theo chuỗi | Graph với node, edge, conditional edge. Linh hoạt hơn cho vòng lặp phức tạp |
| Memory chatbot | Có sẵn 4 lớp, lưu SQLite/Postgres | Checkpointer giữ state theo `thread_id`. Long-term memory phải tự làm thêm |
| RAG | Chunking, vector store, query tool, LLM rerank | Hệ sinh thái lớn nhất: BM25, cross-encoder, mọi loại retriever |
| Embedding local | fastembed (ONNX), ít model | sentence-transformers, dùng được gần như mọi model trên Hugging Face |
| Eval | Scorer có sẵn, live eval | Dùng ngoài: DeepEval, Ragas, LangSmith |
| Xem trace và thử | Studio miễn phí, chạy local | LangSmith (cloud, trả phí khi dùng nhiều) hoặc Langfuse/Phoenix |
| Giao diện chat | Studio để dev, REST API, AI SDK UI, channel Slack/Discord | Tự làm (MiniRag dùng Streamlit) |
| Độ ổn định API | Ra bản rất nhanh, docs thay đổi nhiều | Đã qua 1.x, ổn định hơn |
| Ollama | Qua provider cộng đồng hoặc endpoint OpenAI | `langchain-ollama` chính chủ |

**Ánh xạ trang 07 (agentic) sang Mastra để dễ hình dung:**

| Node LangGraph trong `app_07_agentic.py` | Bên Mastra |
|---|---|
| `route` + `add_conditional_edges` | `.branch()` hoặc để agent tự quyết |
| `rewrite_query` | Một `createStep` gọi LLM |
| `retrieve` | Step gọi vector store, hoặc tool gọi API Python |
| `grade_documents` quay lại `rewrite_query` | Vòng `dowhile` bao quanh rewrite → retrieve → grade |
| `generate`, `check_grounding` | Step gọi agent, scorer `faithfulness` để kiểm tra |

**Tóm lại**: Mastra hơn ở phần "làm thành sản phẩm chatbot" (memory, UI, API, channel). LangChain/LangGraph hơn ở phần "RAG chất lượng cao bằng Python" mà MiniRag đã đầu tư.

---

## 6. Ba hướng đi

### Hướng 1. Lai: Python làm retrieval, Mastra làm chatbot (khuyến nghị)

```
Người dùng
   │
   ▼
Mastra Studio / UI chat ──► Mastra Agent (gemma4 qua Ollama)
                               │   memory: LibSQL (file local)
                               │
                               └─► tool "search_docs" ──HTTP──► API Python nhỏ
                                                                   │ rag_lib.py
                                                                   │ e5-small + BM25 + rerank
                                                                   ▼
                                                                Qdrant (Docker)
```

- **Được**: giữ nguyên retrieval đã đo và tinh chỉnh. Học đúng phần mới của Mastra: agent, tool, memory, Studio. Khối lượng TypeScript ít.
- **Mất**: phải viết thêm một API Python nhỏ (FastAPI, khoảng 30 đến 50 dòng). Chạy hai tiến trình.
- **Hợp với**: mục tiêu "làm chatbot" và "học Mastra" cùng lúc.

### Hướng 2. Thuần TypeScript

Ingest lại dữ liệu bằng `MDocument.fromHTML` + `fastembed` vào collection Qdrant mới, dùng `createVectorQueryTool`.

- **Được**: một ngôn ngữ, đúng kiểu Mastra hướng dẫn, học sâu nhất.
- **Mất**: mất BM25 và cross-encoder rerank; phải đo lại chất lượng tiếng Việt từ đầu. Nhiều TypeScript nhất.

### Hướng 3. Ở lại Python

Làm chatbot bằng LangGraph (checkpointer + `thread_id`) và `st.chat_message` của Streamlit. Đây chính là cấp 7 "Chat nhiều lượt" trong UPGRADE_PLAN_vi.md.

- **Được**: không học ngôn ngữ mới, dùng lại mọi thứ.
- **Mất**: không học được Mastra; memory dài hạn và UI phải tự làm.

---

## 7. Rủi ro cần biết trước

1. **Tool calling của gemma4** qua Ollama có thể hỏng khi bật thinking (mục 4.2). Kiểm tra sớm nhất.
2. **Tốc độ local.** Mỗi tính năng "thông minh" (observational memory, LLM rerank, scorer chấm bằng LLM, semantic-markdown chunking) là thêm lượt gọi gemma4. Trên máy local, nên bật từng cái một.
3. **Docs thay đổi nhanh.** Gần hai bản mỗi tuần. Khi đã cài, nên khoá phiên bản trong `package.json` để ví dụ không bị vỡ giữa chừng.
4. **Node.js 22.13 trở lên.** Cần kiểm tra trên Mac bằng `node -v` trước khi bắt đầu.
5. **Hai ngôn ngữ trong một project.** Nếu đi hướng 1, nên để phần Mastra ở thư mục riêng (ví dụ `MiniRag/chatbot/`) để `.venv` và `node_modules` không lẫn vào nhau.
6. **License.** Học và dev thì miễn phí hết. Chỉ SSO trong Studio, RBAC và Agent Builder cần license khi chạy production.

---

## 8. Lộ trình gợi ý (khi quyết định làm)

Chưa làm gì ở bước này. Đây là thứ tự nên đi nếu chọn hướng 1.

| Bước | Việc | Xong khi |
|---|---|---|
| 0 | Kiểm tra Node.js ≥ 22.13, tạo project bằng `npm create mastra@latest` trong `MiniRag/chatbot/` | Studio mở được ở `localhost:4111` |
| 1 | Nối gemma4 qua Ollama, chat thử trong Studio | Agent trả lời tiếng Việt |
| 2 | Thêm một tool đơn giản (ví dụ trả về giờ hiện tại) | gemma4 gọi tool thật, thấy trong Studio |
| 3 | Viết API Python nhỏ bọc `rag_lib.py`, thêm tool `search_docs` | Agent trả lời có dẫn nguồn từ dữ liệu MiniRag |
| 4 | Bật memory (LibSQL file), thử hỏi tiếp câu trước | Hỏi "còn cái kia thì sao?" vẫn hiểu đúng |
| 5 | Thêm working memory | Agent nhớ tên và sở thích qua nhiều cuộc chat |
| 6 | Gắn scorer `faithfulness` và `answer-relevancy` với sampling thấp | Thấy điểm trong Studio |
| 7 | (Tuỳ chọn) Chuyển luồng trang 07 sang workflow Mastra để so với LangGraph | Hai bản cho kết quả tương đương |

Mỗi bước nên là một thread riêng, như các bước tutorial trước.

---

## 9. Câu hỏi cần Hưng quyết

1. Chọn hướng nào: lai (1), thuần TypeScript (2), hay ở lại Python (3)?
2. Chatbot sẽ chạy ở đâu: chỉ trên máy (Studio là đủ), web riêng, hay Slack/Telegram?
3. Giữ gemma4, hay thử thêm một model local khác có tool calling ổn định hơn nếu bước 2 thất bại?
4. Kế hoạch DeepEval đang tạm dừng: tiếp tục song song, hay chờ xong phần chatbot?

---

## Nguồn

- Docs Mastra: [Agents](https://mastra.ai/docs/agents/overview), [Tools](https://mastra.ai/docs/agents/tools), [Memory](https://mastra.ai/docs/memory/overview), [Semantic recall](https://mastra.ai/docs/memory/semantic-recall), [Observational memory](https://mastra.ai/docs/memory/observational-memory), [RAG overview](https://mastra.ai/reference/rag/overview), [Retrieval](https://mastra.ai/reference/rag/retrieval), [Qdrant](https://mastra.ai/integrations/vectors/qdrant), [Workflows](https://mastra.ai/docs/workflows/overview), [Evals](https://mastra.ai/docs/evals/overview), [Built-in scorers](https://mastra.ai/docs/evals/built-in-scorers), [Studio](https://mastra.ai/docs/studio/overview), [Ollama provider](https://mastra.ai/models/providers/ollama), [License](https://mastra.ai/docs/license). Nội dung docs được đọc từ repo [mastra-ai/mastra](https://github.com/mastra-ai/mastra) ngày 16/12/2026.
- Mã nguồn `@mastra/fastembed` (danh sách model và tiền tố e5): repo mastra-ai/mastra, thư mục `packages/fastembed`.
- [AI SDK Ollama provider](https://ai-sdk.dev/providers/community-providers/ollama)
- [Báo cáo lỗi tool calling gemma4 qua Ollama](https://github.com/anomalyco/opencode/issues/20995)
- [Function calling với Gemma 4](https://ai.google.dev/gemma/docs/capabilities/function-calling)
- [Mastra vs LangGraph (Rework, cập nhật 07/12/2026)](https://resources.rework.com/tools/ai-data-infra/mastra-vs-langgraph)
- Phiên bản: registry.npmjs.org và pypi.org, kiểm tra ngày 16/12/2026.
