# GraphRAG trong MiniRag: hiểu từ gốc và tự dựng bằng tay

Ngày viết: 21/12/2026. Tài liệu này đi kèm bài 11 của bộ bài học (`learn/app_11_graphrag.py`, trang **11 · GraphRAG**), script chạy trong terminal `learn/11_graphrag.py` và phần lõi `minirag/graphrag.py`, `minirag/graphrag_zero.py`. Số đo nằm trong lab note [labs/11-graphrag.md](labs/11-graphrag.md).

Bạn nên đọc theo thứ tự này:

1. Đọc mục 1 đến 3 để nắm GraphRAG giải quyết vấn đề gì và các khái niệm chính.
2. Chạy `extract --limit 5 --show` (mục 4.1) để tận mắt xem LLM trích xuất gì từ một chunk.
3. Mở trang 11, đi lần lượt năm tab. Mỗi tab ứng với một mục 4.x trong tài liệu này.
4. Đọc mục 6 (đo lường) và mục 7 (khi nào nên dùng), rồi làm vài bài tập ở mục 9.

---

## 1. GraphRAG giải quyết vấn đề gì

Pipeline hiện tại của MiniRag (bài 01 đến 07) tìm chunk theo hai cách: so **vector** (nghĩa gần nhau) và so **từ khoá** (BM25), gộp bằng RRF rồi rerank. Cả hai cách đều hỏi cùng một câu: *chunk này có giống câu hỏi không?*

Cách đó làm tốt với câu hỏi một ý, kiểu "Phân kỳ KL có đối xứng không?". Có hai loại câu hỏi mà nó làm kém:

**Câu multi-hop:** câu trả lời nằm ở chỗ *nối* hai khái niệm, thường ở hai bài khác nhau. Ví dụ trong golden set:

- `mh-002`: "PageRank liên quan gì đến chuỗi Markov?" Bằng chứng nằm ở bài Bayes (chương 05) và bài phân rã ma trận (chương 02).
- `mh-003`: "Ma trận Hessian xác định dương tại điểm tới hạn nghĩa là gì, và ma trận xác định dương được định nghĩa thế nào?" Câu này cần bài giải tích nhiều biến (chương 03) và bài tính chất ma trận (chương 02).

Vector search lấy top k chunk giống *cả câu hỏi*. Chunk chỉ nói về PageRank và chunk chỉ nói về chuỗi Markov đều chỉ giống một nửa, nên có thể cùng bị đẩy xuống dưới.

**Câu tổng quát (global):** ví dụ "Tài liệu nói về những chủ đề lớn nào?". Không có chunk nào trả lời câu này, vì câu trả lời là bức tranh chung của nhiều chunk.

GraphRAG thêm một index thứ hai để xử lý hai loại câu này: một **graph** gồm các khái niệm (entity) và quan hệ giữa chúng.

- Với câu multi-hop, mình tìm hai entity "PageRank" và "chuỗi Markov" trong graph. Nếu có cạnh nối chúng, chunk nêu quan hệ đó chính là chunk cần tìm. Cách này gọi là **local search**.
- Với câu tổng quát, mình chia graph thành các nhóm khái niệm liên quan chặt với nhau (community), cho LLM tóm tắt từng nhóm, rồi trả lời từ các bản tóm tắt. Cách này gọi là **global search**.

> **Điều cần nhớ:** GraphRAG không thay vector search. Nó thêm một đường tìm khác. Các benchmark (GraphRAG-Bench, ICLR 2026) cho thấy với câu hỏi thực tế thông thường, RAG không dùng graph hay ngang bằng, thậm chí tốt hơn GraphRAG. Graph chủ yếu có ích với câu multi-hop và câu tổng quát. Vì vậy trong MiniRag, graph search là **tuỳ chọn**, và mình đo trước khi tin.

---

## 2. Bức tranh tổng thể

```
LÚC INDEX (chạy một lần)                                LÚC HỎI (mỗi câu hỏi)

data/ ─► chunk (C, 800/100) ─┬─► embed ─► Qdrant ───────► vector search ─┐
                             ├─► BM25 index ────────────► BM25 search ───┼─► RRF ─► rerank ─► top k ─► LLM
                             └─► EXTRACT (LLM, chậm) ──┐                  │
                                                       ▼                  │
                                  BUILD graph (networkx) ──► graph search ┘   (không gọi LLM)
                                                       │
                                                       └─► COMMUNITY + tóm tắt (LLM) ─► global search
```

Có bốn bước, hai bước đầu chạy lúc index:

| Bước | Chạy khi nào | Tốn gì | Code |
|---|---|---|---|
| 1. EXTRACT | index, một lần | 1 lần gọi LLM cho mỗi chunk (gemma4: khoảng 11 s/chunk) | `extract_all()`, `extract_chunk()` |
| 2. BUILD | index, mỗi lần mở app | vài mili giây (chỉ đọc cache) | `build_graph()` |
| 3. SEARCH (local) | mỗi câu hỏi | 1 lần embed câu hỏi + đi trên graph (dưới 1 ms) | `GraphIndex.search()` |
| 4. GLOBAL | index (tóm tắt) + mỗi câu hỏi | 1 lần gọi LLM cho mỗi community lúc index, 1 lần lúc trả lời | `detect_communities()`, `summarize_communities()`, `global_search()` |

Điểm mấu chốt về chi phí: **mọi việc chậm đều dồn vào lúc index.** Lúc hỏi, graph search không gọi LLM nào.

---

## 3. Các khái niệm chính, với ví dụ trong data/

| Khái niệm | Nghĩa | Ví dụ |
|---|---|---|
| **Entity** (node) | Một khái niệm mà tài liệu nhắc tới | "chuỗi Markov", "MAP", "phân kỳ KL", "ma trận Hessian" |
| **Quan hệ** (relation, cạnh) | Một câu nối hai entity, LLM đọc được trong chunk | "MAP → tương đương với → điều chuẩn L2" |
| **Triple** | Bộ ba (nguồn, quan hệ, đích) như LLM ghi | ("CRF", "bỏ giả định độc lập của", "HMM") |
| **Provenance** | Mỗi node và cạnh nhớ nó đến từ chunk nào | node "chuỗi Markov" có `chunks = {a80363…, 5f2c…}` |
| **Alias** | Tên khác của cùng entity | "phân kỳ KL" và "KL divergence" |
| **Seed** | Entity của câu hỏi, điểm xuất phát khi tìm | câu `mh-002` có seed "PageRank" và "chuỗi Markov" |
| **Hop** | Một bước đi theo một cạnh | 1 hop từ "MAP" tới "tiên nghiệm Gauss" |
| **Hub** | Entity có rất nhiều cạnh | "ma trận", "xác suất" |
| **Bridge** (cầu nối) | Chunk nêu quan hệ giữa hai seed | chunk "PageRank tính phân phối dừng của chuỗi Markov" |
| **Community** | Nhóm entity nối với nhau dày hơn với phần còn lại | nhóm {MLE, MAP, tiên nghiệm, hậu nghiệm, …} |

Vì sao cần **provenance**? Graph chỉ là bản đồ. Thứ đưa vào prompt cho LLM vẫn là **chunk gốc**, vì chunk có đủ chi tiết, công thức và có thể trích dẫn. Nếu node không nhớ chunk nguồn thì graph search không quay lại được văn bản.

---

## 4. Bốn bước, từng bước một

### 4.1. EXTRACT: LLM đọc chunk và ghi ra entity, quan hệ

**Làm gì.** Với mỗi chunk, gửi cho LLM prompt `EXTRACT_PROMPT` (trong `minirag/graphrag.py`) kèm nội dung chunk. LLM trả về JSON:

```json
{"entities": [{"name": "MAP", "type": "method", "aliases": ["Maximum A Posteriori"],
               "description": "Chọn tham số có xác suất hậu nghiệm cao nhất"}],
 "relations": [{"source": "Phạt L2", "relation": "là", "target": "Tiên nghiệm Gauss",
                "description": "Phạt L2 tương ứng với tiên nghiệm Gauss"}]}
```

Đây là kết quả thật của gemma4 trên một chunk của bài Bayes (13 giây). Từ chunk đó, gemma4 lấy được 9 entity (CRF, MLE, entropy chéo, MAP, tiên nghiệm Gauss, phạt L2, tiên nghiệm Laplace, phạt L1, …) và 6 quan hệ, trong đó có hai quan hệ rất đắt giá: "Phạt L2 là tiên nghiệm Gauss" và "Phạt L1 là tiên nghiệm Laplace".

**Tự thử ngay:**

```bash
.venv/bin/python learn/11_graphrag.py extract --chapter bayesian --limit 5 --show
```

**Các quyết định trong prompt và lý do:**

- **Tối đa 8 entity, 8 quan hệ.** Model nhỏ để mặc thì hay liệt kê cả những thứ vụn vặt, vừa chậm vừa làm graph nhiễu.
- **"Tên viết như trong đoạn văn".** Cách này giúp các chunk khác nhau dùng cùng một tên, nên việc gộp ở bước 2 dễ hơn.
- **Có trường `aliases`.** Bài học hay viết "Phân kỳ KL (KL divergence)". Alias cho phép gộp hai tên này thành một node.
- **Danh sách `type` cố định.** Nhờ đó bạn thống kê và lọc được theo loại.
- **Dòng cuối chống prompt injection.** Chunk là dữ liệu, không phải chỉ dẫn. Đây là cùng nguyên tắc với system prompt ở bài 01.

**Các thiết lập của LLM** (`extraction_llm()`):

- `format="json"`: Ollama ép model trả về JSON hợp lệ.
- `reasoning=False`: tắt chế độ "thinking" của gemma4. Khi đo, thinking làm thời gian tăng gấp đôi (25 s so với 13 s) mà kết quả không tốt hơn.
- `temperature=0`: chạy lại vẫn ra cùng kết quả.
- `num_predict=900`: giới hạn độ dài, để một chunk lỗi không chạy mãi.

**Đọc kết quả an toàn** (`parse_extraction()`): model nhỏ đôi khi bọc JSON trong \`\`\`json, quên một trường, hoặc ghi quan hệ có đầu mút không nằm trong danh sách entity. Hàm này giữ phần dùng được, bỏ phần hỏng và không bao giờ báo lỗi. Có test cho từng trường hợp trong `tests/test_graphrag.py`.

**Cache.** Mỗi kết quả là một dòng trong `var/graphrag/extract_cache.jsonl`. Khoá cache là SHA-1 của `PROMPT_VERSION | model | nội dung chunk`, nên:

- dừng giữa chừng (Ctrl+C) không mất gì, lần chạy sau chỉ làm các chunk còn thiếu;
- sửa prompt thì tăng `PROMPT_VERSION`, mọi chunk sẽ được trích xuất lại với prompt mới;
- sửa một bài học thì chỉ các chunk của bài đó đổi nội dung, nên chỉ chúng phải chạy lại.

**Chi phí thật trên máy này.** `data/` có 20 bài, chia thành 780 chunk (chiến lược C, 800/100). Với gemma4 trên máy 16 GB, mỗi chunk mất khoảng 11 giây, nên cả bộ mất khoảng 2,5 giờ. Đây là lý do chính khiến GraphRAG đắt: chi phí index tăng theo số chunk, và mỗi lần đổi prompt là phải chạy lại.

```bash
.venv/bin/python learn/11_graphrag.py extract          # toàn bộ, chạy nền được
```

**Microsoft làm thêm gì ở bước này?** Microsoft GraphRAG có "gleaning": hỏi LLM thêm một lần "còn entity nào bị sót không?" để vét thêm. Cách này tăng độ phủ nhưng nhân đôi chi phí. MiniRag không làm, bạn có thể thử ở bài tập 2.

### 4.2. BUILD: gộp JSON của mọi chunk thành một graph

**Làm gì** (`build_graph()`):

1. **Chuẩn hoá tên** (`normalize()`): chữ thường, gộp khoảng trắng, bỏ dấu câu ở hai đầu, chuẩn Unicode NFC. Nhờ đó "Phân kỳ KL", "phân kỳ  KL." và "«phân kỳ kl»" đều thành `phân kỳ kl`. NFC quan trọng với tiếng Việt, vì một chữ có dấu có thể được gõ theo hai cách (một ký tự, hoặc chữ cái cộng dấu rời).
2. **Tách tên trong ngoặc** (`split_parenthesis()`): "Chuỗi Markov (Markov chain)" thành tên chính "Chuỗi Markov" và alias "Markov chain".
3. **Gộp alias** bằng union-find (`_UnionFind`): nếu một chunk ghi "phân kỳ KL" có alias "KL divergence", hai tên được đưa vào cùng một nhóm. Chunk khác chỉ ghi "KL divergence" cũng rơi vào node đó. Alias quá ngắn như "A" hay "n" bị bỏ qua (`good_alias()`), vì gộp theo chúng sẽ dính các khái niệm khác nhau vào nhau.
4. **Thêm node và cạnh**, kèm provenance: node nhớ mọi chunk có nó, cạnh nhớ mọi chunk nêu quan hệ đó và đếm số lần quan hệ được nêu (`weight`).

Graph là **vô hướng**: graph search có thể đi theo cả hai chiều. Chiều gốc vẫn được giữ trong `triples` để bạn đọc.

**Entity resolution là chỗ khó nhất của GraphRAG.** Gộp thiếu thì một khái niệm bị tách thành nhiều node rời nhau, graph search không đi qua được. Gộp ẩu thì hai khái niệm khác nhau bị dính làm một, graph search đi lạc. MiniRag dùng luật đơn giản: chuẩn hoá chuỗi, cộng alias do LLM ghi. Microsoft GraphRAG cũng chủ yếu gộp theo tên trùng. Các hệ thống production thường thêm bước so embedding của tên rồi nhờ LLM xác nhận. Bạn có thể thử ở bài tập 4.

**Xem graph:**

```bash
.venv/bin/python learn/11_graphrag.py stats            # số node, cạnh, hub, loại entity
.venv/bin/python learn/11_graphrag.py stats --export   # ghi var/graphrag/graph.json (mở bằng Gephi được)
```

Tab **2 · BUILD** trên trang 11 vẽ hàng xóm của từng entity.

**Hub.** Những entity như "ma trận" xuất hiện ở hàng trăm chunk và nối với rất nhiều thứ. Nếu graph search cho mọi chunk của hub cùng một điểm, câu hỏi nào nhắc "ma trận" cũng bị kéo về một đống chunk chung chung. Phần 4.3 xử lý chuyện này.

### 4.3. SEARCH: từ câu hỏi tới danh sách chunk (local search)

Đây là phần chạy cho **mỗi câu hỏi**, và cũng là chỗ graph gắn vào pipeline.

**Bước 3a: tìm seed** (`GraphIndex.match_entities()`). Có hai cách:

1. **Chữ trùng:** tên entity (hoặc alias) xuất hiện nguyên văn trong câu hỏi sau khi chuẩn hoá, ví dụ "PageRank". Điểm 1,0. Nếu "ma trận" và "ma trận hessian" cùng khớp, tên dài hơn thắng, vì người hỏi đang nói về Hessian chứ không phải ma trận nói chung.
2. **Embedding:** câu hỏi được so với tên các entity bằng chính embedding model của vector search. Cách này bắt được câu hỏi viết bằng tên khác, tiếng Anh, hoặc gõ không dấu. Điểm là cosine, và chỉ giữ khi điểm từ `MATCH_MIN_SIMILARITY` (0,55) trở lên.

Tên các entity được embed **một lần** rồi lưu vào `var/graphrag/labels_<model>.npz`. Lúc hỏi chỉ phải embed câu hỏi, mà vector search vốn đã làm việc này.

**Bước 3b: cho điểm chunk** (`GraphIndex.search()`). Mỗi chunk nhận điểm từ bốn nguồn:

| Nguồn | Điểm | Ý nghĩa |
|---|---|---|
| Chunk có seed | 1,0 × độ khớp của seed | chunk nói về khái niệm trong câu hỏi |
| Chunk nêu quan hệ của seed | 0,8 × độ khớp (`EDGE_WEIGHT`) | chunk giải thích seed liên quan tới cái gì |
| Chunk của hàng xóm | 0,25 × độ khớp (`NEIGHBOUR_WEIGHT`) | cách một bước, yếu hơn |
| Chunk nối hai seed (bridge) | 2,0 × độ khớp seed 1 × độ khớp seed 2 (`BRIDGE_WEIGHT`) | đúng chunk mà câu multi-hop cần |

Mỗi phần điểm được **chia cho căn bậc hai số chunk** của node hoặc cạnh đó. Một entity xuất hiện ở 150 chunk thì mỗi chunk chỉ nhận 1/√150 ≈ 0,08 phần điểm, còn entity chỉ có ở 2 chunk thì mỗi chunk nhận 1/√2 ≈ 0,71. Ý tưởng này giống IDF trong BM25: thứ xuất hiện ở khắp nơi thì ít giúp phân biệt. Đây là cách xử lý hub.

Nếu hai seed không nối trực tiếp, hàm tìm entity **ở giữa** (hàng xóm chung) và cho các chunk của hai cạnh đó nửa điểm bridge. Đây là đường đi 2 hop: A → X → B.

**Ví dụ nhỏ** (trong `tests/test_graphrag.py`). Có bốn chunk:

- A: "PageRank tính phân phối dừng của một chuỗi Markov trên đồ thị web."
- B: "Chuỗi Markov (Markov chain) có ma trận chuyển và phân phối dừng."
- C: "PageRank xếp hạng trang web theo liên kết."
- D: "Phân kỳ KL không đối xứng."

Câu hỏi "PageRank liên quan gì đến chuỗi Markov?" có hai seed khớp theo chữ. Chunk A có cả hai seed, nêu quan hệ của cả hai, và nêu cạnh nối chúng (bridge), nên đứng đầu. B và C có một seed nên đứng sau. D không liên quan nên không bao giờ được kéo vào. Ngoài ra, câu "KL divergence có đối xứng không" tìm được D qua alias, dù chunk D không có chữ "divergence".

**Bước 3c: gắn vào pipeline.** Danh sách chunk của graph search trở thành **danh sách thứ ba**, gộp với vector và BM25 bằng RRF, **trước** khi rerank (`retrieve_with_threshold(..., graph=...)` trong `minirag/retrieval/pipeline.py`).

Vì sao đặt ở đây mà không ở chỗ khác:

| Vị trí | Được | Mất | Kết luận |
|---|---|---|---|
| **Tầng 1, cạnh vector và BM25, trước rerank** | Graph kéo vào chunk mà hai cách kia bỏ sót. Reranker chấm lại mọi ứng viên, nên chunk nhiễu do graph kéo vào bị loại như mọi chunk khác. | Reranker chấm thêm vài chunk. | **Chọn cách này.** |
| Sau rerank, ghép thẳng vào top k | Không tốn thêm thời gian rerank. | Chunk của graph không qua kiểm tra chất lượng, nên câu hỏi một ý dễ bị nhiễu. | Không chọn. |
| Đổ thẳng graph (các triple) vào prompt | LLM thấy được quan hệ. | Prompt dài, triple do LLM tóm tắt có thể sai và không trích dẫn được. | Không chọn. Có thể thử như bài tập. |
| Chỉ dùng graph, bỏ vector | Đơn giản. | Câu hỏi về chi tiết (số, công thức) thường không có entity rõ ràng. Benchmark cho thấy cách này kém hơn RAG thường. | Không chọn. |
| Chỉ bật graph cho câu multi-hop (router) | Không tốn gì với câu một ý. | Cần một bước phân loại câu hỏi (LLM hoặc luật). | Hợp với agent ở bài 07. Có trong bài tập 5. |

**Chi phí lúc hỏi**, đo trên máy này: tìm seed và đi trên graph mất vài mili giây đến vài chục mili giây (gồm cả embed câu hỏi). Phần tốn thêm thật sự là reranker phải chấm thêm các ứng viên mới mà graph đưa vào. Con số cụ thể nằm trong lab note.

**Tuỳ chọn trong code:**

- `hops` (0 hoặc 1): 0 là chỉ lấy chunk có seed, 1 là đi thêm sang hàng xóm.
- Trọng số RRF của danh sách graph (`--graph-weight`): 1 là ngang hàng vector và BM25, 0,5 là nói nhỏ hơn, 0 là tắt.

### 4.4. GLOBAL: community và tóm tắt

**Vấn đề.** Câu "Tài liệu nói về những chủ đề lớn nào trong xác suất?" không có seed rõ ràng, và không có chunk nào trả lời được.

**Cách của Microsoft GraphRAG**, và bản đơn giản trong MiniRag:

1. **Chia graph thành community** (`detect_communities()`). MiniRag dùng thuật toán Louvain có sẵn trong networkx (`nx.community.louvain_communities`), có trọng số theo số lần quan hệ được nêu. Microsoft dùng Leiden nhiều tầng, tức là community lớn chứa community nhỏ, để trả lời được ở nhiều mức chi tiết. Một tầng là đủ để hiểu ý tưởng.
2. **LLM tóm tắt từng community** (`summarize_communities()`): đưa vào 15 entity quan trọng nhất (nhiều cạnh nhất) kèm mô tả, và 20 quan hệ mạnh nhất. LLM viết tiêu đề và 3 đến 5 câu tóm tắt. Kết quả được lưu trong `var/graphrag/communities.json`.
3. **Global search** (`global_search()`): chọn vài community có tóm tắt gần câu hỏi nhất (cosine), rồi LLM trả lời **từ các bản tóm tắt**.

Microsoft làm bước 3 kiểu map-reduce: hỏi LLM chấm điểm *mọi* community cho câu hỏi (map), rồi gộp các câu trả lời con (reduce). Cách đó kỹ hơn nhưng tốn một lần gọi LLM cho mỗi community, ở mỗi câu hỏi. MiniRag chọn bằng cosine để rẻ hơn. Bài tập 6 cho bạn làm bản map-reduce.

```bash
.venv/bin/python learn/11_graphrag.py communities                 # xem các community
.venv/bin/python learn/11_graphrag.py communities --summarize     # LLM tóm tắt (mỗi community một lần gọi)
.venv/bin/python learn/11_graphrag.py global "Tài liệu nói về những chủ đề lớn nào trong xác suất?"
```

Câu trả lời của global search dựa trên bản tóm tắt do LLM viết, không phải nguyên văn tài liệu. Vì vậy global search hợp với câu hỏi tổng quan, không hợp với câu hỏi cần số liệu hay trích dẫn chính xác.

### 4.5. Kiểu Zero: graph không cần LLM

Tháng 11/2026, Microsoft Research giới thiệu **GraphRAG Zero**. Graph của nó được dựng từ hình học của embedding, nên lúc index không gọi LLM, và lúc hỏi cũng có thể không gọi LLM. Microsoft tự thử trên 200 câu hỏi tổng hợp, với ngân sách 50 chunk. Với câu hỏi tổng quát, độ phủ các ý chính của câu trả lời tăng từ 53,4% (vector RAG) lên 57,4%. Vector RAG vẫn chọn chunk chính xác hơn. Chưa có ai khác lặp lại thử nghiệm này.

Microsoft **chưa công bố** cách dựng node, cạnh và cụm, cũng chưa mở code. GraphRAG Zero chỉ chạy trong Azure AI Search (Foundry IQ) và một container của GitHub Next. Vì vậy MiniRag dựng một **bản mô phỏng** từ các kỹ thuật đã biết (`minirag/graphrag_zero.py`, tab **5** của trang 11):

- **Node là chunk**, không phải entity.
- **Cạnh:** mỗi chunk nối với m = 6 chunk có cosine cao nhất, dùng chính các vector của vector search. Đây là *kNN graph*.
- **Tìm:** lấy 5 chunk đầu của vector search làm seed, rồi lan điểm ra graph bằng *Personalized PageRank*. HippoRAG cũng dùng PageRank cá nhân hoá theo cách này. Chunk cách seed một hai cạnh sẽ nhận điểm.
- **Cụm:** Louvain trên kNN graph. Chunk gần tâm cụm nhất làm đại diện, không cần LLM tóm tắt.

So sánh hai loại graph:

| | Graph entity (phần 1–4) | Graph kiểu Zero (phần 5) |
|---|---|---|
| Node | khái niệm | chunk |
| Cạnh | quan hệ có tên, do LLM đọc ra | "hai chunk nghe giống nhau" (cosine) |
| Chi phí index | 1 lần gọi LLM mỗi chunk (khoảng 2,5 giờ) | vài giây |
| Giải thích được vì sao tìm ra chunk | có: "nối PageRank với chuỗi Markov" | ít: "chunk này gần chunk kia" |
| Đổi prompt hoặc model | phải trích xuất lại | không ảnh hưởng |
| Điểm yếu | entity resolution, LLM bỏ sót hoặc bịa quan hệ | không biết quan hệ là gì, dễ kéo thêm chunk "cùng chủ đề" mà không trả lời câu hỏi |

```bash
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --graph-kind zero --compare latest
```

---

## 5. Bài 11 so với các thư viện

| Việc | Bài 11 (tự dựng) | Microsoft GraphRAG | LightRAG | LazyGraphRAG |
|---|---|---|---|---|
| Trích xuất | 1 lần gọi LLM mỗi chunk | 1 lần + gleaning | 1 lần mỗi chunk | không dùng LLM (cụm danh từ, đồng xuất hiện) |
| Gộp entity | chuẩn hoá + alias | theo tên | theo tên, LLM gộp mô tả | theo tên |
| Local search | seed → chunk, hàng xóm, bridge; RRF với vector và BM25; rerank | seed → entity, quan hệ, chunk, community report | từ khoá cấp thấp và cấp cao → entity, quan hệ | lúc hỏi mới làm việc nặng |
| Community | Louvain 1 tầng | Leiden nhiều tầng | không | có, làm lúc hỏi |
| Global search | chọn tóm tắt bằng cosine | map-reduce trên mọi community | chế độ "global" | tìm sâu dần lúc hỏi |
| Lưu trữ | networkx + JSONL | Parquet + LanceDB | file riêng hoặc Neo4j, PostgreSQL | như GraphRAG |

Hiểu bài 11 rồi thì đọc code của LightRAG hay Microsoft GraphRAG sẽ dễ hơn nhiều: các khối giống nhau, chỉ khác cách làm từng khối.

---

## 6. Đo lường

Mọi thay đổi trong MiniRag đều được đo bằng golden set (`eval/golden/golden_set_all_vi.json`, 60 câu). Golden set có 6 câu `multi_hop` và 8 câu `summary`, đúng loại câu mà graph được kỳ vọng giúp.

```bash
.venv/bin/python eval/eval_cli.py --retrieval-only --label base                     # mốc, không graph
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --compare latest         # graph entity
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --graph-kind zero --compare latest
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --category multi_hop,summary --label graph-mh
```

Cần nhìn vào đâu:

- **recall@5 và MRR theo từng category.** Graph có giúp `multi_hop` và `summary` không, và có làm hại `fact_single`, `exact_term` không. Một câu tương đương khoảng 0,021 recall@5 trên 48 câu có chấm điểm, nên chênh dưới mức đó là nhiễu (xem `docs/labs/00-baseline.md`).
- **`graph_new`** trong từng dòng của file kết quả: số ứng viên mà graph đưa vào mà vector và BM25 không có.
- **`graph_evidence_at`:** chunk chứa bằng chứng đứng ở hạng mấy trong riêng danh sách graph. Nếu graph tìm ra bằng chứng mà sau rerank vẫn không lên top k, vấn đề nằm ở reranker hoặc ở k.
- **`graph_ms_avg` và `rerank_ms_avg`:** graph tốn thêm bao nhiêu thời gian.

Số đo của lần chạy đầu nằm trong [labs/11-graphrag.md](labs/11-graphrag.md). Graph kiểu Zero đã đo; graph entity chưa đo vì việc trích xuất mới dừng ở 181/780 chunk.

---

## 7. Khi nào nên dùng GraphRAG

**Nên thử khi:**

- câu hỏi hay nối nhiều khái niệm nằm ở nhiều tài liệu (multi-hop);
- người dùng hay hỏi tổng quan ("có những cách nào…", "chủ đề chính là gì");
- tài liệu có nhiều thực thể rõ ràng, có tên: người, sản phẩm, hệ thống, điều khoản, khái niệm.

**Chưa nên khi:**

- câu hỏi chủ yếu là tra một ý, một con số, một định nghĩa: hybrid + rerank đã làm tốt;
- tài liệu thay đổi liên tục: mỗi lần đổi phải trích xuất lại, và trên máy local thì chậm;
- chưa có golden set để đo: không đo thì không biết graph giúp hay hại.

Thứ tự nên làm: làm tốt hybrid + rerank trước (bài 03, 04) và có golden set (bài 06). Sau đó mới thêm graph, rồi đo trên đúng các câu multi-hop và câu tổng quát.

---

## 8. Bản đồ code

| File | Hàm / lớp | Vai trò |
|---|---|---|
| `minirag/graphrag.py` | `EXTRACT_PROMPT`, `extraction_llm`, `extract_chunk`, `parse_extraction`, `extract_all` | bước 1 |
| | `load_extract_cache`, `append_extract_cache`, `cache_key`, `chunk_id` | cache và mã chunk |
| | `normalize`, `split_parenthesis`, `good_alias`, `_UnionFind`, `build_graph`, `graph_stats`, `export_graph` | bước 2 |
| | `GraphIndex.match_entities`, `GraphIndex.search`, `neighbourhood`, `to_dot` | bước 3 |
| | `detect_communities`, `summarize_communities`, `summaries_for`, `global_search`, `global_answer_prompt` | bước 4 |
| `minirag/graphrag_zero.py` | `chunk_vectors`, `build_knn_graph`, `ZeroGraphIndex` | phần 5, kiểu Zero |
| `minirag/retrieval/pipeline.py` | `fuse_with_details(..., graph_results)`, `retrieve_with_threshold(..., graph=...)` | gắn graph vào RRF |
| `eval/eval_cli.py` | `--graph`, `--graph-kind`, `--graph-hops`, `--graph-weight` | đo |
| `learn/11_graphrag.py` | `extract`, `stats`, `ask`, `communities`, `global` | chạy trong terminal |
| `learn/app_11_graphrag.py` | năm tab | trang học |
| `tests/test_graphrag.py` | 9 test | kiểm tra không cần LLM |

File sinh ra (nằm trong `var/graphrag/`, không commit): `extract_cache.jsonl`, `labels_<model>.npz`, `chunks_<model>.npz`, `communities.json`, `graph.json`.

---

## 9. Bài tập

1. **Hops.** Đo `--graph-hops 0` và `--graph-hops 1`. Đi sang hàng xóm giúp câu multi-hop hay chỉ thêm nhiễu?
2. **Prompt.** Thêm vào `EXTRACT_PROMPT` một ví dụ mẫu (few-shot), tăng `PROMPT_VERSION` thành `v2`, trích xuất lại một chương (`--chapter probability`) và so số entity, số cạnh, số node lẻ.
3. **Trọng số RRF.** Thử `--graph-weight 0.5` và `2`. Khi nào graph bắt đầu làm hại câu `fact_single`?
4. **Entity resolution.** Gộp thêm hai node khi cosine của tên trên 0,9 (dùng `GraphIndex.vectors`). Đếm xem có bao nhiêu cặp bị gộp nhầm.
5. **Router.** Trong agent của bài 07, chỉ bật graph khi node `route` đánh giá câu hỏi là multi-hop. So độ trễ trung bình với cách bật graph cho mọi câu.
6. **Map-reduce.** Viết lại `global_search` theo kiểu Microsoft: mỗi community trả lời riêng và tự chấm điểm, rồi gộp các câu trả lời có điểm cao. So chất lượng và số lần gọi LLM.
7. **Mention linking.** Sau khi build, nối thêm mỗi entity với mọi chunk có chứa nguyên văn tên của nó. Việc này tính cả những chunk mà LLM đã bỏ sót entity đó. Recall có tăng không, và hub có phình to không?

---

## 10. Câu hỏi tự kiểm tra

1. Vì sao graph search cần provenance (node nhớ chunk nguồn)? *Vì thứ đưa vào prompt vẫn là chunk gốc, và chỉ chunk gốc mới trích dẫn được.*
2. Vì sao chia điểm cho căn bậc hai số chunk của node? *Để hub như "ma trận" không kéo cả trăm chunk chung chung lên đầu, giống IDF trong BM25.*
3. Vì sao đặt graph search trước rerank mà không phải sau? *Để reranker chấm lại cả chunk do graph kéo vào và loại chunk nhiễu.*
4. Lúc hỏi, graph search có gọi LLM không? *Không. Seed được tìm bằng so chữ và embedding, đi trên graph là phép tính trên networkx.*
5. Khi nào dùng global search thay cho local search? *Khi câu hỏi hỏi về bức tranh chung, không có khái niệm cụ thể để làm seed.*
6. Graph kiểu Zero khác graph entity ở điểm nào quan trọng nhất? *Zero rẻ vì không cần LLM, nhưng cạnh của nó chỉ nói "hai chunk giống nhau", không nói quan hệ là gì.*
7. Bạn đổi `EXTRACT_PROMPT`, chuyện gì xảy ra với cache? *Phải tăng `PROMPT_VERSION`, khi đó mọi chunk bị coi là chưa trích xuất và chạy lại với prompt mới.*

---

## Nguồn

- [Microsoft GraphRAG](https://github.com/microsoft/graphrag) và [bài giới thiệu GraphRAG 1.0](https://www.microsoft.com/en-us/research/blog/moving-to-graphrag-1-0-streamlining-ergonomics-for-developers-and-users/)
- [LazyGraphRAG](https://www.microsoft.com/en-us/research/blog/lazygraphrag/)
- [The evolution of GraphRAG (GraphRAG Zero)](https://www.microsoft.com/en-us/research/story/the-evolution-of-graphrag-advancing-systems-and-evaluation-together/)
- [LightRAG](https://github.com/hkuds/lightrag)
- [When to use Graphs in RAG (GraphRAG-Bench)](https://arxiv.org/pdf/2506.05690)
