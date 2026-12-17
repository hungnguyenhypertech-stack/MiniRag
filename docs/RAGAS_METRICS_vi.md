# Học các metric của Ragas

File này giải thích từng metric của Ragas 0.4.4: nó đo gì, tính ra sao, cần dữ liệu gì, và khi nào nên dùng trong MiniRag. Plan cài đặt nằm ở [EVAL_PLAN_vi.md](EVAL_PLAN_vi.md).

Ví dụ xuyên suốt cả file là câu thứ hai trong `golden_set_vi.json`:

> **Câu hỏi:** Phân kỳ KL có đối xứng không?
> **Đáp án mẫu (reference):** Không. D_KL(p‖q) ≠ D_KL(q‖p); mỗi chiều phạt một kiểu sai lệch khác nhau.

Giả sử pipeline retrieve được 4 chunk và trả lời như sau:

| Hạng | Chunk (rút gọn) | Có liên quan? |
|---|---|---|
| 1 | "... D_KL(p‖q) ≠ D_KL(q‖p), nên KL không phải là khoảng cách thật ..." | Có |
| 2 | "Phần 2. Câu hỏi trắc nghiệm: Câu 1. Entropy của phân phối đều ..." | Không |
| 3 | "... KL luôn ≥ 0, bằng 0 khi và chỉ khi p = q ..." | Có một phần |
| 4 | "Cross-entropy H(p, q) = H(p) + D_KL(p‖q) ..." | Không |

> **Câu trả lời:** Không. Phân kỳ KL không đối xứng, vì D_KL(p‖q) ≠ D_KL(q‖p) [1]. KL luôn không âm [3]. KL được Kullback và Leibler đưa ra năm 1951.

Câu cuối không có trong chunk nào. Đây là chỗ để xem từng metric phản ứng ra sao.

---

## 1. Bốn loại dữ liệu mà metric dùng

Ragas 0.4 gọi tên các trường như sau. Mỗi metric cần một vài trường trong số này:

| Trường của Ragas | Nghĩa | Trong MiniRag |
|---|---|---|
| `user_input` | Câu hỏi | `question` |
| `response` | Câu trả lời của pipeline | `answer` (do gemma4 sinh) |
| `retrieved_contexts` | Danh sách chunk đã retrieve | các chunk top k |
| `reference` | Đáp án mẫu (một chuỗi) | `reference_answer` |
| `reference_contexts` | Đoạn văn đúng cần tìm | `evidence` |

Nhìn cột thứ ba sẽ thấy golden set của MiniRag đã có đủ mọi trường. Đây là lợi thế: dùng được gần như mọi metric.

---

## 2. Bản đồ tổng quát

Một hệ RAG có hai nửa: phần **tìm** (retriever, reranker) và phần **viết** (generator). Metric nào cũng chấm một trong hai nửa, hoặc chấm cả hệ.

| Nhóm | Metric | Câu hỏi mà metric trả lời | Cần LLM | Cần reference |
|---|---|---|---|---|
| Chấm phần tìm | Context Precision | Chunk đúng có đứng đầu không? | Có (có bản không cần) | Có |
| | Context Recall | Chunk tìm được có đủ ý để trả lời không? | Có (có bản không cần) | Có |
| | Context Entity Recall | Chunk có chứa đủ các thực thể quan trọng không? | Có | Có |
| | Context Relevance | Chunk có liên quan đến câu hỏi không? | Có | Không |
| Chấm phần viết | Faithfulness | Câu trả lời có bám vào chunk không? | Có | Không |
| | Response Groundedness | Giống trên, chấm nhanh hơn | Có | Không |
| | Response Relevancy | Câu trả lời có đúng trọng tâm câu hỏi không? | Có + embedding | Không |
| | Noise Sensitivity | Chunk nhiễu có làm câu trả lời sai không? | Có | Có |
| Chấm cả hệ | Factual Correctness | Các ý trong câu trả lời có khớp đáp án mẫu không? | Có | Có |
| | Answer Accuracy | Câu trả lời có đúng so với đáp án mẫu không? (chấm nhanh) | Có | Có |
| | Answer Correctness | Factual correctness trộn với độ giống ngữ nghĩa | Có + embedding | Có |
| | Semantic Similarity | Câu trả lời có nghĩa gần đáp án mẫu không? | Chỉ embedding | Có |
| Không dùng LLM | BLEU, ROUGE, chrF, Exact Match, String Presence | Chữ có trùng không? | Không | Có |

Phần lớn metric dùng LLM theo cùng một mẫu: **tách văn bản thành từng claim, rồi hỏi LLM về từng claim, rồi đếm**. Hiểu mẫu này thì hiểu được gần hết Ragas.

---

## 3. Metric chấm phần tìm

### 3.1 Context Precision

**Đo gì.** Context precision hiểu đơn giản là: các chunk liên quan có được xếp **lên đầu** không. Nó nhạy với thứ hạng, nên là metric chính để chấm reranker.

**Cách tính.** Với mỗi chunk ở hạng k, LLM đánh dấu v_k = 1 nếu chunk đó hữu ích để ra đáp án mẫu, ngược lại v_k = 0. Sau đó:

```
Precision@k  = số chunk liên quan trong top k / k
Context Precision@K = Σ (Precision@k × v_k) / (số chunk liên quan trong top K)
```

Chỉ những hạng có chunk liên quan mới được cộng vào.

**Ví dụ KL.** Giả sử LLM đánh dấu v = [1, 0, 1, 0].
- Hạng 1: Precision@1 = 1/1 = 1, v_1 = 1, cộng 1.
- Hạng 3: Precision@3 = 2/3 ≈ 0,67, v_3 = 1, cộng 0,67.
- Điểm = (1 + 0,67) / 2 ≈ **0,83**.

Nếu reranker đẩy chunk trắc nghiệm lên hạng 1 thì v = [0, 1, 1, 0], điểm = (1/2 + 2/3) / 2 ≈ **0,58**. Cùng các chunk đó, chỉ đổi thứ tự mà điểm giảm rõ.

**Các biến thể.**
- `ContextPrecision` (collections API, nên dùng): so từng chunk với `reference`.
- Bản không cần reference: so chunk với `response`. Dùng khi chưa có đáp án mẫu, nhưng nếu câu trả lời sai thì điểm cũng sai theo.
- `NonLLMContextPrecisionWithReference`: không gọi LLM, so chuỗi giữa chunk và `reference_contexts` bằng độ giống ký tự (cần `rapidfuzz`).
- `IDBasedContextPrecision`: so id của chunk với id chuẩn.

**Liên hệ với MiniRag.** MRR trên trang 03 và 04 cũng đo "chunk đúng đứng hạng mấy", nhưng chỉ nhìn chunk đúng **đầu tiên** và cần chuỗi `evidence` khớp nguyên văn. Context precision nhìn **mọi** chunk liên quan và để LLM quyết định thế nào là liên quan.

**Khi nào dùng.** So sánh có rerank và không rerank (trang 04), hoặc so các reranker ở cấp 3.2.

### 3.2 Context Recall

**Đo gì.** Context recall trả lời câu hỏi: các chunk tìm được có chứa **đủ thông tin** để viết ra đáp án mẫu không. Thiếu chunk nào quan trọng thì điểm giảm.

**Cách tính.** LLM tách `reference` thành các claim, rồi với mỗi claim hỏi: có thể suy ra claim này từ các chunk không?

```
Context Recall = số claim của reference tìm được căn cứ trong chunk / tổng số claim của reference
```

**Ví dụ KL.** Đáp án mẫu có 3 claim:
1. "KL không đối xứng." Có căn cứ ở chunk 1.
2. "D_KL(p‖q) ≠ D_KL(q‖p)." Có căn cứ ở chunk 1.
3. "Mỗi chiều phạt một kiểu sai lệch khác nhau." Không chunk nào nói.

Điểm = 2/3 ≈ **0,67**.

**Biến thể không cần LLM.** `NonLLMContextRecall` so `retrieved_contexts` với `reference_contexts` bằng độ giống chuỗi. MiniRag có sẵn `evidence`, nên dùng ngay được. Hàm `has_expected` ở trang 03 thật ra là một dạng recall không cần LLM rất đơn giản.

**Khi nào dùng.** So embedding model (cấp 3.1), so chunk size, so k. Điểm thấp nghĩa là phần tìm bỏ sót, generator giỏi đến đâu cũng không cứu được.

### 3.3 Context Entity Recall

**Đo gì.** Giống context recall nhưng đếm **thực thể** (tên, con số, ký hiệu) thay cho claim.

**Cách tính.** LLM liệt kê thực thể trong `reference` và trong các chunk:

```
Context Entity Recall = |thực thể trong reference ∩ thực thể trong chunk| / |thực thể trong reference|
```

**Khi nào dùng.** Rất hợp với nhóm câu `exact_term` của MiniRag (`Beta(2, 2)`, `P(10, 3)`, `n ≥ 30`), nơi chỉ cần thiếu một ký hiệu là câu trả lời sai. Ít có ý nghĩa với câu hỏi giải thích dài.

### 3.4 Context Relevance

**Đo gì.** Các chunk có liên quan đến **câu hỏi** không. Không cần đáp án mẫu.

**Cách tính.** Đây là metric từ nhóm NVIDIA. LLM chấm hai lần độc lập (hai prompt khác nhau), mỗi lần cho 0, 1 hoặc 2 điểm. Lấy trung bình rồi đổi về khoảng 0 đến 1. Chấm hai lần giúp giảm độ lệch của một prompt.

**Khác Context Precision ở đâu.** Context relevance không quan tâm thứ hạng, và không cần `reference`. Nó trả lời "trong mớ chunk này có bao nhiêu rác", chứ không trả lời "chunk tốt có đứng đầu không".

**Khi nào dùng.** Khi chưa có đáp án mẫu (ví dụ câu hỏi thật của người dùng trong log), hoặc để chọn k: tăng k mà context relevance giảm mạnh tức là đang kéo thêm nhiễu.

---

## 4. Metric chấm phần viết

### 4.1 Faithfulness

**Đo gì.** Faithfulness hiểu đơn giản là: câu trả lời có nói gì **ngoài** những gì chunk viết không. Đây là metric chống bịa (hallucination) quan trọng nhất.

**Cách tính.** Hai bước:
1. LLM tách `response` thành các claim đứng độc lập.
2. Với mỗi claim, LLM xét xem có suy ra được từ `retrieved_contexts` không.

```
Faithfulness = số claim có căn cứ trong chunk / tổng số claim trong câu trả lời
```

**Ví dụ KL.** Câu trả lời có 4 claim:
1. "KL không đối xứng." Có căn cứ.
2. "D_KL(p‖q) ≠ D_KL(q‖p)." Có căn cứ.
3. "KL luôn không âm." Có căn cứ ở chunk 3.
4. "KL được đưa ra năm 1951." Không có trong chunk nào.

Điểm = 3/4 = **0,75**. Lưu ý: claim 4 có thể **đúng ngoài đời**, nhưng vẫn bị trừ điểm. Faithfulness không đo đúng sai, nó đo "có bám vào tài liệu không".

**So với trang 06.** Judge hiện tại sẽ chấm câu này "partial" (0,5). Faithfulness cho 0,75 vì biết chính xác 1 trên 4 claim sai.

**Biến thể.** `FaithfulnesswithHHEM` dùng model phân loại HHEM của Vectara thay cho LLM ở bước 2. Model đó chủ yếu được huấn luyện trên tiếng Anh, nên không hợp với dữ liệu tiếng Việt của MiniRag.

**Khi nào dùng.** Luôn luôn, mỗi khi đổi prompt, đổi model trả lời, hay đổi số chunk đưa vào prompt.

### 4.2 Response Groundedness

**Đo gì.** Cùng câu hỏi với faithfulness: câu trả lời có dựa trên chunk không.

**Cách tính.** Nhóm NVIDIA. Không tách claim, mà LLM chấm cả câu trả lời 0, 1 hoặc 2, làm hai lần, lấy trung bình rồi đổi về 0 đến 1.

**Khi nào dùng.** Khi faithfulness chạy quá chậm trên CPU. Ít lần gọi LLM hơn nhiều, nhưng điểm thô hơn và không chỉ ra được claim nào sai.

### 4.3 Response Relevancy (trong code tên là `AnswerRelevancy`)

**Đo gì.** Câu trả lời có **đúng trọng tâm** câu hỏi không. Câu trả lời lan man, né tránh, hoặc trả lời một câu hỏi khác sẽ bị điểm thấp.

**Cách tính.** Đây là metric lạ nhất, vì nó đi ngược:
1. LLM đọc **câu trả lời** và đoán xem câu hỏi gốc là gì. Làm N lần (mặc định 3).
2. Embed câu hỏi thật và N câu hỏi đoán được.
3. Điểm là trung bình cosine similarity giữa câu hỏi thật và từng câu đoán.

```
Response Relevancy = (1/N) × Σ cos(embedding câu hỏi thật, embedding câu hỏi đoán thứ i)
```

LLM còn đánh dấu câu trả lời có kiểu "nói nước đôi" không (ví dụ "Tôi không chắc"). Nếu có thì điểm bằng 0.

**Ví dụ KL.** Từ câu trả lời, LLM có thể đoán "KL divergence có đối xứng không?", "Tính chất của phân kỳ KL là gì?". Câu đầu rất gần câu thật, câu sau rộng hơn vì câu trả lời có thêm ý "không âm" và "năm 1951". Ý thừa làm điểm giảm nhẹ.

**Cần để ý.**
- Metric này **không đo đúng sai**. Trả lời "Có, KL đối xứng" vẫn có thể được điểm cao vì đúng trọng tâm.
- Câu từ chối ("Tài liệu không có thông tin này") bị tính là nói nước đôi nên được 0. Với câu không có đáp án, điểm 0 lại là hành vi đúng. Phải lọc riêng nhóm câu này.
- Với MiniRag: LLM có thể đoán câu hỏi bằng tiếng Anh trong khi câu hỏi thật bằng tiếng Việt. e5 đa ngôn ngữ vẫn so được, nhưng điểm sẽ thấp hơn bình thường. Thêm tiền tố `"query: "` cho cả hai phía như trong plan.

**Khi nào dùng.** Khi sửa prompt sinh câu trả lời và muốn biết câu trả lời có lan man hơn không.

### 4.4 Noise Sensitivity

**Đo gì.** Khi trong chunk có **nhiễu**, model có bị kéo theo mà nói sai không. Điểm **càng thấp càng tốt**.

**Cách tính.** LLM tách `response` thành claim, rồi kiểm tra từng claim: có đúng so với `reference` không, và nó đến từ chunk liên quan hay chunk không liên quan.

```
Noise Sensitivity = số claim sai / tổng số claim
```

Có hai chế độ: `relevant` (đếm claim sai đến từ chunk liên quan) và `irrelevant` (đếm claim sai đến từ chunk không liên quan).

**Ví dụ KL.** Nếu câu trả lời lấy nhầm công thức cross-entropy ở chunk 4 rồi nói "D_KL bằng H(p, q)" thì đó là một claim sai do chunk nhiễu.

**Khi nào dùng.** Khi tăng k (đưa nhiều chunk hơn vào prompt), hoặc khi thử MMR ở cấp 4.3. Nếu noise sensitivity tăng thì model đang bị nhiễu làm rối.

---

## 5. Metric chấm cả hệ (so với đáp án mẫu)

### 5.1 Factual Correctness

**Đo gì.** Các ý trong câu trả lời có **khớp** các ý trong đáp án mẫu không.

**Cách tính.** Tách cả `response` và `reference` thành claim, rồi đếm:
- TP: claim trong câu trả lời có trong đáp án mẫu.
- FP: claim trong câu trả lời không có trong đáp án mẫu.
- FN: claim trong đáp án mẫu mà câu trả lời bỏ sót.

```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 × Precision × Recall / (Precision + Recall)
```

Có tham số `mode` (precision, recall, f1) và hai tham số điều chỉnh độ chi tiết khi tách claim (`atomicity`, `coverage`).

**Ví dụ KL.** Câu trả lời: 4 claim, khớp 2 ("không đối xứng", "D_KL(p‖q) ≠ D_KL(q‖p)"). Đáp án mẫu: 3 claim. TP = 2, FP = 2, FN = 1. Precision = 0,5, Recall ≈ 0,67, F1 ≈ **0,57**.

Để ý: claim "KL không âm" đúng và có trong tài liệu, nhưng vẫn là FP vì đáp án mẫu không nhắc tới. Đáp án mẫu càng ngắn thì precision càng dễ bị phạt oan. Với MiniRag, `mode="recall"` thường công bằng hơn.

**Khi nào dùng.** Thay cho `relevance` của trang 06 khi cần điểm chi tiết hơn.

### 5.2 Answer Accuracy

**Đo gì.** Câu trả lời có đúng so với đáp án mẫu không, chấm nhanh.

**Cách tính.** Nhóm NVIDIA. Hai lần chấm, lần hai đổi vai trò của câu trả lời và đáp án mẫu để giảm thiên lệch, mỗi lần cho 0, 2 hoặc 4 điểm. Lấy trung bình rồi đổi về 0 đến 1.

**Khi nào dùng.** Khi factual correctness quá chậm. Đây gần giống judge `relevance` của trang 06, nhưng có chấm hai lần.

### 5.3 Answer Correctness

**Cách tính.** Trộn hai điểm, mặc định trọng số 0,75 và 0,25:

```
Answer Correctness = 0,75 × F1 của factual correctness + 0,25 × Semantic Similarity
```

**Khi nào dùng.** Khi muốn một con số duy nhất cho "câu trả lời đúng tới đâu". Nhưng một con số trộn thì khó biết điểm giảm vì đâu, nên lúc học nên xem hai thành phần riêng.

### 5.4 Semantic Similarity

**Cách tính.** Cosine similarity giữa embedding của `response` và `reference`. Không gọi LLM.

**Cần để ý.** "KL đối xứng" và "KL không đối xứng" có embedding rất gần nhau. Semantic similarity không bắt được lỗi phủ định hay sai số. Chỉ dùng làm tín hiệu phụ.

---

## 6. Metric không dùng LLM

| Metric | Cách tính | Dùng trong MiniRag khi nào |
|---|---|---|
| Exact Match | 1 nếu câu trả lời trùng hoàn toàn đáp án mẫu | Gần như không dùng, câu trả lời RAG luôn dài hơn |
| String Presence | 1 nếu câu trả lời chứa một chuỗi cho trước | Rất hợp cho `exact_term`: câu trả lời có chứa `n ≥ 30` không? |
| BLEU, ROUGE, chrF | Đếm n-gram trùng giữa câu trả lời và đáp án mẫu | Tham khảo. chrF đếm theo ký tự nên chịu được dấu tiếng Việt tốt hơn BLEU |
| Non-LLM String Similarity | Khoảng cách chuỗi (Levenshtein và các loại khác) | So chunk với `evidence` khi `evidence` không khớp nguyên văn |

Ưu điểm chung: chạy trong vài mili giây, không cần judge, kết quả không đổi giữa các lần chạy. Nhược điểm: không hiểu nghĩa.

---

## 7. Metric cho agent (trang 07)

Ragas có thêm `ToolCallAccuracy`, `ToolCallF1`, `AgentGoalAccuracy` và `TopicAdherence`. Trang 07 của MiniRag không dùng tool calling (mỗi node là một prompt JSON), nên hai metric về tool call không áp dụng thẳng được. `AgentGoalAccuracy` (agent có đạt mục tiêu của người dùng không) có thể dùng nếu sau này chấm cả trace của graph. Để sau cấp 6.

---

## 8. Ragas và DeepEval: cùng tên, khác cách tính

Hai framework có những metric tên gần giống nhau nhưng tính khác nhau. Đây là điều dễ nhầm nhất khi so điểm.

| Ragas | DeepEval | Khác nhau ở đâu |
|---|---|---|
| Faithfulness | `FaithfulnessMetric` | Ragas: claim phải **có căn cứ** trong chunk mới được tính. DeepEval: claim chỉ bị trừ khi **mâu thuẫn** với chunk; claim không nhắc tới trong chunk vẫn được tính là ổn. Với ví dụ KL, claim "năm 1951" làm Ragas cho 0,75 nhưng DeepEval có thể cho 1,0 |
| Response Relevancy | `AnswerRelevancyMetric` | Ragas: đoán ngược câu hỏi rồi dùng embedding. DeepEval: tách câu trả lời thành statement rồi hỏi LLM từng statement có liên quan không, không dùng embedding |
| Context Precision | `ContextualPrecisionMetric` | Cùng ý tưởng precision cộng dồn có trọng số, cả hai đều cần đáp án mẫu |
| Context Recall | `ContextualRecallMetric` | Cùng ý tưởng: câu nào trong đáp án mẫu tìm được căn cứ trong chunk |
| Context Relevance | `ContextualRelevancyMetric` | Ragas: chấm cả cụm chunk 0 đến 2, hai lần. DeepEval: tách chunk thành statement, đếm tỉ lệ statement liên quan |
| Factual Correctness, Answer Accuracy | `GEval` tự viết tiêu chí | DeepEval không có sẵn metric "đúng so với đáp án mẫu" cho RAG, phải tự mô tả bằng `GEval` |

Bài học: **đừng so điểm Ragas và DeepEval với nhau như cùng một thang đo**. Chỉ so cùng một metric của cùng một framework, giữa hai cấu hình khác nhau.

---

## 9. Chọn metric nào cho MiniRag

Đề xuất bộ tối thiểu, theo thứ tự ưu tiên:

| Muốn biết | Metric | Lý do |
|---|---|---|
| Retriever có tìm đúng không | hit@k, MRR (đã có) + Context Recall | Hai số đầu nhanh, không tốn LLM. Context recall bắt được trường hợp chunk đúng nhưng thiếu ý |
| Reranker có xếp đúng không | Context Precision | Nhạy với thứ hạng |
| Model có bịa không | Faithfulness | Metric quan trọng nhất của RAG |
| Câu trả lời có đúng không | Factual Correctness (`mode="recall"`) | Chi tiết hơn judge 3 mức của trang 06 |
| Câu không có đáp án | Tỉ lệ từ chối đúng (đã có `is_refusal`) | Không cần LLM |
| Nhóm `exact_term` | String Presence, Context Entity Recall | Bắt lỗi thiếu ký hiệu, con số |

Để sau: Noise Sensitivity (khi làm cấp 4), Response Relevancy (khi sửa prompt), metric agent (cấp 6).

**Mẹo chạy trên CPU.** Mỗi metric dựa trên claim gọi LLM ít nhất hai lần cho mỗi câu, cộng thêm một lần cho mỗi claim với một số metric. Khi học, chạy 4 câu trước để xem thời gian, rồi mới chạy cả bộ. Lưu kết quả ra file để không phải chấm lại.

---

## 10. Đoạn code tối thiểu để thử

Chạy một metric trên ví dụ KL, judge là gemma4 qua Ollama. **(kiểm tra khi cài)** vì API 0.4 còn đang đổi.

```python
import asyncio
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness, ContextRecall

client = AsyncOpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
llm = llm_factory("gemma4", provider="openai", client=client)

question = "Phân kỳ KL có đối xứng không?"
reference = "Không. D_KL(p‖q) ≠ D_KL(q‖p); mỗi chiều phạt một kiểu sai lệch khác nhau."
contexts = ["... D_KL(p‖q) ≠ D_KL(q‖p), nên KL không phải là khoảng cách thật ...",
            "Phần 2. Câu hỏi trắc nghiệm: Câu 1. Entropy của phân phối đều ...",
            "... KL luôn ≥ 0, bằng 0 khi và chỉ khi p = q ...",
            "Cross-entropy H(p, q) = H(p) + D_KL(p‖q) ..."]
answer = ("Không. Phân kỳ KL không đối xứng, vì D_KL(p‖q) ≠ D_KL(q‖p) [1]. "
          "KL luôn không âm [3]. KL được Kullback và Leibler đưa ra năm 1951.")

async def main():
    f = await Faithfulness(llm=llm).ascore(
        user_input=question, response=answer, retrieved_contexts=contexts)
    r = await ContextRecall(llm=llm).ascore(
        user_input=question, retrieved_contexts=contexts, reference=reference)
    print("faithfulness:", f.value, f.reason)
    print("context recall:", r.value, r.reason)

asyncio.run(main())
```

Kết quả mong đợi gần với ví dụ trong file: faithfulness khoảng 0,75, context recall khoảng 0,67. Nếu gemma4 cho số khác xa, đọc `reason` để xem nó tách claim thế nào. Đó cũng là một bài học về judge.

---

## Nguồn

- [ragas trên PyPI](https://pypi.org/project/ragas/)
- [Danh sách metric của Ragas](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/)
- [Ragas: Context Precision](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/context_precision/)
- [Ragas: chuyển từ v0.3 sang v0.4](https://docs.ragas.io/en/latest/howtos/migrations/migrate_from_v03_to_v04/)
- [Ragas: LLM adapters](https://docs.ragas.io/en/latest/howtos/llm-adapters/)
- [DeepEval: hướng dẫn đánh giá RAG](https://deepeval.com/docs/guides-rag-evaluation)
