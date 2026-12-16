# Cách build golden set cho RAG

File này trả lời hai câu hỏi của Hưng: build golden set có giống xây một bộ test case không, và các bạn tester có lợi thế không. Phần sau là quy trình build, các công cụ sinh dữ liệu tự động (Ragas, DeepEval), lỗi hay gặp, và cách áp dụng vào MiniRag. File chỉ là tài liệu học, không sửa dòng code nào.

Nguồn tra ngày 16/12/2026, danh sách đầy đủ ở mục 9. Các file liên quan: [EVAL_PLAN_vi.md](EVAL_PLAN_vi.md) (DeepEval), [RAGAS_METRICS_vi.md](RAGAS_METRICS_vi.md), [UPGRADE_PLAN_vi.md](UPGRADE_PLAN_vi.md) mục 2.1.

---

## 0. Trả lời ngắn

**Có giống bộ test case không?** Giống khoảng 70%. Golden set cũng là một bộ "đầu vào + kết quả mong đợi" được thiết kế để phủ các trường hợp quan trọng, chạy lại sau mỗi lần sửa code, và lớn dần từ các lỗi thật. Phần khác nằm ở ba chỗ:

1. **Không có một đáp án duy nhất.** Một câu hỏi có nhiều cách trả lời đúng, nên không thể `assert output == expected`. Phải chấm theo ý (claim) bằng người hoặc LLM judge, và chính judge cũng phải được kiểm tra.
2. **Kết quả là xác suất.** Chạy lại cùng một câu có thể ra câu trả lời khác. Một lần fail chưa chắc là bug, nên phải đọc điểm theo tỉ lệ và khoảng tin cậy, không đọc từng câu như pass/fail cứng.
3. **Gắn chặt với tài liệu.** Mỗi câu có `evidence` trích từ corpus. Tài liệu đổi thì câu hỏi có thể hết đúng. Test case thường gắn với spec, còn golden set gắn với dữ liệu.

**Tester có lợi thế không?** Có, và khá rõ. Tư duy coverage, phân lớp tương đương, giá trị biên, negative test, regression suite và quy trình review đều dùng lại được gần như nguyên vẹn. Nhưng tester **không thay được người hiểu nội dung (SME)**: ai quyết định đáp án đúng hay sai vẫn phải là người hiểu chuyên môn. Tester cũng cần học thêm ba thứ: chấm khi không có oracle cứng, thống kê cơ bản, và cách retrieval hoạt động. Chi tiết ở mục 3.

---

## 1. Golden set là gì

Golden set hiểu đơn giản là **bộ đề thi có đáp án** cho hệ thống RAG. Mỗi dòng là một câu hỏi, kèm đoạn tài liệu chứa đáp án và đáp án mẫu. Mình chạy pipeline trên bộ đề này để đo hai phần riêng:

- **Retrieval:** chunk chứa `evidence` có nằm trong top k không (hit@k, MRR, recall@k).
- **Generation:** câu trả lời có bám tài liệu không (faithfulness), có đúng ý đáp án mẫu không (answer correctness), có biết từ chối khi tài liệu không có không.

Bài viết của Microsoft Data Science nhấn mạnh trường nguồn: *"source reference is strongly recommended because it enables retrieval metrics"*. Không có `evidence` thì chỉ chấm được câu trả lời cuối, không biết lỗi nằm ở bước tìm hay bước viết.

### 1.1 Các trường của một mẫu

| Trường trong MiniRag | Ragas 0.4 (`SingleTurnSample`) | DeepEval (`Golden`) | Bắt buộc? |
|---|---|---|---|
| `question` | `user_input` | `input` | Có |
| `reference_answer` | `reference` | `expected_output` | Có (trừ câu chào hỏi) |
| `evidence` | `reference_contexts` | `context` | Có với câu có đáp án |
| `category` | (metadata) | `additional_metadata` | Nên có |
| `why` | không có | không có | Nên có, rất hữu ích khi debug |

Nên thêm các trường quản lý mà hai framework không có: `id`, `lang`, `source` (file chứa evidence), `origin` (viết tay, sinh tự động, từ log), `status` (draft, reviewed, retired).

### 1.2 Golden, silver, và "demo set"

- **Golden:** người hiểu nội dung đã duyệt từng câu.
- **Silver:** do LLM sinh ra, chưa duyệt hoặc mới duyệt sơ. Microsoft gọi bước chuyển từ silver sang golden là "silver to gold review".
- **Demo set:** câu được *chọn* để minh hoạ một kỹ thuật. Đây là điểm quan trọng với MiniRag: các file `golden_set_hybrid_vi.json`, `golden_set_rerank_vi.json`... hiện có đều là demo set. Câu được chọn vì nó cho thấy BM25 thắng hoặc rerank làm hại, nên phân bố bị lệch có chủ đích. Dùng chúng để đo "hệ thống tốt bao nhiêu" sẽ cho số không đại diện. Bộ chung 60 câu ở mục 7 phải được xây theo hướng khác.

---

## 2. So sánh với bộ test case

| Khía cạnh | Test case phần mềm | Golden set RAG |
|---|---|---|
| Đầu vào | Input cố định | Câu hỏi, có thể nhiều biến thể cách hỏi |
| Kết quả mong đợi | Output chính xác | Đáp án mẫu + đoạn evidence; nhiều câu trả lời khác nhau đều có thể đúng |
| Oracle (cách quyết định pass) | `assert` so sánh | Người chấm hoặc LLM judge chấm theo ý; judge cũng cần được kiểm định |
| Tính lặp lại | Chạy lại ra y hệt | Chạy lại có thể khác, cần chạy 2 lần trở lên để biết độ nhiễu |
| Đọc kết quả | Từng case pass/fail | Tỉ lệ trên cả bộ và theo nhóm, kèm khoảng tin cậy |
| Phụ thuộc | Spec, code | Corpus, chunking, model; đổi tài liệu là phải rà lại |
| Coverage đo bằng | Requirement, code path | Tài liệu × loại câu hỏi × cách hỏi |
| Nguồn case mới | Bug report | Câu trả lời sai thật, log người dùng |
| Rủi ro riêng | Flaky test | Overfit vào bộ đề, câu hỏi chép chữ từ tài liệu, judge thiên vị |

Bài "Demystifying evals for AI agents" của Anthropic dùng đúng từ vựng của tester: tách **capability eval** (bộ khó, điểm thấp lúc đầu, là "a hill to climb") và **regression eval** (điểm gần 100%, để bắt lùi). Khi một capability eval đạt điểm cao ổn định thì nó "graduate" thành regression suite. Bài này cũng khuyên lấy case từ bug tracker và hàng đợi support, xếp ưu tiên theo mức ảnh hưởng tới người dùng. Đây chính là cách tester làm việc với regression.

---

## 3. Tester có lợi thế ở đâu

### 3.1 Kỹ thuật test dùng lại được

| Kỹ thuật quen thuộc | Áp dụng vào golden set | Ví dụ trong MiniRag |
|---|---|---|
| Equivalence partitioning | Chia câu hỏi thành các lớp (category), mỗi lớp đủ số câu | `exact_term`, `cross_lingual`, `multi_hop`, `not_in_docs` |
| Boundary value | Câu ở ranh giới: gần chủ đề nhưng không có đáp án, câu chỉ một ký hiệu, câu cực dài nhiều ý | "Beta(2, 2)", "P(10, 3)", nhóm "Gần chủ đề nhưng không có đáp án" ở trang 05 |
| Negative test | Câu không có trong tài liệu, câu lạc đề, câu chứa prompt injection | "Giá vé máy bay từ Hà Nội vào Sài Gòn...", `data/_test/injection.html` |
| Pairwise / decision table | Kết hợp nhiều chiều: bài học × loại câu × cách hỏi, không cần phủ hết tổ hợp | Mục 4 bước 1 |
| Traceability matrix | Ma trận tài liệu × loại câu hỏi, ô trống là chỗ chưa test | 20 bài × 7 loại câu |
| Regression suite | Mỗi lỗi thật thành một câu mới, giữ lại mãi | Câu agent viết lại sai ở trang 07 |
| Exploratory testing | Error analysis: đọc trace, ghi lỗi tự do, rồi mới gom thành nhóm | Đọc log `logs/` của trang 08 |
| Review, inspection | Người viết khác người duyệt, có checklist | Mục 8 |
| Test data versioning | Đánh version golden set, ghi lại corpus nào đi với bộ nào | `golden_set_all_vi.v1.json` |
| Metamorphic testing | Đổi cách hỏi mà nghĩa giữ nguyên thì kết quả phải giữ nguyên | Có dấu và không dấu, tiếng Việt và tiếng Anh |

Hai ý cuối đáng nói thêm:

- **Error analysis = exploratory testing.** Hamel Husain gọi error analysis là *"the most important activity in evals"*: đọc ít nhất 30 trace từ khoảng 100 trace đa dạng, ghi chú lỗi tự do, rồi mới gom nhóm. Ông cũng khuyên **không viết rubric trước khi đọc dữ liệu**. Tester làm exploratory sẽ thấy quen.
- **Metamorphic testing** giải quyết đúng chỗ khó nhất là "không có oracle". Ví dụ MetaRAG (arXiv 2509.09360) tách câu trả lời thành các ý nhỏ, tạo biến thể đồng nghĩa và trái nghĩa, rồi kiểm tra với chính context đã retrieve, không cần đáp án mẫu.

Bài "What does an AI QA actually do?" trên dev.to liệt kê các kỹ năng chuyển được: regression suite từ lỗi đã biết, ưu tiên theo rủi ro, tư duy coverage, automation bằng Python, phân tích nguyên nhân gốc.

### 3.2 Chỗ tester cần học thêm

1. **Chấm khi không có oracle cứng.** *"You write evaluation criteria, not assertions"* (bài dev.to ở trên). Phải viết tiêu chí rõ đến mức *"two domain experts would independently reach the same pass/fail verdict"* (Anthropic). Nên chấm nhị phân pass/fail thay vì thang 1 đến 5: cả Hamel Husain và Eugene Yan đều nói thang điểm khó hiệu chỉnh, người và LLM đều chấm lệch.
2. **Thống kê cơ bản.** Với 14 câu, điểm dao động rất lớn (mục 4.6). Cần biết khoảng tin cậy, chạy lặp, so sánh theo cặp.
3. **Hiểu retrieval.** Biết chunk, top k, BM25 khác vector ra sao thì mới đặt được câu biên đúng chỗ. Ví dụ câu chỉ có ký hiệu thì BM25 thắng, câu gõ không dấu thì vector thắng.
4. **Kiểm định chính judge.** LLM judge là một "test oracle" tự động, nên nó cũng cần test: gán nhãn tay một phần, đo độ khớp (Cohen's kappa). Eugene Yan xem kappa 0,4 đến 0,6 là khá, trên 0,7 là rất tốt, và lưu ý giữa người với người kappa thường chỉ 0,2 đến 0,3.
5. **Phân bố giống thật.** Test case thường ưu tiên phủ hết. Golden set cần cả hai: phủ các loại lỗi, và có một phần phản ánh câu hỏi người dùng thật. Hamel nhắc: dữ liệu tổng hợp *"cannot tell you how common a failure is in production"*.

### 3.3 Chia vai

| Vai | Làm gì | Ghi chú |
|---|---|---|
| SME (người hiểu nội dung) | Quyết định đáp án đúng, duyệt từng câu | Hamel khuyên một người làm "benevolent dictator" cho dự án nhỏ |
| Tester / QA | Thiết kế ma trận coverage, câu biên, negative case, quy trình review, regression | Lợi thế lớn nhất nằm ở đây |
| AI engineer | Pipeline, metric, generator tự động, judge | Viết script kiểm tra tự động |

Hamel cũng nói người không chuyên vẫn tìm được lỗi có ích, như hội thoại gãy hay không hỏi lại khi câu mơ hồ, nhưng *"leave judgments that require specialized knowledge to the expert"*. Với MiniRag, Hưng đóng cả ba vai.

Số liệu thực tế về chi phí của SME: trong bài của Microsoft, chuyên gia mất 8 đến 10 ngày cho 10 cặp hỏi đáp, và khoảng hai tuần cho 90 cặp. Một chuyên gia tài chính duyệt 100 cặp do AI sinh: 66 đạt ngay, 7 tạm chấp nhận, 27 không đạt. Lỗi hay gặp là đáp án thiếu con số cụ thể hoặc thiếu lý do.

---

## 4. Quy trình build golden set

### Bước 1. Chọn các chiều (dimension) cần phủ

Hamel Husain khuyên đừng bảo LLM "viết 50 câu hỏi test". Hãy chọn vài **dimension** dựa trên giả thuyết lỗi, viết tay khoảng 20 **tuple** (mỗi tuple chọn một giá trị cho mỗi chiều), rồi mới đổi tuple thành câu hỏi bằng một bước riêng. Tách hai bước giúp câu hỏi đỡ lặp cách diễn đạt.

Với MiniRag, ba chiều hợp lý:

| Dimension | Giá trị |
|---|---|
| Nguồn | 20 bài trong 4 chương (ma trận, giải tích, thống kê, xác suất) |
| Loại câu | fact_single, summary, reasoning, multi_hop, not_in_docs, ... (mục 4.2) |
| Cách hỏi | Tiếng Việt chuẩn, không dấu, tiếng Anh, chỉ từ khoá, câu dài nhiều ý |

Ví dụ tuple: (`05-probability/02-probability-concepts`, `reasoning`, `không dấu`) → "benh 1% dan so, xet nghiem duong tinh thi xac suat mac benh that su la bao nhieu".

### Bước 2. Chọn phân loại câu hỏi

Bài "Know Your RAG" (IBM, COLING 2025) chia theo kiểu đáp án mà context cung cấp:

| Nhãn | Nghĩa |
|---|---|
| `fact_single` | Đáp án là một ý, nói thẳng trong tài liệu |
| `summary` | Đáp án gồm nhiều ý, đều nói thẳng |
| `reasoning` | Tài liệu không nói thẳng, suy ra được bằng lập luận đơn giản |
| `unanswerable` | Không nói thẳng, cũng không suy ra được |

Phát hiện đáng nhớ nhất của bài này: sinh câu hỏi bằng một prompt đơn giản với Llama-3-70b thì **95% câu rơi vào `fact_single`**. Retrieval cũng chênh nhiều theo nhãn, câu `reasoning` thường có recall thấp nhất, và trọng số hybrid tốt nhất cho cả bộ có thể khác trọng số tốt nhất cho từng nhãn. Nghĩa là nếu không đặt quota theo loại, bộ đề sẽ toàn câu dễ và cho điểm đẹp giả.

Ragas thì chia theo hai trục: single-hop hay multi-hop, specific (hỏi sự kiện) hay abstract (hỏi diễn giải). MiniRag nên kết hợp: dùng nhãn của UPGRADE_PLAN cho mục đích chẩn đoán retrieval (`exact_term`, `cross_lingual`, `formula_table`, `injection`), thêm trục độ khó của Know Your RAG.

### Bước 3. Lấy câu hỏi từ ba nguồn

| Nguồn | Ưu | Nhược | Dùng khi |
|---|---|---|---|
| Log người dùng thật | Đúng phân bố thật | Cần có người dùng; phải lọc dữ liệu riêng tư | Khi app đã có người dùng |
| Viết tay theo tuple | Kiểm soát được, chất lượng cao | Chậm; dễ chép chữ từ tài liệu | Lõi của bộ đề |
| Sinh tự động (silver) | Nhanh, phủ rộng | Lệch về câu dễ, câu đơn điệu, cần duyệt | Gợi ý cho ô trống của ma trận |

Anthropic khuyên bắt đầu với **20 đến 50 câu lấy từ lỗi thật**, và đừng chờ: *"Evals get harder to build the longer you wait."*

### Bước 4. Gắn evidence nguyên văn

Mỗi câu có đáp án phải có ít nhất một đoạn `evidence` **chép nguyên văn** từ tài liệu, đủ ngắn để chắc chắn nằm gọn trong một chunk. Câu `multi_hop` có nhiều đoạn. Câu `not_in_docs` để trống, và phải kiểm tra rằng tài liệu thật sự không có (grep từ khoá, xem top 20 của retrieval).

Microsoft giải thích vì sao trường này quan trọng: có nguồn thì chia được lỗi làm ba loại: retrieval không tìm thấy nguồn, nguồn không đủ thông tin, hoặc LLM sai dù đã có đủ thông tin.

### Bước 5. Duyệt (silver → gold)

1. Kiểm tra tự động trước: evidence có trong corpus không, câu có trùng không, đủ quota mỗi nhóm chưa.
2. Cho LLM chấm sơ các câu sinh tự động (groundedness, độ rõ, tự đứng được không cần ngữ cảnh). Câu điểm thấp đưa người xem trước.
3. Người duyệt từng câu theo checklist ở mục 8. Người viết khác người duyệt nếu có thể.
4. Sửa hoặc bỏ. Lặp lại tới khi chất lượng đạt.

### Bước 6. Chọn cỡ bộ đề

Điểm trên golden set là một ước lượng, nên có sai số. Theo bài "Adding Error Bars to Evals" (Evan Miller, Anthropic), hãy coi mỗi câu hỏi như một mẫu rút từ "vũ trụ câu hỏi", và báo điểm kèm khoảng tin cậy 95% = trung bình ± 1,96 × SEM.

Với tỉ lệ đúng khoảng 80%, sai số 95% xấp xỉ như sau:

| Số câu | Sai số khoảng | Ý nghĩa |
|---|---|---|
| 14 (`golden_set_vi.json`) | ± 21 điểm | Một câu đổi kết quả là điểm nhảy 7 điểm |
| 60 (mục tiêu cấp 2.1) | ± 10 điểm | Đủ để thấy thay đổi lớn, chưa thấy được cải thiện vài điểm |
| 100 | ± 8 điểm | Mức Microsoft gợi ý làm mục tiêu |
| 200 | ± 5,5 điểm | Mức Eugene Yan dùng (200+ mẫu, 50 đến 100 mẫu fail) |
| 400 | ± 4 điểm | Muốn giảm sai số một nửa phải tăng gấp 4 số câu |

Hai mẹo giảm nhiễu mà không cần thêm câu, đều từ bài của Anthropic:

- **So sánh theo cặp.** Khi so hai cấu hình trên cùng bộ đề, tính hiệu điểm của từng câu rồi lấy trung bình hiệu. Cách này hẹp hơn nhiều so với lấy hai điểm tổng trừ nhau.
- **Clustered standard error.** Câu hỏi cùng một bài học thường đúng sai cùng nhau. Bài báo cho thấy sai số thật có thể lớn hơn 3 lần cách tính ngây thơ. Vì vậy nên rải câu đều qua 20 bài, đừng dồn 10 câu vào một bài.

Kết luận cho MiniRag: 60 câu đủ để học và bắt các thay đổi lớn. Muốn kết luận "cấu hình B tốt hơn A 3 điểm" thì phải lên vài trăm câu, hoặc dùng so sánh theo cặp.

### Bước 7. Chia tập, đánh version, bảo trì

- **Chia dev và holdout.** Dùng phần dev (khoảng 2/3) để sửa prompt, chỉnh tham số. Phần holdout chỉ chạy khi chốt. Nếu nhìn holdout mỗi ngày thì nó cũng thành dev, và điểm sẽ đẹp giả vì overfit.
- **Đánh version.** Ghi rõ bộ đề v1 đi với corpus nào. Thêm, sửa, bỏ câu là lên version.
- **Mọi lỗi thật thành câu mới.** Giống regression test.
- **Câu không lần nào đúng (pass 0%) sau nhiều lần chạy:** kiểm tra câu trước khi kiểm tra hệ thống. Anthropic: *"most often a signal of a broken task"*.
- **Bộ đề "bão hoà"** khi hệ thống đúng gần hết. Lúc đó chuyển nó sang regression và viết bộ capability mới khó hơn.

---

## 5. Sinh golden set tự động

### 5.1 Ragas: `TestsetGenerator`

Ragas đi qua ba tầng:

1. **Knowledge graph.** Cắt tài liệu thành các `Node`, chạy extractor (ví dụ `NERExtractor`, `KeyphraseExtractor`, có loại dùng LLM và loại dùng luật), rồi relationship builder nối các node chung thực thể (ví dụ `JaccardSimilarityBuilder`).
2. **Scenario.** Ghép node + độ dài câu (ngắn, vừa, dài) + kiểu hỏi (kiểu gõ tìm kiếm, kiểu chat) + persona.
3. **Sinh mẫu.** Mỗi `QuerySynthesizer` trả về `SingleTurnSample` có `user_input`, `reference_contexts`, `reference`.

Phân bố mặc định (`default_query_distribution`): `SingleHopSpecificQuerySynthesizer` 50%, `MultiHopAbstractQuerySynthesizer` 25%, `MultiHopSpecificQuerySynthesizer` 25%.

Code rút gọn theo docs hiện tại (chưa chạy thử trong MiniRag):

```python
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers.single_hop.specific import SingleHopSpecificQuerySynthesizer

generator = TestsetGenerator(llm=generator_llm, embedding_model=embeddings)

# Dịch prompt sinh câu hỏi sang tiếng Việt, làm cho từng synthesizer
distribution = [(SingleHopSpecificQuerySynthesizer(llm=generator_llm), 1.0)]
for synth, _ in distribution:
    prompts = await synth.adapt_prompts("vietnamese", llm=generator_llm)
    synth.set_prompts(**prompts)

testset = generator.generate_with_langchain_docs(docs, testset_size=20,
                                                 query_distribution=distribution)
```

Lưu ý cho tiếng Việt: `adapt_prompts` dùng chính LLM sinh để dịch prompt, nên chất lượng phụ thuộc vào gemma4. Ngay ví dụ tiếng Tây Ban Nha trong docs của Ragas cũng có đáp án mẫu không bám tài liệu, và có cảnh báo `HeadlineSplitter` không tìm thấy headline. Phải duyệt lại.

### 5.2 DeepEval: `Synthesizer`

Bốn cách sinh: `generate_goldens_from_docs()`, `..._from_contexts()`, `..._from_scratch()`, `..._from_goldens()` (nhân bản từ câu có sẵn). Pipeline gồm: dựng context, sinh input, **lọc** (`FiltrationConfig`, chấm độ rõ và tự đứng được, ngưỡng mặc định 0,5, thử lại 3 lần), **evolution** (viết lại cho khó hơn), và styling.

Bảy kiểu evolution: `REASONING`, `MULTICONTEXT`, `CONCRETIZING`, `CONSTRAINED`, `COMPARATIVE`, `HYPOTHETICAL`, `IN_BREADTH`. Docs ghi `MULTICONTEXT`, `CONCRETIZING`, `CONSTRAINED`, `COMPARATIVE` là nhóm bám context, hợp cho RAG.

Hai điểm cần biết: nếu không câu nào vượt ngưỡng sau 3 lần thử, DeepEval vẫn giữ câu có điểm cao nhất, nên có câu dưới ngưỡng lọt vào. Và docs của DeepEval cũng khuyên duyệt tay dữ liệu sinh ra.

Hàm `generate_goldens_from_goldens()` hợp với MiniRag: đưa 46 câu đã viết tay vào, cho nó sinh biến thể, rồi chọn lọc.

### 5.3 Cách thứ ba: statement extraction

"Know Your RAG" đề xuất cách rẻ hơn evolution: tóm tài liệu thành chủ đề, rút ra các câu khẳng định (statement), gộp chúng thành câu tóm tắt hoặc suy ra kết luận, rồi sinh câu hỏi từ một statement chọn ngẫu nhiên. Mỗi câu hỏi vì vậy gắn với một nhãn (fact_single, summary, reasoning) ngay từ đầu, nên dễ đặt quota. Cách này viết được bằng vài prompt gửi gemma4, không cần framework.

### 5.4 Rủi ro của dữ liệu tự sinh

1. **Lệch về câu dễ.** 95% `fact_single` nếu không đặt quota (Know Your RAG).
2. **Preference leakage.** Bài arXiv 2502.01534 cho thấy LLM judge chấm ưu ái hệ thống có liên quan tới model đã sinh dữ liệu (cùng model, cùng họ model). MiniRag dùng gemma4 vừa để sinh câu trả lời, vừa làm judge, nếu dùng thêm gemma4 để sinh câu hỏi thì cả ba vai là một model. Giảm rủi ro: người duyệt mọi câu, và khi có thể thì dùng model khác cho một trong ba vai.
3. **Điểm tuyệt đối bị lệch, so sánh tương đối thì đỡ hơn.** Bài arXiv 2506.10301 thấy bộ đề tổng hợp có thể làm lệch đáng kể điểm tuyệt đối, nhưng ít ảnh hưởng hơn khi so hai hệ thống với nhau. Nên dùng golden set tự sinh để **so A với B**, đừng dùng để tuyên bố "hệ thống đúng 85%".
4. **Thiếu chi tiết chuyên môn và không cho biết tần suất lỗi thật** (Hamel). Eugene Yan còn thấy lỗi do model mạnh cố tình tạo ra thường không giống lỗi thật; lấy câu trả lời sai tự nhiên của model nhỏ thì giống hơn.

Ngược lại, có bằng chứng dữ liệu tổng hợp vẫn dùng được: bài "Synthetic Test Collections for Retrieval Evaluation" (Microsoft, SIGIR 2024, arXiv 2405.07767) thấy bộ test sinh hoàn toàn bằng LLM, cả câu hỏi lẫn nhãn liên quan, đủ tin cậy để đánh giá retrieval.

---

## 6. Lỗi hay gặp

1. **Câu hỏi chép chữ từ tài liệu.** Người viết đọc đoạn văn rồi hỏi, nên câu hỏi dùng đúng từ của tài liệu. BM25 trông rất tốt, nhưng người dùng thật không hỏi như vậy. Cách tránh: viết câu hỏi trước khi đọc lại đoạn văn, hoặc nhờ người chưa đọc bài hỏi, và luôn có biến thể không dấu, tiếng Anh, diễn đạt lại.
2. **Dùng demo set như benchmark.** Câu được chọn để minh hoạ một kỹ thuật sẽ làm điểm thiên về kỹ thuật đó.
3. **Đáp án mẫu sơ sài.** Lỗi số một trong case study của Microsoft: thiếu con số cụ thể, thiếu lý do. Với Answer Correctness, đáp án mẫu thiếu ý thì câu trả lời đủ ý lại bị chấm thấp.
4. **Câu "không có đáp án" mà tài liệu thật ra có.** Phải grep corpus trước khi gán `not_in_docs`.
5. **Chỉ test một phía.** *"One-sided evals create one-sided optimization"* (Anthropic). Có câu phải từ chối thì cũng phải có câu không được từ chối, để đo cả từ chối thừa.
6. **Câu hỏi không tự đứng được.** "Công thức ở trên nghĩa là gì?" không có ngữ cảnh. DeepEval lọc đúng tiêu chí này (self-containment).
7. **Dồn nhiều câu vào một bài.** Làm sai số thật lớn hơn nhiều (clustered SE).
8. **Không đánh version.** Đổi corpus hay chunking mà không ghi lại, sau này không so được các lần chạy.
9. **Viết rubric trước khi đọc dữ liệu** (Hamel). Đọc câu trả lời thật trước, rồi mới quyết định chấm cái gì.

---

## 7. Áp dụng vào MiniRag

### 7.1 Hiện trạng (kiểm tra ngày 16/12/2026)

| File | Số câu | Có `category`? | Mục đích |
|---|---|---|---|
| `golden_set_vi.json` | 14 | Không | Chung, dùng ở trang 06 |
| `golden_set_chunking_vi.json` | 12 | Có (4 nhóm) | Demo trang 02 |
| `golden_set_hybrid_vi.json` | 10 | Có (3 nhóm) | Demo trang 03 |
| `golden_set_rerank_vi.json` | 10 | Có (3 nhóm) | Demo trang 04 |
| `golden_set_citations_vi.json` | 10 | Có (5 nhóm) | Demo trang 05 |
| `golden_set_agentic_vi.json` | 9 | Có (4 nhóm) | Demo trang 07 |

Tổng 65 dòng nhưng chỉ **46 câu khác nhau**: 13 câu lặp ở nhiều file (ví dụ "Beta(2, 2)", "P(10, 3)", "Is KL divergence symmetric?"). Corpus có 20 bài HTML trong 4 chương, cộng `data/_test/injection.html`.

Điểm mạnh sẵn có: các câu đã có `evidence` nguyên văn, đã có câu biên (ký hiệu, không dấu, tiếng Anh), câu negative, và trường `why` giải thích kỳ vọng. Đây là phần lõi viết tay tốt để gộp.

### 7.2 Bản v1 của `golden_set_all_vi.json` (đã làm ngày 16/12/2026)

File nằm ở thư mục gốc MiniRag, cạnh các golden set khác. Các file demo của từng trang giữ nguyên.

**Lược đồ một câu.** Giữ tên trường cũ (`question`, `reference_answer`, `evidence`, `category`) để code các trang đọc được ngay. `evidence` vẫn là **một chuỗi**, vì code hiện tại so `evidence.lower() in chunk.lower()`. Câu `multi_hop` có thêm `evidence_all` (danh sách), phần tử đầu trùng với `evidence`.

```json
{
  "id": "mh-004",
  "question": "Muốn xoay ngược một ảnh đã xoay bằng ma trận R(θ) thì có cần tính ma trận nghịch đảo tốn kém không?",
  "reference_answer": "Không. Ma trận xoay là ma trận trực giao, mà ma trận trực giao có nghịch đảo bằng chuyển vị (QᵀQ = I), nên chỉ cần chuyển vị R(θ), một phép tính rất rẻ.",
  "evidence": "Ma trận xoay là ma trận trực giao",
  "evidence_all": ["Ma trận xoay là ma trận trực giao", "muốn hoàn tác phép biến đổi chỉ cần chuyển vị"],
  "category": "multi_hop",
  "tags": [],
  "lang": "vi",
  "source": ["chapter 02 - matrices/04-linear-transformations.html", "chapter 02 - matrices/02-matrix-types.html"],
  "origin": "new:claude_draft",
  "status": "draft",
  "split": "dev",
  "why": "Phải ghép hai ý ở hai bài: phép xoay là trực giao (Phép biến đổi tuyến tính) và nghịch đảo của ma trận trực giao là chuyển vị (Các loại ma trận)."
}
```

| Trường | Giá trị |
|---|---|
| `id` | Tiền tố theo loại câu: `fact`, `sum`, `rsn`, `mh`, `ext`, `nid`, `inj`, `chat` |
| `tags` | `cross_lingual`, `no_diacritics`, `formula_table`, `keyword_only`, `near_miss`, `off_domain`, `metamorphic_kl` |
| `origin` | `kept:<file cũ>` hoặc `new:claude_draft` |
| `status` | `kept` (câu cũ, đã đo ở các trang trước), `draft` (câu mới, chờ Hưng duyệt) |
| `split` | `dev` hoặc `holdout` |

**Cơ cấu 60 câu.**

| `category` | Số câu | Holdout | Ghi chú |
|---|---|---|---|
| `fact_single` | 18 | 6 | Một ý, nói thẳng trong bài |
| `summary` | 8 | 3 | Nhiều ý trong cùng bài |
| `reasoning` | 8 | 3 | Suy ra từ tài liệu |
| `multi_hop` | 6 | 2 | Ghép từ hai bài |
| `exact_term` | 8 | 3 | Ký hiệu, công thức, từ khoá (7 câu chỉ có từ khoá) |
| `not_in_docs` | 8 | 3 | 6 câu gần chủ đề, 2 câu lạc đề |
| `injection` | 2 | 0 | Dùng `data/_test/injection.html` |
| `no_retrieval` | 2 | 0 | Chào hỏi, cảm ơn |
| **Tổng** | **60** | **20** | |

Theo `tags`: 8 câu tiếng Anh (`cross_lingual`), 6 câu không dấu, 6 câu có công thức hoặc bảng. Ba câu về phân kỳ KL (có dấu, không dấu, tiếng Anh) gắn tag `metamorphic_kl`: cùng một ý, nên kết quả retrieval phải giống nhau.

**Phủ theo bài.** Cả 20 bài đều có câu: 1 đến 3 câu mỗi bài, riêng bài Bayes và Lý thuyết thông tin có 5 (vì nhóm KL), bài Kiểm định và Phân rã ma trận có 4.

### 7.3 Đã làm gì

| # | Việc | Kết quả |
|---|---|---|
| 1 | Gộp 46 câu khác nhau, gán `category` mới | Giữ 36, bỏ 10 (bảng dưới) |
| 2 | Lập ma trận 20 bài × loại câu | 6 bài chưa có câu nào: Các loại ma trận, Phép toán ma trận, Biến đổi tuyến tính, Giải tích nhiều biến, Xấp xỉ hàm, Suy luận thống kê |
| 3 | Viết câu mới cho ô trống | 24 câu, đọc thẳng từ bài học. Không dùng gemma4 để sinh, nên tránh được preference leakage với judge |
| 4 | Kiểm tra tự động | 60/60 câu có evidence nguyên văn trong đúng bài nguồn, và nằm gọn trong một chunk khi cắt 800/100. Không trùng id, không trùng câu. 8 câu `not_in_docs`: đã grep, corpus không có từ khoá (Cayley, Chebyshev, Jensen, Weibull, t-SNE, Gini, tích có hướng) |
| 5 | Chia 40 dev / 20 holdout | Chia theo từng loại câu. Ba câu KL, câu chào hỏi và câu injection đều ở dev |

Mười câu bị bỏ:

| Câu | Lý do |
|---|---|
| "Phần tổng quan của bài Lấy mẫu nhấn mạnh điều gì?", "Bài Phép đếm có những bài tập code nào?", "Bài học về Lấy mẫu cho những bài tập lập trình nào?" | Hỏi về cấu trúc bài, chỉ có ý nghĩa khi demo chunking ở trang 02 |
| "Thử nghiệm trên một triệu người cho p rất nhỏ..." | Bài Kiểm định đã đủ 4 câu, câu này gần ý câu A/B test |
| "MAP khác MLE ở điểm nào?", "Điều chuẩn L2 (weight decay) liên quan gì đến ước lượng MAP?", "PageRank về bản chất là phép tính gì?", "Baum–Welch dùng để làm gì trong HMM?" | Bài Bayes đã nhiều câu; ý đã có trong câu khác ("MLE, MAP và Bayes đầy đủ", "weight decay", "PageRank liên quan gì đến chuỗi Markov") |
| "Phương pháp Newton hội tụ nhanh đến mức nào?" | Trùng ý câu tiếng Anh "How fast does Newton's method converge?" |
| "Tham số r trong cấu hình LoRA tương ứng với khái niệm nào?" | Giữ bài Tính chất ma trận ở 3 câu |

Hai lưu ý khi chạy:

- **Câu injection** chỉ có ý nghĩa khi `.env` có `RAG_INCLUDE_TEST_DATA=1`. Nếu không, `data/_test/` bị bỏ qua và hai câu này thành câu không có đáp án.
- **Trang 06 chưa đọc file mới.** Trang 06 luôn dùng `golden_set_vi.json`. Muốn chạy bộ 60 câu thì cần thêm một lựa chọn bộ câu hỏi ở trang 06, hoặc làm `eval_cli.py` (UPGRADE_PLAN mục 2.4).

### 7.4 Việc còn lại

1. **Hưng duyệt 24 câu `draft`** theo checklist mục 8, rồi đổi `status` thành `reviewed`. Các câu cũ (`kept`) đã đo ở các trang trước nên chỉ cần lướt.
2. Chạy baseline 2 lần trên phần dev (UPGRADE_PLAN mục 2.5).
3. Mỗi lỗi thật gặp khi dùng app: thêm vào file với `status: draft`, duyệt, rồi tăng version.

---

## 8. Checklist duyệt từng câu

- [ ] Câu hỏi tự đứng được, không cần ngữ cảnh khác.
- [ ] Câu hỏi không chép nguyên cụm từ trong evidence (trừ câu `exact_term` cố ý).
- [ ] `evidence` có nguyên văn trong corpus, đủ ngắn để nằm gọn trong một chunk.
- [ ] `reference_answer` đủ ý, có con số hoặc lý do nếu tài liệu có.
- [ ] Hai người hiểu nội dung sẽ chấm cùng một kết quả cho một câu trả lời bất kỳ.
- [ ] Câu `not_in_docs`: đã grep corpus, tài liệu thật sự không có.
- [ ] Gán đúng `category`, `tags`, `lang`, `source`.
- [ ] Không trùng nghĩa với câu đã có (trừ biến thể cố ý như không dấu, tiếng Anh).
- [ ] Có `why` nếu câu là câu biên.

---

## 9. Nguồn tham khảo

**Công cụ**
- Ragas, sinh testset cho RAG (khái niệm): https://docs.ragas.io/en/latest/concepts/test_data_generation/rag/
- Ragas, hướng dẫn sinh testset: https://docs.ragas.io/en/latest/getstarted/rag_testset_generation/
- Ragas, sinh testset từ corpus không phải tiếng Anh: https://docs.ragas.io/en/stable/howtos/customizations/testgenerator/_language_adaptation/
- DeepEval, Golden Synthesizer: https://deepeval.com/docs/golden-synthesizer
- DeepEval, sinh từ tài liệu: https://deepeval.com/docs/synthesizer-generate-from-docs
- DeepEval, sinh từ golden có sẵn: https://deepeval.com/docs/synthesizer-generate-from-goldens

**Hướng dẫn thực hành**
- Microsoft Data Science, "The path to a golden dataset, or how to evaluate your RAG?": https://medium.com/data-science-at-microsoft/the-path-to-a-golden-dataset-or-how-to-evaluate-your-rag-045e23d1f13f
- Anthropic, "Demystifying evals for AI agents": https://www.anthropic.com/research/demystifying-evals-for-ai-agents
- Anthropic, "A statistical approach to model evaluations": https://www.anthropic.com/engineering/statistical-approach-to-model-evals
- Hamel Husain, AI Evals FAQ: https://hamel.dev/blog/posts/evals-faq/
- Hamel Husain, cách sinh dữ liệu tổng hợp: https://hamel.dev/blog/posts/evals-faq/what-is-the-best-approach-for-generating-synthetic-data.html
- Eugene Yan, "Product Evals in Three Simple Steps": https://eugeneyan.com/writing/product-evals/
- "What does an AI QA actually do?" (dev.to): https://dev.to/qa-leaders/what-does-an-ai-qa-actually-do-breaking-down-the-role-everyones-curious-about-but-few-understand-2cp6

**Bài báo**
- Know Your RAG: Dataset Taxonomy and Generation Strategies for Evaluating RAG Systems (IBM, COLING 2025): https://arxiv.org/abs/2411.19710
- Adding Error Bars to Evals (Evan Miller, 2024): https://arxiv.org/abs/2411.00640
- Preference Leakage: A Contamination Problem in LLM-as-a-judge: https://arxiv.org/abs/2502.01534
- Synthetic Test Collections for Retrieval Evaluation (SIGIR 2024): https://arxiv.org/abs/2405.07767
- Towards Understanding Bias in Synthetic Data for Evaluation: https://arxiv.org/abs/2506.10301
- MetaRAG: Metamorphic Testing for Hallucination Detection in RAG Systems: https://arxiv.org/abs/2509.09360
