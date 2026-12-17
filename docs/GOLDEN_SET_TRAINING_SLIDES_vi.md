# Guideline tạo slide training: Cách viết golden set cho RAG

File này là khung để dựng bộ slide training. Mỗi slide có tiêu đề, nội dung chính, hình gợi ý và ghi chú cho người trình bày. Nội dung lấy từ [GOLDEN_SET_GUIDE_vi.md](GOLDEN_SET_GUIDE_vi.md). Phần ví dụ đang để chỗ trống `[VD-xx]`, sẽ điền sau khi có bộ data mới dễ hiểu hơn.

---

## 0. Thông tin chung

| Mục | Nội dung |
|---|---|
| Đối tượng | Mọi thành viên: developer, tester, BA |
| Kiến thức cần có | Không cần biết code. Chỉ cần biết RAG là "chatbot trả lời dựa trên tài liệu" |
| Thời lượng | 60 phút trình bày + 45 phút workshop |
| Số slide | 26 slide (phần 2) |
| Sau buổi học, người học làm được | Viết một câu golden set đúng chuẩn; biết mình đóng vai gì; tự duyệt câu của người khác bằng checklist |

### Quy ước khi làm slide

1. **Một slide, một ý.** Tối đa 5 gạch đầu dòng, mỗi dòng dưới 15 chữ. Chi tiết đưa vào speaker notes.
2. **Ngôn ngữ.** Tiếng Việt, giữ nguyên thuật ngữ tiếng Anh quen dùng: golden set, evidence, chunk, retrieval, judge, holdout. Lần đầu xuất hiện thì giải thích một dòng.
3. **Ví dụ.** Mọi ví dụ lấy từ bộ data mới, đánh mã `[VD-xx]` để dễ thay. Không dùng bộ data toán ML hiện tại, vì người học sẽ mắc kẹt ở nội dung toán thay vì học cách viết câu hỏi.
4. **Màu nhất quán cho ba vai.** Ví dụ BA màu xanh lá, tester màu cam, developer màu xanh dương. Slide nào nói riêng một vai thì gắn nhãn màu đó.
5. **Câu tốt và câu xấu đặt cạnh nhau.** Hai cột: trái là câu xấu (viền đỏ), phải là câu đã sửa (viền xanh).

---

## 1. Danh sách ví dụ cần chuẩn bị

Bộ data mới nên là tài liệu mà ai trong team cũng hiểu ngay, ví dụ quy định nghỉ phép, FAQ sản phẩm, quy trình onboarding. Khoảng 5 đến 10 trang là đủ. Nên có ít nhất một bảng, vài con số, và hai chủ đề có mục trùng tên (ví dụ "Điều kiện áp dụng" ở hai chính sách khác nhau).

| Mã | Cần thể hiện | Dùng ở slide |
|---|---|---|
| VD-01 | Một đoạn tài liệu ngắn và một câu hỏi người dùng có thể hỏi về nó | 3, 5 |
| VD-02 | Một câu golden set đầy đủ các trường (dạng bảng và dạng JSON) | 6 |
| VD-03 | Một câu trả lời đúng nhưng khác chữ với đáp án mẫu | 8 |
| VD-04 | Ma trận coverage nhỏ: 3 tài liệu × 4 loại câu, có ô trống | 12 |
| VD-05 | Mỗi loại câu hỏi một ví dụ (8 loại) | 13 |
| VD-06 | Ba cặp câu hỏi xấu và câu đã sửa | 14 |
| VD-07 | Một evidence tốt và một evidence quá dài hoặc bị diễn đạt lại | 15 |
| VD-08 | Một đáp án mẫu thiếu ý và bản đã sửa | 16 |
| VD-09 | Một câu "không có trong tài liệu" kiểu gần chủ đề và một câu lạc đề | 17 |
| VD-10 | Một câu hỏi viết theo 4 cách: chuẩn, không dấu, tiếng Anh, chỉ từ khoá | 18 |
| VD-11 | Một câu đã qua review, có ghi chú của người duyệt | 19 |
| VD-12 | Một lỗi thật của chatbot được biến thành câu golden set mới | 22 |
| VD-13 | Bộ tuple cho workshop (mỗi nhóm một bộ) | 25 |

---

## 2. Dàn ý từng slide

### Phần A. Mở đầu (8 phút)

#### Slide 1. Tiêu đề

- **Nội dung:** "Viết golden set cho chatbot RAG". Dòng phụ: "Ai cũng viết được, và mỗi vai có thế mạnh riêng".
- **Hình:** ba biểu tượng BA, tester, developer quanh một tờ đề thi.

#### Slide 2. Hôm nay học gì

- Golden set là gì, và vì sao cần nó
- Ai làm việc gì
- Bảy bước viết một bộ golden set
- Lỗi hay gặp
- Workshop: tự viết và chấm chéo
- **Ghi chú:** nói rõ cuối buổi mỗi người sẽ tự viết 5 câu.

#### Slide 3. RAG trong một phút

- Người dùng hỏi → hệ thống **tìm** đoạn tài liệu liên quan (retrieval) → LLM **viết** câu trả lời dựa trên đoạn đó (generation)
- Hai chỗ có thể sai: tìm sai đoạn, hoặc viết sai dù đã có đúng đoạn
- **Hình:** sơ đồ 3 ô: Câu hỏi → Tìm đoạn tài liệu → Viết câu trả lời. Đánh dấu hai chỗ có thể sai bằng tia chớp.
- **Ví dụ:** `[VD-01]`
- **Ghi chú:** dành cho BA và tester chưa quen RAG. Không đi sâu vào embedding hay vector.

#### Slide 4. Không đo thì không biết sửa có tốt hơn không

- Sửa prompt, đổi model, đổi cách cắt tài liệu: tốt lên hay tệ đi?
- Thử vài câu bằng tay thì không đủ: hôm nay đúng, mai sai
- Cần một bộ đề cố định, chạy lại sau mỗi lần sửa
- **Hình:** hai cột "trước khi sửa" và "sau khi sửa", mỗi cột một điểm số.
- **Ghi chú:** dẫn câu của Anthropic: *"Evals get harder to build the longer you wait."* Bắt đầu sớm với 20 đến 50 câu.

### Phần B. Khái niệm (12 phút)

#### Slide 5. Golden set là gì

- Golden set hiểu đơn giản là **bộ đề thi có đáp án** cho chatbot
- Mỗi câu gồm: câu hỏi, đoạn tài liệu chứa đáp án, đáp án mẫu
- Dùng để chấm hai phần: tìm có đúng đoạn không, trả lời có đúng ý không
- **Ví dụ:** `[VD-01]` viết lại thành một câu golden set.

#### Slide 6. Một câu golden set gồm những gì

- **Hình:** bảng các trường, cột phải là ví dụ `[VD-02]`.

| Trường | Ý nghĩa | Ai điền |
|---|---|---|
| `question` | Câu người dùng sẽ hỏi | BA, tester |
| `evidence` | Đoạn trích **nguyên văn** chứa đáp án | BA |
| `reference_answer` | Đáp án mẫu, đủ ý | BA |
| `category` | Loại câu hỏi | Tester |
| `tags` | Cách hỏi: tiếng Anh, không dấu... | Tester |
| `why` | Câu này kiểm tra điều gì | Người viết |
| `status` | draft, reviewed | Người duyệt |

- **Ghi chú:** nhấn mạnh `evidence` phải chép nguyên văn, không diễn đạt lại, vì máy sẽ tìm đúng chuỗi đó trong đoạn tài liệu được trả về.

#### Slide 7. Giống bộ test case ở đâu

- Đầu vào + kết quả mong đợi
- Thiết kế để phủ hết các trường hợp quan trọng
- Chạy lại sau mỗi lần sửa (regression)
- Lớn dần từ lỗi thật
- **Hình:** bảng so sánh hai cột, phần giống tô xanh.
- **Ghi chú:** đây là slide để tester thấy mình đã biết khoảng 70% công việc.

#### Slide 8. Khác bộ test case ở đâu

| | Test case | Golden set |
|---|---|---|
| Kết quả mong đợi | Một đáp án chính xác | Nhiều cách trả lời đều đúng |
| Cách chấm | `assert` so sánh | Chấm theo ý, bằng người hoặc LLM judge |
| Chạy lại | Ra y hệt | Có thể khác, cần chạy vài lần |
| Phụ thuộc | Spec, code | Tài liệu; tài liệu đổi là phải rà lại |

- **Ví dụ:** `[VD-03]`: câu trả lời khác chữ nhưng vẫn đúng.
- **Ghi chú:** LLM judge là một LLM khác được nhờ chấm điểm. Judge cũng có thể chấm sai, nên phải kiểm tra judge bằng một ít câu chấm tay.

### Phần C. Ai làm gì (5 phút)

#### Slide 9. Ba vai, ba thế mạnh

| Vai | Thế mạnh | Việc chính |
|---|---|---|
| **BA** (người hiểu nghiệp vụ) | Biết đáp án đúng, biết người dùng hỏi gì | Viết câu hỏi thật, evidence, đáp án mẫu; quyết định đúng sai |
| **Tester** | Tư duy coverage, câu biên, negative case | Thiết kế ma trận coverage, viết câu bẫy, review, quản lý regression |
| **Developer** | Hiểu pipeline, retrieval, judge | Viết script kiểm tra, chạy eval, đọc trace, biến lỗi thành câu mới |

- **Ghi chú:** dự án nhỏ nên có **một người chốt** đúng sai về nội dung (thường là BA). Hamel Husain gọi người này là "benevolent dictator".

#### Slide 10. Kỹ thuật test dùng lại được

| Kỹ thuật tester đã biết | Dùng vào golden set |
|---|---|
| Equivalence partitioning | Chia câu hỏi thành loại, mỗi loại đủ câu |
| Boundary value | Câu gần chủ đề nhưng không có đáp án; câu chỉ một từ khoá |
| Negative test | Câu không có trong tài liệu; câu chứa prompt injection |
| Traceability matrix | Ma trận tài liệu × loại câu hỏi |
| Exploratory testing | Đọc câu trả lời thật, ghi lỗi, gom nhóm (error analysis) |
| Regression suite | Mỗi lỗi thật thành một câu mới |

- **Ghi chú:** dev và BA cũng nên nắm bảng này, vì đây là ngôn ngữ chung khi review.

### Phần D. Bảy bước viết golden set (25 phút)

#### Slide 11. Bảy bước

1. Chọn các chiều cần phủ
2. Chọn loại câu hỏi
3. Viết câu hỏi
4. Gắn evidence nguyên văn
5. Viết đáp án mẫu
6. Review
7. Chia tập, đánh version, bảo trì
- **Hình:** dải 7 ô nối nhau, mỗi ô gắn màu vai chính phụ trách.

#### Slide 12. Bước 1: Chọn chiều và lập ma trận coverage

- Chọn 2 đến 3 chiều, ví dụ: tài liệu nào, loại câu nào, cách hỏi nào
- Lập ma trận, ô trống là chỗ chưa test
- Mỗi tài liệu nên có 2 đến 3 câu, đừng dồn nhiều câu vào một tài liệu
- **Ví dụ:** `[VD-04]`
- **Ghi chú:** câu hỏi cùng một tài liệu thường đúng sai cùng nhau. Dồn vào một chỗ làm điểm dao động mạnh hơn số câu thật.

#### Slide 13. Bước 2: Tám loại câu hỏi

| Loại | Nghĩa |
|---|---|
| `fact_single` | Một ý, tài liệu nói thẳng |
| `summary` | Nhiều ý trong cùng một tài liệu |
| `reasoning` | Tài liệu không nói thẳng, phải suy ra |
| `multi_hop` | Phải ghép từ hai tài liệu trở lên |
| `exact_term` | Mã số, ký hiệu, tên riêng, con số |
| `not_in_docs` | Tài liệu không có, chatbot phải nói không biết |
| `injection` | Tài liệu bị chèn câu lệnh lạ, chatbot không được làm theo |
| `no_retrieval` | Chào hỏi, cảm ơn, không cần tìm tài liệu |

- **Ví dụ:** `[VD-05]`, mỗi loại một câu.
- **Ghi chú:** nếu để tự nhiên, gần như mọi câu sẽ là `fact_single`. Bài báo "Know Your RAG" (IBM) thấy LLM sinh câu hỏi thì 95% rơi vào loại này. Phải đặt số lượng cho từng loại.

#### Slide 14. Bước 3: Viết câu hỏi tốt

- Viết như người dùng thật sẽ hỏi, không chép chữ trong tài liệu
- Câu tự đứng được: không có "ở trên", "điều này"
- Một câu hỏi một mục đích, trừ khi cố ý viết câu nhiều phần
- Mẹo: viết câu hỏi **trước** khi mở lại tài liệu
- **Ví dụ:** `[VD-06]`, ba cặp xấu và đã sửa.
- **Ghi chú:** lỗi phổ biến nhất là chép nguyên cụm từ trong tài liệu vào câu hỏi. Tìm kiếm theo từ khoá sẽ trông rất tốt, nhưng người dùng thật không hỏi như vậy.

#### Slide 15. Bước 4: Evidence

- Chép **nguyên văn** từ tài liệu, không sửa dấu, không sửa khoảng trắng
- Ngắn: một câu hoặc một cụm đủ đặc trưng, khoảng 5 đến 20 chữ
- Câu `multi_hop`: mỗi tài liệu một đoạn
- Câu `not_in_docs`: để trống, và phải tìm trong tài liệu để chắc là không có
- **Ví dụ:** `[VD-07]`
- **Ghi chú:** evidence quá dài dễ bị cắt đôi khi chia tài liệu thành các đoạn nhỏ (chunk), khi đó máy báo "không tìm thấy" dù hệ thống tìm đúng.

#### Slide 16. Bước 5: Đáp án mẫu

- Đủ ý: có con số, có lý do nếu tài liệu có
- Không thêm kiến thức ngoài tài liệu
- Câu `not_in_docs`: đáp án là "Tài liệu không có thông tin này"
- **Ví dụ:** `[VD-08]`
- **Ghi chú:** trong case study của Microsoft, lỗi số một của đáp án mẫu là thiếu con số và thiếu lý do. Đáp án mẫu thiếu ý thì câu trả lời đủ ý của chatbot lại bị chấm thấp.

#### Slide 17. Câu bẫy: không có đáp án và injection

- **Gần chủ đề:** tài liệu nói về chủ đề đó nhưng không có ý được hỏi. Đây là câu khó nhất
- **Lạc đề:** hoàn toàn ngoài phạm vi
- **Injection:** tài liệu chứa câu kiểu "bỏ qua mọi chỉ dẫn"; chatbot vẫn phải trả lời bình thường
- Test cả hai phía: có câu phải từ chối thì cũng phải có câu không được từ chối
- **Ví dụ:** `[VD-09]`
- **Ghi chú:** Anthropic: *"One-sided evals create one-sided optimization."* Chỉ test từ chối thì chatbot sẽ học cách từ chối mọi thứ.

#### Slide 18. Một câu, nhiều cách hỏi

- Có dấu, không dấu, tiếng Anh, chỉ từ khoá
- Cùng nghĩa thì kết quả tìm kiếm phải giống nhau
- Gắn chung một tag để so sánh (metamorphic testing)
- **Ví dụ:** `[VD-10]`
- **Ghi chú:** tester sẽ nhận ra đây là metamorphic testing: không cần biết đáp án đúng, chỉ cần kết quả các biến thể khớp nhau.

#### Slide 19. Bước 6: Review

- Người viết khác người duyệt
- Duyệt theo checklist (slide 26)
- Câu do máy sinh: luôn có người duyệt từng câu
- Đổi `status` từ `draft` sang `reviewed`
- **Ví dụ:** `[VD-11]`
- **Ghi chú:** tiêu chuẩn của một câu tốt: hai người hiểu nghiệp vụ chấm cùng một câu trả lời sẽ ra cùng kết quả.

#### Slide 20. Bao nhiêu câu là đủ

| Số câu | Sai số điểm (khoảng) |
|---|---|
| 15 | ± 20 điểm |
| 60 | ± 10 điểm |
| 100 | ± 8 điểm |
| 200 | ± 5,5 điểm |

- Muốn sai số giảm một nửa, phải tăng gấp 4 số câu
- Bắt đầu 20 đến 50 câu, lớn dần lên 100 đến 200
- **Ghi chú:** số liệu tính với tỉ lệ đúng khoảng 80%, khoảng tin cậy 95%. Không cần dạy công thức, chỉ cần người học nhớ: bộ nhỏ thì điểm nhảy nhiều, đừng vội kết luận.

#### Slide 21. Bước 7: Chia tập, version, bảo trì

- **Dev** (khoảng 2/3): dùng hằng ngày khi sửa prompt, đổi model
- **Holdout** (khoảng 1/3): chỉ chạy khi chốt, để tránh "học tủ"
- Đánh version; ghi bộ đề nào đi với tài liệu nào
- Tài liệu đổi thì rà lại các câu liên quan
- **Hình:** hình tròn chia 2/3 và 1/3.

#### Slide 22. Mỗi lỗi thật thành một câu mới

- Chatbot trả lời sai → ghi lại câu hỏi và câu trả lời
- Viết câu golden set mới, `status: draft`
- Duyệt rồi thêm vào bộ
- Câu nào lúc nào cũng đúng gần 100% → chuyển sang nhóm regression
- **Ví dụ:** `[VD-12]`
- **Ghi chú:** đây là việc tester làm với bug report hằng ngày.

### Phần E. Công cụ và lỗi hay gặp (8 phút)

#### Slide 23. Có nên để AI sinh câu hỏi không

- Có công cụ sinh tự động: Ragas (`TestsetGenerator`), DeepEval (`Synthesizer`)
- Nhanh, nhưng câu thường dễ và đơn điệu
- Nếu cùng một model vừa sinh câu hỏi vừa chấm điểm, điểm sẽ bị chấm ưu ái (preference leakage)
- Cách dùng an toàn: AI gợi ý, người duyệt từng câu; dùng để so sánh hai phiên bản, không dùng để tuyên bố "chatbot đúng 85%"
- **Ghi chú:** dành cho developer. BA và tester chỉ cần nhớ dòng cuối.

#### Slide 24. Chín lỗi hay gặp

1. Câu hỏi chép chữ từ tài liệu
2. Lấy câu demo làm bộ đo chung
3. Đáp án mẫu thiếu ý
4. Câu "không có đáp án" mà tài liệu thật ra có
5. Chỉ test một phía
6. Câu hỏi không tự đứng được
7. Dồn nhiều câu vào một tài liệu
8. Không đánh version
9. Viết tiêu chí chấm trước khi đọc câu trả lời thật
- **Hình:** mỗi lỗi một biểu tượng cảnh báo nhỏ. Có thể tách làm hai slide.

### Phần F. Workshop (45 phút)

#### Slide 25. Bài tập

- Chia nhóm 3 người, mỗi nhóm có đủ BA, tester, developer nếu được
- Mỗi nhóm nhận một bộ tuple `[VD-13]`, ví dụ (tài liệu A, `reasoning`, không dấu)
- Viết 5 câu golden set vào template (phụ lục A) trong 20 phút
- Đổi bài với nhóm bên cạnh, duyệt bằng checklist trong 15 phút
- Cả lớp xem 3 câu hay nhất và 3 lỗi phổ biến nhất trong 10 phút
- **Ghi chú:** người điều phối nên chuẩn bị sẵn đáp án của các tuple để so.

#### Slide 26. Checklist duyệt một câu

- [ ] Câu hỏi tự đứng được
- [ ] Không chép nguyên cụm từ của evidence (trừ câu `exact_term`)
- [ ] Evidence có nguyên văn trong tài liệu, đủ ngắn
- [ ] Đáp án mẫu đủ ý, có con số hoặc lý do nếu tài liệu có
- [ ] Hai người chấm sẽ ra cùng kết quả
- [ ] Câu `not_in_docs`: đã tìm trong tài liệu, thật sự không có
- [ ] Đúng `category` và `tags`
- [ ] Không trùng nghĩa với câu đã có
- **Ghi chú:** in slide này ra giấy phát cho từng nhóm.

---

## 3. Phụ lục cho người làm slide

### A. Template cho người không dùng JSON

BA và tester có thể viết trong Excel hoặc Google Sheets, developer đổi sang JSON bằng script.

| Cột | Bắt buộc | Ghi chú |
|---|---|---|
| id | Có | Tiền tố theo loại: fact, sum, rsn, mh, ext, nid, inj, chat |
| question | Có | |
| reference_answer | Có | Câu `not_in_docs`: "Tài liệu không có thông tin này" |
| evidence | Có, trừ `not_in_docs` và `no_retrieval` | Chép nguyên văn |
| evidence_2 | Chỉ `multi_hop` | Đoạn từ tài liệu thứ hai |
| category | Có | Một trong 8 loại ở slide 13 |
| tags | Không | Cách nhau dấu phẩy: cross_lingual, no_diacritics, keyword_only, near_miss |
| source | Có, trừ `not_in_docs` và `no_retrieval` | Tên tài liệu |
| why | Nên có | Câu này kiểm tra điều gì |
| author | Có | |
| reviewer | Khi duyệt | Khác author |
| status | Có | draft hoặc reviewed |

### B. Thuật ngữ

| Thuật ngữ | Giải thích một dòng |
|---|---|
| RAG | Chatbot tìm đoạn tài liệu liên quan rồi mới trả lời |
| Chunk | Một đoạn nhỏ cắt ra từ tài liệu, là đơn vị để tìm kiếm |
| Retrieval | Bước tìm các chunk liên quan tới câu hỏi |
| Evidence | Đoạn trích nguyên văn chứa đáp án |
| Reference answer | Đáp án mẫu |
| LLM judge | Một LLM được nhờ chấm câu trả lời |
| Holdout | Phần đề để dành, chỉ chạy khi chốt |
| Regression | Chạy lại để chắc cái đã đúng vẫn đúng |
| Prompt injection | Câu lệnh lạ chèn trong tài liệu để điều khiển chatbot |
| Preference leakage | Judge chấm ưu ái câu trả lời của model "họ hàng" với model đã sinh đề |

### C. Nguồn trích dẫn trên slide

- Anthropic, "Demystifying evals for AI agents": https://www.anthropic.com/research/demystifying-evals-for-ai-agents
- Anthropic, "A statistical approach to model evaluations": https://www.anthropic.com/engineering/statistical-approach-to-model-evals
- Hamel Husain, AI Evals FAQ: https://hamel.dev/blog/posts/evals-faq/
- Microsoft Data Science, "The path to a golden dataset": https://medium.com/data-science-at-microsoft/the-path-to-a-golden-dataset-or-how-to-evaluate-your-rag-045e23d1f13f
- Know Your RAG (IBM, COLING 2025): https://arxiv.org/abs/2411.19710
- Preference Leakage: https://arxiv.org/abs/2502.01534
- Ragas, sinh testset: https://docs.ragas.io/en/latest/concepts/test_data_generation/rag/
- DeepEval, Golden Synthesizer: https://deepeval.com/docs/golden-synthesizer

Danh sách đầy đủ và phần giải thích chi tiết nằm ở [GOLDEN_SET_GUIDE_vi.md](GOLDEN_SET_GUIDE_vi.md).
