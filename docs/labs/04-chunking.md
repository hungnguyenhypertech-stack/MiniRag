# Lab 04. Parent-child chunking, MMR và chunk lân cận

Ngày đo: 16/12/2026. Lab này làm cấp 4 của [UPGRADE_PLAN_vi.md](../UPGRADE_PLAN_vi.md). Số "trước" là cấu hình mặc định sau cấp 3, trong [03-models.md](03-models.md).

## Giả thuyết

1. Chiến lược F (parent-child) tìm bằng chunk con nhỏ nên khớp câu hỏi sát hơn, rồi đưa chunk cha lớn vào prompt nên LLM có đủ ngữ cảnh. Ở lean-rag, F tăng recall@5 từ 0,737 lên 0,842. Mình kỳ vọng F hơn C ít nhất 2 câu (0,04 recall@5).
2. Bỏ dòng `[file | section]` khỏi chunk con có thể làm MRR cao hơn, như lean-rag thấy (0,794 so với 0,739).
3. MMR với λ = 0,7 bỏ được các chunk gần trùng nhau trong top k.
4. Ghép chunk liền kề vào chunk bị cắt ngang câu giúp LLM đọc trọn câu, mà không làm giảm điểm retrieval.

## Cách làm

### Pipeline

Mọi lần đo dùng mặc định của cấp 3: embedding `Qwen/Qwen3-Embedding-0.6B`, hybrid search (vector + BM25, gộp bằng RRF) lấy 20 ứng viên, rerank bằng `BAAI/bge-reranker-v2-m3`, k = 4, ngưỡng rerank 0,1 và mức sàn 0,03. Mỗi lần chạy chỉ đổi một thứ.

| Thành phần | Cách làm |
|---|---|
| Chunk cha | Hàm `chunk_parent_child` gọi lại `chunk_markdown_aware` (chiến lược C) với kích thước 1536 ký tự, không overlap. Corpus ra 435 chunk cha, trung bình 1181 ký tự, tức khoảng 366 token theo tokenizer của Qwen3 (lớn nhất 640 token). Phần lớn mục trong bài học ngắn hơn 1536 ký tự, nên chunk cha thường nhỏ hơn mức 512 token. |
| Chunk con | Mỗi chunk cha được cắt bằng recursive splitter, 384 ký tự, overlap 64. Corpus ra 1952 chunk con, trung bình 122 token. Chỉ chunk con được embed và đưa vào BM25. |
| Metadata | Chunk con lưu `parent_id` (ví dụ `.../04-bayesian.html#7`), `parent_text` và vị trí của nó trong chunk cha. Nhờ có `parent_text`, kết quả từ Qdrant, từ BM25 hay từ payload đã lưu đều đổi sang chunk cha được mà không cần bảng tra riêng. |
| Đổi sang chunk cha | `to_parents` đổi từng chunk con thành chunk cha, giữ chunk cha ở hạng của chunk con tốt nhất, và bỏ chunk cha trùng. Bước này chạy sau RRF và trước rerank. Các chunk con của cùng một chunk cha thường đứng gần nhau, nên 20 chunk con đổi ra ít chunk cha hơn nhiều. Vì vậy mỗi danh sách (vector, BM25) lấy gấp 3 lần, tức 60 chunk con, rồi giữ 20 chunk cha đầu tiên. Reranker nhờ đó vẫn chấm 20 ứng viên như với C. |
| MMR | `mmr_rerank` chạy sau rerank. Độ liên quan là điểm rerank, được co về khoảng 0 đến 1 trong danh sách ứng viên. Độ giống nhau giữa hai chunk là Jaccard trên tập từ của `tokenize()`, tức cùng cách tách từ của BM25. Mình chọn đo bằng từ thay vì bằng embedding vì chunk cha của F không được embed, và chunk gần trùng do overlap thì trùng cả chữ. |
| Chunk lân cận | `add_neighbours` xét top k sau rerank. Chunk nào kết thúc giữa câu (`ends_mid_sentence`, chuyển từ trang 02 sang `rag_lib`) thì được ghép thêm chunk liền sau, còn chunk bắt đầu giữa câu (chữ thường hoặc dấu phẩy) thì được ghép chunk liền trước. Chỉ ghép khi chunk liền kề cùng file và cùng mục. Phần overlap chỉ được giữ một lần. Chunk liền kề đã nằm trong top k thì không ghép nữa, để prompt không chứa một đoạn hai lần. |

Mình thêm điều kiện "cùng mục" sau khi đọc thử kết quả. Heuristic `ends_mid_sentence` đánh dấu khoảng 20% chunk của C là "dừng giữa câu", nhưng nhiều chunk thật ra dừng ở cuối một mục, với dòng cuối là tiêu đề hoặc dòng "Nguồn: ...". Ghép chunk của mục sau vào trường hợp đó là sai. Có điều kiện này, số chunk cần ghép giảm còn 119/780 chunk với C và 18/435 chunk cha với F.

### Đo recall khi đơn vị trả về là chunk cha

Đây là chỗ dễ đo sai nhất của lab, nên mình ghi rõ cách chọn.

- **Recall được tính trên chunk cha, không tính trên chunk con.** Với F, danh sách xếp hạng mà `eval_cli` chấm chính là danh sách chunk cha sau khi đổi và rerank, tức đúng phần sẽ vào prompt. Một đoạn evidence được tính là "tìm thấy ở hạng 3" khi nó nằm trong chunk cha đứng hạng 3. Nếu chấm trên chunk con, F sẽ bị phạt oan: chunk con khớp câu hỏi nhưng evidence nằm ở chunk con bên cạnh, mà LLM vẫn đọc được vì nhận cả chunk cha.
- **Cách khớp evidence giữ nguyên**: so chuỗi không phân biệt hoa thường, như `score_ranking`. Chunk cha chứa trọn văn bản của mọi chunk con, nên không cần đổi cách khớp. Bước kiểm tra golden set khi nạp được chạy trên đơn vị mà prompt nhận (chunk cha với F). Cả 48 câu được chấm đều có evidence nằm gọn trong một chunk cha, và cũng nằm gọn trong một chunk con.
- **Cái giá của cách đo này**: chunk cha dài hơn chunk của C, nên top 4 của F chứa nhiều chữ hơn và dễ "trúng" evidence hơn. Để không nhầm giữa "tìm tốt hơn" và "đọc nhiều chữ hơn", lab này thêm hai phép đối chứng:
  1. Chỉ số mới `recall within 5000 chars` trong `eval_cli`: lấy các đơn vị tốt nhất cho tới khi tổng độ dài chạm 5000 ký tự (cỡ top 4 của F), rồi đếm evidence trong phần đó. Chỉ số này so các chiến lược ở cùng một kích thước prompt.
  2. Chạy C với chunk lớn (1200 và 1536 ký tự), và C với k = 6, để xem phần tăng đến từ cách tìm bằng chunk con hay chỉ từ đơn vị lớn hơn.

### Lệnh chạy

```bash
python eval/eval_cli.py --retrieval-only                                   # C 800/100, mặc định
python eval/eval_cli.py --retrieval-only --strategy F                      # F, chunk con có header
python eval/eval_cli.py --retrieval-only --strategy F --no-header          # F, chunk con không header
python eval/eval_cli.py --retrieval-only --size 1536 --overlap 100         # đối chứng: C chunk lớn
python eval/eval_cli.py --retrieval-only --k 6                             # đối chứng: C, k = 6
python eval/eval_cli.py --retrieval-only --mmr 0.7 --neighbours            # MMR và chunk lân cận
python eval/eval_cli.py --strategy F --category summary,reasoning,multi_hop  # chế độ đầy đủ trên một phần golden set
```

Như các lab trước, retrieval-only là tất định. Mình chạy lại C và F hai lần (hai đợt khác nhau trong ngày) và được kết quả giống nhau đến từng điểm. Ngưỡng nhiễu vẫn là khoảng 2 câu (0,04 recall@5), kèm đếm thắng thua theo từng câu.

## Số đo

### 1. F so với C

Golden set có 48 câu được chấm. Cột "thắng/thua" so với C 800/100 theo từng câu: một câu "thắng" khi recall@5 (hoặc recall@1) của nó cao hơn.

| Cấu hình | hit@4 | MRR@4 | recall@1 | recall@5 | recall@10 | nDCG@10 | recall trong 5000 ký tự | Ký tự trong top 4 | recall@5 thắng/thua | hạng 1 thắng/thua |
|---|---|---|---|---|---|---|---|---|---|---|
| **C 800/100 (mặc định)** | 0,854 | 0,717 | 0,604 | 0,875 | 0,917 | 0,776 | 0,896 | 3231 | | |
| F, chunk con có header | 0,917 | 0,745 | 0,594 | 0,906 | 0,938 | 0,796 | 0,854 | 5074 | 2 / 1 | 4 / 5 |
| F, chunk con không header | 0,896 | 0,753 | 0,615 | 0,906 | 0,948 | 0,808 | 0,854 | 5129 | 2 / 1 | 4 / 4 |
| F, chunk cha 3072 ký tự | 0,917 | 0,755 | 0,604 | 0,875 | 0,938 | 0,797 | 0,708 | 7428 | 2 / 3 | 4 / 4 |
| Đối chứng: C 800/100, k = 6 | 0,917 (hit@6) | 0,729 (MRR@6) | 0,604 | 0,875 | 0,917 | 0,776 | 0,896 | 4816 (top 6) | 0 / 0 | 0 / 0 |
| Đối chứng: C 1200/100 | 0,896 | 0,778 | 0,667 | 0,917 | 0,938 | 0,823 | 0,875 | 4265 | 2 / 0 | 4 / 1 |
| Đối chứng: C 1536/100 | 0,938 | 0,821 | 0,708 | 0,927 | 0,958 | 0,854 | 0,875 | 5152 | 3 / 1 | 6 / 1 |

recall@5 theo nhóm:

| Cấu hình | fact_single (18) | summary (8) | reasoning (8) | multi_hop (6) | exact_term (8) | no_diacritics (5) |
|---|---|---|---|---|---|---|
| C 800/100 | 0,94 | 0,75 | 0,75 | 0,83 | 1,00 | 0,40 |
| F, có header | 0,94 | 0,88 | 0,88 | 0,75 | 1,00 | 0,60 |
| F, không header | 0,94 | 0,88 | 0,88 | 0,75 | 1,00 | 0,60 |
| C 1536/100 | 0,94 | 1,00 | 0,88 | 0,75 | 1,00 | 0,80 |

Các câu thay đổi khi chuyển từ C sang F:

- F tìm thêm được 2 câu: "4 mo-men cua phan phoi cho biet nhung gi" (từ hạng 9 lên hạng 1) và câu về p-value khi dò nhiều siêu tham số (từ ngoài top 20 lên hạng 1).
- F mất nửa điểm ở `mh-006`, câu multi-hop về quy tắc dây chuyền: một trong hai đoạn evidence rơi khỏi top 5.
- hit@4 tăng 3 câu: F đưa thêm 4 câu vào top 4 và đẩy 1 câu ra ("Is KL divergence symmetric?", từ hạng 3 xuống hạng 5). Trong 4 câu được thêm, 2 câu vốn đã đứng hạng 5 với C ("weight decay" và câu về ma trận xoay R(θ)).
- Ở hạng 1, F thắng 4 câu và thua 5 câu. Các câu thua đều là câu mà C đã xếp chunk đúng ở hạng 1, còn F xếp chunk cha đúng ở hạng 2 hoặc 3.

Tỉ lệ từ chối không đổi giữa C và F: từ chối đúng 5/8 câu `not_in_docs`, từ chối nhầm 2/48 câu có đáp án. Tỉ lệ câu còn evidence trong prompt sau ngưỡng là 85% với C và 88% với F.

Chi phí: embed 1952 chunk con mất khoảng 60 s trên GPU (C chỉ có 780 chunk). Rerank mất khoảng 600 ms mỗi câu, so với 370 ms của C, vì chunk cha dài hơn. bge-reranker chỉ đọc 512 token cho mỗi cặp (câu hỏi, chunk), nên 6 trong 435 chunk cha bị cắt bớt phần cuối khi chấm điểm. Phần bị cắt chỉ ảnh hưởng điểm rerank, chunk cha vẫn vào prompt nguyên vẹn.

### 2. Header của chunk con

Hai bản F có cùng recall@5 (0,906), không câu nào thắng hay thua ở recall@5. Bản không header có MRR cao hơn 0,008 và recall@1 cao hơn 1 câu. Mức chênh này nhỏ hơn nhiều so với ngưỡng nhiễu, nên dữ liệu không ủng hộ bên nào. Ở lean-rag, bản không header hơn 0,055 MRR. Có thể vì chunk con của MiniRag đã khớp tốt nhờ Qwen3 và reranker đọc chunk cha có header, nên dòng header ở chunk con không còn tác dụng nhiều.

### 3. MMR (λ = 0,7)

| Cấu hình | recall@5 | MRR@4 | Câu có top 4 đổi thứ tự hoặc thành phần |
|---|---|---|---|
| C | 0,875 → 0,875 | 0,717 → 0,717 | 24/48 |
| F | 0,906 → 0,906 | 0,745 → 0,741 | 15/48 |

MMR đổi top 4 ở khá nhiều câu nhưng không làm mất hay thêm evidence nào. Độ giống nhau giữa hai chunk liền kề chỉ khoảng 0,13 (Jaccard trung bình với C, cao nhất 0,34), vì overlap 100 ký tự là nhỏ so với 800 ký tự. Corpus này vì vậy gần như không có chunk gần trùng để MMR loại bỏ. MMR chủ yếu đẩy chunk thứ hai của cùng một mục xuống, để nhường chỗ cho một mục khác.

### 4. Chunk lân cận

| Cấu hình | recall@5 | Câu có ít nhất một chunk được ghép | Chunk được ghép trung bình mỗi câu | Ký tự trong top 4 |
|---|---|---|---|---|
| C | 0,875 → 0,875 | 23/48 | 0,52 | 3231 → 3504 |
| F | 0,906 → 0,906 | 8/48 | 0,17 | 5074 → 5310 |

Chỉ số retrieval không đổi, đúng như dự đoán: mọi evidence đã nằm gọn trong một chunk, nên ghép thêm chữ không làm một câu trượt thành trúng. Lợi ích nếu có sẽ nằm ở câu trả lời, nên cần chế độ đầy đủ để đo (mục 5). F ít cần ghép hơn C vì chunk cha cắt theo mục và hiếm khi bị cắt giữa câu.

### 5. Chế độ đầy đủ trên một phần golden set

Chế độ đầy đủ sinh câu trả lời bằng gemma4 (Ollama) rồi chấm bằng judge của trang 06, cũng chạy bằng gemma4. Mỗi câu mất khoảng 60 s, nên mình chỉ chạy 22 câu thuộc ba nhóm mà ngữ cảnh rộng có thể giúp nhiều nhất: `summary` (8), `reasoning` (8) và `multi_hop` (6). Golden set không có chỉ số "correctness" riêng. Gần nhất với nó là relevance của judge: judge so câu trả lời với đáp án mẫu và cho 0, 0,5 hoặc 1.

```bash
python eval/eval_cli.py --category summary,reasoning,multi_hop
python eval/eval_cli.py --category summary,reasoning,multi_hop --strategy F
python eval/eval_cli.py --category summary,reasoning,multi_hop --neighbours
```

| Cấu hình | hit@4 | Faithfulness | Relevance | Từ chối nhầm | Trích dẫn hợp lệ | Ký tự trong top 4 | Sinh câu trả lời (s/câu) |
|---|---|---|---|---|---|---|---|
| C 800/100 | 0,773 | 0,977 | 0,795 | 3/22 | 0,899 | 3250 | 23,2 |
| F, có header | 0,909 | 1,000 | 0,864 | 2/22 | 0,808 | 5174 | 26,9 |
| C 800/100 + chunk lân cận | 0,773 | 1,000 | 0,818 | 2/22 | 0,829 | 3511 | 22,0 |

So từng câu với C:

- F tăng relevance ở 3 câu và giảm ở 1 câu. Ba câu tăng là "4 mo-men cua phan phoi cho biet nhung gi" (C từ chối, F trả lời đúng), câu về p-value khi dò nhiều siêu tham số, và câu về ma trận xoay R(θ). Câu giảm là `mh-006` về quy tắc dây chuyền. Cả bốn câu đều trùng với các câu mà retrieval của F thắng hoặc thua ở mục 1. Phần tăng ở câu trả lời vì vậy không phải một tín hiệu mới, mà chính là 2 đến 3 câu retrieval kia đi tiếp tới câu trả lời.
- Chunk lân cận đổi đúng 1 câu: câu "4 mo-men" chuyển từ từ chối sang trả lời được một nửa, dù evidence vẫn không có trong prompt. Faithfulness của câu ma trận xoay cũng tăng từ 0,5 lên 1. Với một lần chạy LLM cho mỗi cấu hình, mức thay đổi này chưa tách được khỏi độ dao động của gemma4.
- Tỉ lệ trích dẫn hợp lệ giảm với F (0,899 xuống 0,808) và với chunk lân cận (0,829). Bước kiểm tra trích dẫn của trang 05 so từ của câu trả lời với từ của nguồn được trích. Nguồn dài hơn thì có thêm câu được trích tới nhưng điểm khớp từ thấp hơn. Mình chưa đọc tay từng câu để biết đây là lỗi trích dẫn thật hay chỉ là giới hạn của cách kiểm tra.

Mỗi cấu hình chỉ chạy một lần, nên chưa đo được nhiễu của chế độ đầy đủ. Trên 22 câu, mỗi câu chiếm 0,045 relevance. Mức +0,069 của F tương đương khoảng 1,5 câu.

## Kết luận

1. **F không vượt C quá mức nhiễu, nên cấp 4 chưa đạt điều kiện "xong" của plan.** recall@5 tăng từ 0,875 lên 0,906 (+0,031, tức 2 câu thắng và 1 câu thua), thấp hơn ngưỡng 0,04. Ở hạng 1, F thắng 4 câu và thua 5 câu, recall@1 còn giảm nhẹ (0,604 xuống 0,594). Trên 22 câu ở chế độ đầy đủ, relevance tăng từ 0,795 lên 0,864, nhưng phần tăng đến từ đúng các câu mà retrieval đã thắng, và chưa đo được nhiễu của LLM.
2. **Phần lớn lợi ích của F đến từ đơn vị lớn hơn, không đến từ việc tìm bằng chunk con.** Top 4 của F dài hơn top 4 của C khoảng 57% (5074 so với 3231 ký tự). Khi so ở cùng kích thước prompt (5000 ký tự), C 800/100 giữ được 0,896 evidence, còn F chỉ được 0,854. Chạy C với chunk 1536 ký tự, tức cùng cỡ với chunk cha của F, cho kết quả tốt hơn F ở mọi chỉ số retrieval: recall@5 0,927, MRR 0,821, recall@1 0,708 (6 câu thắng, 1 câu thua ở hạng 1 so với C 800). Tăng chunk cha lên 3072 ký tự thì F còn kém hơn (recall@5 0,875).
3. **Header của chunk con không tạo khác biệt** (giả thuyết 2 chưa được xác nhận). Hai bản F có cùng recall@5, và bản không header chỉ hơn 1 câu ở hạng 1. F giữ header để giống chunk của C.
4. **MMR không có tác dụng đo được trên corpus này** (giả thuyết 3 không đúng ở đây). MMR đổi top 4 ở 24/48 câu nhưng không làm mất hay thêm evidence nào, vì các chunk liền kề chỉ giống nhau khoảng 13% về từ.
5. **Chunk lân cận không làm hại retrieval** và chỉ thêm khoảng 8% chữ vào prompt với C. Ở chế độ đầy đủ, có 1 câu tốt lên, nhưng con số này nằm trong độ dao động của một lần chạy (giả thuyết 4 chưa kiểm chứng được).

**Quyết định:**

- Mặc định vẫn là **chiến lược C, 800/100**. F không thắng quá mức nhiễu, rerank chậm hơn khoảng 60% (600 ms so với 370 ms mỗi câu), cần embed nhiều chunk gấp 2,5 lần, và kém C khi so ở cùng kích thước prompt.
- F được giữ làm một lựa chọn trên trang 02 đến 08 và trong `eval_cli --strategy F`. Ở các trang có rerank (04 đến 08), chunk con được đổi sang chunk cha trước khi rerank. Trang 03 vẫn hiện chunk con, vì đó là thứ hybrid search thật sự tìm.
- MMR và chunk lân cận **tắt theo mặc định**. Cả hai bật được bằng `--mmr 0.7` và `--neighbours` trong `eval_cli`. Hàm `retrieve_with_threshold` của trang 05 (trang 06 và chế độ đầy đủ của `eval_cli` gọi lại hàm này) cũng nhận hai tuỳ chọn đó. Giao diện các trang chưa có ô bật tắt cho MMR và chunk lân cận.

## Việc tiếp theo

- Thử đổi kích thước mặc định của C lên 1200 hoặc 1536 ký tự, như một bước riêng. Retrieval tốt lên rõ (MRR +0,06 đến +0,10), nhưng prompt dài hơn 30% đến 60%, và rerank chậm hơn tương ứng. Cần chạy chế độ đầy đủ trên cả 48 câu, mỗi cấu hình ít nhất hai lần, để biết câu trả lời có tốt lên thật không trước khi đổi.
- Đo nhiễu của chế độ đầy đủ (chạy cùng cấu hình hai lần), rồi mới dùng relevance để chốt các quyết định kiểu này.
- Đọc tay các câu có trích dẫn không hợp lệ với F, để biết bước kiểm tra trích dẫn của trang 05 có cần sửa cho chunk dài không.
