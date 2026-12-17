# Lab 05. Hybrid search trong Qdrant và cách tách từ tiếng Việt

Ngày đo: 17/12/2026. Lab này làm cấp 5 của [UPGRADE_PLAN_vi.md](../UPGRADE_PLAN_vi.md). Số "trước" là hybrid chạy bằng Python (BM25 của `rank_bm25` gộp với vector bằng RRF), cấu hình mặc định sau cấp 4 trong [04-chunking.md](04-chunking.md).

## Giả thuyết

1. Đưa phần từ khoá vào Qdrant (sparse vector có modifier IDF, gộp bằng RRF trong Query API) cho điểm ít nhất bằng bản Python, vì cả hai dùng cùng hàm `tokenize()` và cùng phép RRF.
2. RRF có trọng số giúp được từng loại câu hỏi: nghiêng về từ khoá thì câu `exact_term` lên hạng cao hơn, nghiêng về vector thì câu hỏi viết đầy đủ (`fact_single`) lên hạng cao hơn.
3. Tách từ bằng `pyvi` hoặc `underthesea` cho token sát nghĩa hơn bigram âm tiết, nên phần từ khoá tìm tốt hơn và index nhỏ hơn.
4. Lọc theo chương ngay trong query luôn trả về đủ k kết quả, còn lọc sau khi có kết quả thì có thể thiếu.

## Cách làm

### Pipeline mới

| Thành phần | Cách làm |
|---|---|
| Collection | `vector_db.get_or_build_hybrid_store()` tạo collection `hybrid_<vân tay>`. Mỗi point có vector dense (không tên) và một sparse vector tên `keywords`. Vân tay gồm tập chunk, embedding model, tên tokenizer và cách tính giá trị sparse. Vector dense lấy lại từ cache embedding `emb_...`, nên xây collection cho 780 chunk của C chỉ mất khoảng 0,5 s. |
| Sparse vector | Mỗi token của `rag_lib.tokenize()` (kể cả bigram) được băm bằng blake2b thành số nguyên 32 bit. Câu hỏi dùng giá trị là số lần token xuất hiện. Chunk có hai cách tính, chọn bằng `--sparse-values`: `count` (số lần xuất hiện, đúng như plan) và `bm25` (phần tần suất của BM25 với k1 = 1,5 và b = 0,75, tính sẵn từ số lần xuất hiện và độ dài chunk, giống `rank_bm25`). |
| IDF | Collection bật `modifier=IDF` cho sparse vector, nên Qdrant tự tính IDF trên toàn collection. Công thức của Qdrant là ln(1 + (N − n + 0,5) / (n + 0,5)), luôn dương. `rank_bm25` dùng ln((N − n + 0,5) / (n + 0,5)) và lấy sàn khi IDF âm, nên hai bên chỉ lệch nhau ở token rất phổ biến. |
| Query | `QdrantHybridStore.hybrid_search()` gửi một lần `query_points`: một `prefetch` dense và một `prefetch` sparse, mỗi cái có limit bằng số ứng viên (20 với C, 60 chunk con với F), rồi gộp bằng `RrfQuery`. Limit cuối bằng limit của prefetch, nên điều kiện "limit của prefetch ≥ limit cuối" luôn đúng. |
| RRF | Qdrant tính 1 / (k + hạng − 1) với hạng đếm từ 1, còn `rag_lib` tính 1 / (k + hạng). Code gửi k + 1 cho Qdrant để hai bên ra cùng một con số. RRF có trọng số dùng công thức của Qdrant cho cả hai backend: 1 / (k + hạng / w). |
| Lọc theo chương | Payload có trường `chapter`, là thư mục chứa file, ví dụ `chapter 04 - statistics`. Bộ lọc nằm trong cả hai prefetch và ở query ngoài cùng, nên Qdrant chỉ xét point của chương đó ngay khi tìm. Trên server, code tạo payload index kiểu keyword cho `chapter`. |
| Strategy F | Collection hybrid chứa chunk con, đúng như bản Python. Kết quả trả về vẫn mang `parent_text` trong metadata, nên `to_parents()` đổi sang chunk cha như cũ. |

Về môi trường: Qdrant server trong Docker (bản 1.20.3) không tạo được collection mới vì thư mục lưu trữ của nó đã bị xoá, nên mọi collection hybrid được lưu bằng local mode (`qdrant_local/`). `qdrant-client` 1.20.1 hỗ trợ đủ sparse vector, modifier IDF và RRF có trọng số trong local mode, nên phép gộp có trọng số vẫn chạy "trong Qdrant" chứ không phải tự viết ở client. Code vẫn có đường dự phòng: nếu server cũ hơn 1.17 từ chối RRF có trọng số, `hybrid_search()` lấy hai danh sách rồi gộp ở client bằng chính hàm RRF của `qdrant-client`. Lab này không gặp trường hợp đó (`config.fusion` trong mọi lần chạy đều là `qdrant`).

### Lệnh chạy

```bash
python eval/eval_cli.py --retrieval-only --reranker none --search bm25                     # chỉ từ khoá, Python
python eval/eval_cli.py --retrieval-only --reranker none --search bm25 --hybrid-backend qdrant --sparse-values count
python eval/eval_cli.py --retrieval-only --reranker none --hybrid-backend qdrant          # hybrid, không rerank
python eval/eval_cli.py --retrieval-only --hybrid-backend qdrant                          # hybrid + rerank
python eval/eval_cli.py --retrieval-only --reranker none --hybrid-backend qdrant --rrf-weights 0.7,0.3
python eval/eval_cli.py --retrieval-only --reranker none --hybrid-backend qdrant --tokenizer pyvi
python eval/eval_cli.py --retrieval-only --strategy F --hybrid-backend qdrant
python eval/eval_cli.py --retrieval-only --reranker none --hybrid-backend qdrant --chapter "chapter 05 - probability"
```

Mọi lần chạy dùng mặc định của cấp 3 và 4: embedding `Qwen/Qwen3-Embedding-0.6B`, strategy C 800/100, 20 ứng viên, RRF k = 60, reranker `BAAI/bge-reranker-v2-m3` (khi bật), k = 4, ngưỡng 0,1 và sàn 0,03. Kết quả nằm trong `eval_runs/cli_*_l5-*.json`. Theo plan, mình đo cả khi tắt reranker, vì reranker chấm lại toàn bộ 20 ứng viên và che mất phần lớn khác biệt của bước gộp. Ngưỡng nhiễu vẫn là khoảng 2 câu, tức 0,04 recall@5 trên 48 câu được chấm.

## Số đo

### 1. Qdrant so với Python (5.1)

| Cấu hình | recall@1 | recall@5 | recall@10 | MRR@4 | nDCG@10 | ms/câu |
|---|---|---|---|---|---|---|
| Chỉ từ khoá, Python (`rank_bm25`) | 0,469 | 0,750 | 0,854 | 0,604 | 0,670 | 3,9 |
| Chỉ từ khoá, Qdrant, giá trị `count` | 0,490 | 0,698 | 0,812 | 0,615 | 0,658 | 27,1 |
| Chỉ từ khoá, Qdrant, giá trị `bm25` | 0,448 | 0,750 | 0,854 | 0,604 | 0,670 | 17,7 |
| Hybrid không rerank, Python | 0,438 | 0,885 | 0,917 | 0,656 | 0,719 | 28,4 |
| Hybrid không rerank, Qdrant `count` | 0,417 | 0,854 | 0,896 | 0,639 | 0,694 | 58,5 |
| Hybrid không rerank, Qdrant `bm25` | 0,438 | 0,906 | 0,917 | 0,655 | 0,718 | 56,0 |
| Hybrid + rerank, Python | 0,604 | 0,875 | 0,917 | 0,717 | 0,776 | 31,3 |
| Hybrid + rerank, Qdrant `count` | 0,604 | 0,896 | 0,917 | 0,724 | 0,777 | 61,2 |
| Hybrid + rerank, Qdrant `bm25` | 0,604 | 0,875 | 0,917 | 0,717 | 0,776 | 64,8 |

Cột ms/câu là thời gian của tầng 1 (vector + từ khoá + gộp), chưa tính rerank. Bản Python cũng tìm vector trong Qdrant local mode, nên phần chênh lệch là chi phí của sparse search và phép gộp.

- **Giá trị `count` thua BM25 ở phần từ khoá.** Khi chỉ tìm bằng từ khoá, `count` mất 0,052 recall@5 (khoảng 2,5 câu), chủ yếu ở `exact_term` (1,000 xuống 0,875) và `fact_single` (0,778 xuống 0,667). Lý do là điểm của `count` là TF × IDF: chunk lặp lại một từ nhiều lần được cộng điểm gần như tuyến tính, và chunk dài không bị phạt. Khi gộp hybrid, `count` vẫn thua 0,031 recall@5 nếu tắt reranker.
- **Giá trị `bm25` cho đúng điểm của Python.** recall@5, recall@10, MRR và nDCG@10 giống bản Python đến chữ số thứ ba. recall@1 thấp hơn 1 câu, do IDF khác công thức nên vài chunk có điểm sát nhau đổi chỗ. Trong hybrid không rerank, Qdrant hơn Python 1 câu ở recall@5 (0,906 so với 0,885). Khi bật reranker, hai bên giống nhau ở mọi chỉ số, kể cả tỉ lệ từ chối (`not_in_docs` 5/8, câu trả lời được 2/48).
- **Local mode chậm hơn khoảng 2 lần** (56 ms so với 28 ms mỗi câu). Local mode là bản Qdrant viết bằng Python bên trong `qdrant-client`, nó duyệt sparse vector của từng point. Mình chưa đo được trên server thật vì server hiện không tạo được collection mới.

### 2. Strategy F trên Qdrant

| Cấu hình | recall@1 | recall@5 | recall@10 | MRR@4 | nDCG@10 |
|---|---|---|---|---|---|
| F, không rerank, Python | 0,625 | 0,906 | 0,927 | 0,767 | 0,803 |
| F, không rerank, Qdrant `bm25` | 0,625 | 0,906 | 0,927 | 0,767 | 0,804 |
| F + rerank, Python | 0,594 | 0,906 | 0,938 | 0,745 | 0,796 |
| F + rerank, Qdrant `bm25` | 0,594 | 0,906 | 0,938 | 0,745 | 0,796 |

F chạy được trên Qdrant mà không cần quay về bản Python. Collection hybrid của F chứa 1952 chunk con, kết quả được đổi sang 435 chunk cha trước khi rerank, và mọi chỉ số giống bản Python.

### 3. RRF có trọng số (5.2)

Trọng số ghi theo thứ tự dense / sparse. Bảng dùng Qdrant với giá trị `bm25`.

| Trọng số | Rerank | recall@1 | recall@5 | MRR@4 | `exact_term` MRR (8 câu) | `fact_single` MRR (18 câu) |
|---|---|---|---|---|---|---|
| 1 / 1 | không | 0,438 | 0,906 | 0,655 | 0,573 | 0,648 |
| 0,7 / 0,3 | không | 0,438 | 0,906 | 0,653 | 0,771 | 0,602 |
| 1 / 0,5 | không | 0,438 | 0,885 | 0,656 | 0,708 | 0,611 |
| 0,3 / 0,7 | không | 0,479 | 0,896 | 0,675 | 0,542 | 0,718 |
| 0,5 / 1 | không | 0,458 | 0,896 | 0,665 | 0,542 | 0,690 |
| 1 / 1 | có | 0,604 | 0,875 | 0,717 | 0,792 | 0,843 |
| 0,7 / 0,3 | có | 0,604 | 0,875 | 0,717 | 0,792 | 0,843 |
| 1 / 0,5 | có | 0,604 | 0,875 | 0,717 | 0,792 | 0,843 |
| 0,3 / 0,7 | có | 0,604 | 0,896 | 0,717 | 0,792 | 0,843 |
| 0,5 / 1 | có | 0,604 | 0,875 | 0,717 | 0,792 | 0,843 |

Golden set không có tag `general`, nên mình dùng nhóm `fact_single` (câu hỏi viết đầy đủ) để đối chiếu với `exact_term`. recall@5 của `exact_term` là 1,000 ở mọi cặp, nên bảng chỉ so MRR.

- **Khi tắt reranker, trọng số đổi hạng theo hướng ngược với giả thuyết 2.** Giảm trọng số phía sparse (0,7 / 0,3 hoặc 1 / 0,5) làm MRR của `exact_term` tăng, còn giảm trọng số phía dense (0,3 / 0,7 hoặc 0,5 / 1) làm MRR của `fact_single` tăng.
- **Lý do nằm ở công thức 1 / (k + hạng / w) của Qdrant.** Trọng số nhỏ không làm cả danh sách nhẹ đi đều nhau, mà kéo giãn các hạng của danh sách đó. Với k = 60 và w = 0,3, hạng 1 chỉ mất 4% điểm (1/63,3 so với 1/61), hạng 5 mất 15%, còn hạng 20 mất 37%. Danh sách có trọng số nhỏ vì vậy chỉ còn "tin" mấy chunk đầu của nó. Mình kiểm tra từng câu và thấy đúng như vậy. Với "ma tran Toeplitz" và "C(8, 3)", chunk chứa evidence đứng hạng 1 ở sparse nhưng chỉ hạng 2 hoặc 3 ở dense, còn chunk sai đứng hạng 1 ở dense và hạng 2 ở sparse. Trọng số sparse 0,3 làm khoảng cách giữa hạng 1 và hạng 2 của sparse lớn hơn, nên chunk đúng lên đầu. Với "Beta(2, 2)", chunk đúng đứng hạng 1 ở sparse và hạng 12 ở dense, và nó lên từ ngoài top 3 vào hạng 2. Ngược lại, với "Is KL divergence symmetric?" và "phan ky KL co doi xung khong", chunk đúng đứng hạng 1 ở dense, nên trọng số dense 0,3 mới giữ được nó ở đầu.
- **Mức thay đổi nhỏ.** MRR của `exact_term` tăng 0,2 nghĩa là khoảng 2 câu lên từ hạng 2 lên hạng 1. Không cặp nào hơn 1 / 1 ở cả hai nhóm cùng lúc: cặp tốt cho `exact_term` thì kém hơn cho `fact_single`, và ngược lại.
- **Khi bật reranker, trọng số không còn tác dụng.** MRR giống hệt nhau ở cả 5 cặp. Chỉ có 0,3 / 0,7 đưa thêm 1 câu vào top 5 (0,896), thấp hơn ngưỡng nhiễu. Reranker chấm lại cả 20 ứng viên, còn trọng số chỉ đổi thứ tự trong 20 ứng viên đó và hiếm khi đổi thành phần.
- Bản Python với cùng trọng số 0,7 / 0,3 (không rerank) cho recall@5 0,885 và MRR 0,639, chênh với Qdrant 1 câu. Phép gộp có trọng số của hai backend vì vậy khớp nhau, phần chênh đến từ IDF như ở mục 1.

### 4. Bigram âm tiết hay tách từ (5.3)

Mình so 6 cách tách cho phần từ khoá, đều chạy trên Qdrant với giá trị `bm25`:

- `syllable`: chỉ âm tiết, không thêm cặp (đối chứng).
- `bigram`: âm tiết và mọi cặp âm tiết liền nhau, tức `tokenize()` hiện tại.
- `pyvi`, `underthesea`: âm tiết và các từ nhiều âm tiết mà bộ tách từ tìm được, ví dụ "xác suất", "điều kiện". Từ nhiều âm tiết được viết với dấu cách giống bigram, nên khi hai cách đồng ý thì chúng sinh ra cùng một token.
- `pyvi-words`, `underthesea-words`: chỉ các từ của bộ tách từ. "xác suất" không còn bị tách thành "xác" và "suất".

Cả hai bộ tách từ chạy trên văn bản gốc (đã chuẩn hoá NFC, giữ chữ hoa), rồi mới chuyển về chữ thường.

| Tokenizer | Từ vựng của corpus | Token mỗi chunk | Tách 780 chunk | Chỉ từ khoá: recall@5 / MRR@4 | Hybrid không rerank: recall@1 / recall@5 / MRR@4 | Hybrid + rerank: recall@5 / MRR@4 |
|---|---|---|---|---|---|---|
| syllable | 2389 | 156 | 0,02 s | 0,719 / 0,606 | 0,396 / 0,865 / 0,613 | 0,896 / 0,722 |
| **bigram** (mặc định) | 38435 | 310 | 0,02 s | **0,750** / 0,604 | 0,438 / **0,906** / 0,655 | 0,875 / 0,717 |
| pyvi | 3924 | 187 | 0,46 s | 0,740 / 0,583 | 0,385 / 0,875 / 0,609 | 0,875 / 0,717 |
| underthesea | 5263 | 189 | 2,22 s | 0,719 / 0,590 | 0,396 / 0,885 / 0,618 | 0,875 / 0,717 |
| pyvi-words | 3380 | 127 | 0,45 s | 0,729 / 0,580 | 0,448 / 0,896 / 0,656 | 0,875 / 0,724 |
| underthesea-words | 4661 | 121 | 2,22 s | 0,719 / 0,585 | **0,521** / 0,875 / **0,693** | 0,885 / 0,724 |

- **Khi chỉ tìm bằng từ khoá, bigram vẫn đứng đầu**, nhưng cách biệt nằm trong nhiễu: bigram 0,750, các cách tách từ từ 0,719 đến 0,740, tức kém 0,5 đến 1,5 câu. Thêm cặp âm tiết giúp hơn chỉ dùng âm tiết 1,5 câu. Thêm từ của `pyvi` giúp được 1 câu, còn từ của `underthesea` không giúp gì.
- **Tách từ không làm điểm tốt hơn bigram trong hybrid.** recall@5 nằm trong khoảng 0,865 đến 0,906, chênh nhau tối đa 2 câu. Riêng `underthesea-words` có recall@1 cao hơn bigram 4 câu (0,521 so với 0,438) và MRR cao hơn 0,038 khi tắt reranker. Đây là khác biệt duy nhất vượt ngưỡng nhiễu trong lab này, nhưng nó không xuất hiện khi chỉ tìm bằng từ khoá (MRR 0,585, thấp hơn bigram), và biến mất khi bật reranker (recall@1 0,604 ở mọi tokenizer). Mình đoán danh sách từ khoá của `underthesea-words` ngắn và "sạch" hơn, nên khi gộp nó ít đẩy chunk sai lên trên chunk mà vector đã xếp đúng. Lab này chưa kiểm chứng điều đó.
- **Bigram làm index lớn hơn nhiều.** Từ vựng của bigram lớn gấp 7 đến 10 lần các cách tách từ (38435 so với 3380 đến 5263), và mỗi chunk có gấp đôi số token. Với Qdrant, điều này làm sparse vector dài hơn, nhưng với 780 chunk thì chưa đáng kể.
- **Tách từ chậm hơn.** `pyvi` mất 0,46 s và `underthesea` mất 2,2 s cho 780 chunk, trong khi bigram chỉ mất 0,02 s. Mỗi câu hỏi cũng phải chạy bộ tách từ một lần.
- **Bộ tách từ làm vỡ mã và công thức.** `pyvi` tách "e-42" thành "e", "-", "42", nên `pyvi-words` mất token "e-42". `underthesea` lại ghép "mã e-42" thành một từ. Các bản giữ âm tiết (`pyvi`, `underthesea`) không bị ảnh hưởng vì âm tiết vẫn được tách bằng regex của `tokenize()`.

### 5. Lọc theo chương (5.4)

Mình chọn ra 45 câu được chấm có toàn bộ evidence nằm trong một chương, rồi so ba cách cho mỗi câu, với k = 5, hybrid trên Qdrant và không rerank.

| Chương | Số câu | recall@5, không lọc | recall@5, lọc trong query | recall@5, lọc sau | Số chunk còn lại khi lọc sau (trên 5) |
|---|---|---|---|---|---|
| chapter 02 - matrices | 9 | 0,944 | 0,944 | 0,944 | 4,9 |
| chapter 03 - calculus | 9 | 1,000 | 1,000 | 1,000 | 4,7 |
| chapter 04 - statistics | 13 | 0,769 | 0,769 | 0,769 | 4,1 |
| chapter 05 - probability | 14 | 1,000 | 1,000 | 1,000 | 4,8 |
| Tất cả | 45 | 0,922 | 0,922 | 0,922 | 4,6 |

- Lọc trong query luôn trả về đủ 5 chunk, và mọi chunk đều thuộc chương đã chọn (script kiểm tra từng kết quả). Lọc sau trung bình chỉ còn 4,6 chunk, với chương 04 còn 4,1 chunk.
- Recall không đổi, vì bốn chương của corpus nói về bốn chủ đề khác nhau: top 5 khi không lọc đã gần như toàn chunk của đúng chương. Giả thuyết 4 đúng về số kết quả, nhưng trên corpus này lọc không làm tìm tốt hơn. Bộ lọc sẽ có ích hơn khi nhiều chương dùng chung thuật ngữ, và nhất là khi dùng cho phân quyền: chunk của chương bị cấm không bao giờ ra khỏi Qdrant.
- `eval_cli --chapter "chapter 05 - probability"` trên cả golden set cho recall@5 0,302 và cả 180 chunk trong top 3 của 60 câu đều thuộc chương 05. Con số này thấp vì phần lớn câu hỏi nói về chương khác, nên chỉ dùng nó để kiểm tra bộ lọc chứ không để so điểm.

## Kết luận

1. **Hybrid trên Qdrant đạt điểm bằng bản Python, nên cấp 5 đạt điều kiện "xong".** Với giá trị sparse `bm25`, hai bản giống nhau ở mọi chỉ số khi bật reranker (recall@5 0,875, MRR 0,717), và Qdrant hơn 1 câu khi tắt reranker (0,906 so với 0,885). Strategy F cũng cho điểm giống hệt trên hai backend.
2. **Giá trị sparse mặc định là `bm25`, không phải số lần xuất hiện như plan viết.** Số lần xuất hiện nhân IDF là TF-IDF, kém BM25 khoảng 2,5 câu khi chỉ tìm bằng từ khoá. Giá trị `bm25` vẫn tính từ số lần xuất hiện, chỉ thêm phần bão hoà và phạt chunk dài, còn IDF vẫn do Qdrant tính. `--sparse-values count` vẫn còn để so sánh.
3. **Trọng số RRF được chọn là 1 / 1, tức RRF thường.** Không cặp nào tốt hơn ở cả `exact_term` lẫn `fact_single`, và khi bật reranker cả 5 cặp cho MRR như nhau. Cần nhớ rằng với Qdrant, trọng số nhỏ không có nghĩa là "tin danh sách đó ít hơn" mà là "chỉ tin mấy hạng đầu của nó". Trọng số chỉ đáng thử lại nếu pipeline bỏ reranker.
4. **Phần từ khoá giữ bigram âm tiết.** Bigram tìm tốt nhất khi chỉ dùng từ khoá, chạy nhanh hơn 20 đến 100 lần so với bộ tách từ, và giữ nguyên mã như "e-42". Các cách tách từ không thắng bigram quá mức nhiễu ở recall@5. Riêng `underthesea-words` có recall@1 cao hơn 4 câu khi tắt reranker, nhưng lợi ích này mất khi bật reranker. Đây là kết quả đáng ghi lại vì mình chưa thấy nghiên cứu nào so trực tiếp hai cách này.
5. **Các trang 04 đến 08 và `eval_cli` vẫn mặc định dùng hybrid bằng Python.** Hai backend cho cùng điểm, nhưng local mode chậm hơn khoảng 2 lần, và server Docker hiện không tạo được collection mới. Muốn chuyển thì chỉ cần `--hybrid-backend qdrant` trong `eval_cli`, hoặc gọi `vector_db.get_or_build_hybrid_store()` ở các trang. Trang 03 có thêm bước 7 để xem hybrid trong Qdrant, chọn trọng số và lọc theo chương, đặt cạnh bản Python.

## Việc còn lại

- Đo lại tốc độ trên Qdrant server thật sau khi tạo lại container (xem mục Troubleshooting của README). Server tính sparse search bằng Rust, nên khả năng sẽ nhanh hơn local mode nhiều.
- Nếu sau này bỏ reranker (ví dụ để chạy trên CPU yếu), cần đo lại trọng số RRF và `underthesea-words`, vì đó là hai chỗ có khác biệt khi không rerank.
