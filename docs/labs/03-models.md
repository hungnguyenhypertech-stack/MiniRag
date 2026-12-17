# Lab 03. Embedding model, reranker và ngưỡng điểm rerank

Ngày đo: 16/12/2026. Lab này làm cấp 3 của [UPGRADE_PLAN_vi.md](../UPGRADE_PLAN_vi.md). Số "trước" lấy từ [00-baseline.md](00-baseline.md).

## Giả thuyết

1. Embedding model lớn hơn e5-small (bge-m3, Qwen3-Embedding-0.6B, AITeamVN/Vietnamese_Embedding) sẽ tìm đúng chunk nhiều hơn, rõ nhất ở câu tiếng Anh và câu không dấu.
2. `BAAI/bge-reranker-v2-m3` sẽ xếp chunk đúng lên cao hơn reranker mmarco hiện tại.
3. Nếu điểm rerank của chunk đầu quá thấp thì câu hỏi gần như chắc chắn không có trong tài liệu. Khi đó app có thể từ chối luôn mà không cần gọi LLM.
4. Model lớn hơn sẽ chậm hơn và tốn RAM hơn. Câu hỏi là chậm và tốn bao nhiêu.

## Cách làm

- Pipeline giữ nguyên như baseline: chiến lược C 800/100 (780 chunk), hybrid search với 20 ứng viên, k = 4. Mỗi lần chạy chỉ đổi embedding model hoặc reranker.
- Mỗi embedding model được đo ở bốn mức: chỉ vector, hybrid không rerank, hybrid + mmarco, hybrid + bge-reranker-v2-m3. Mức "chỉ vector" tách riêng được tác động của embedding model, vì reranker sắp xếp lại khá mạnh.
- Golden set là `golden_set_all_vi.json`: 48 câu có evidence để chấm recall và MRR, cộng 8 câu `not_in_docs` để đo tỉ lệ từ chối.
- Lệnh chạy cho một ô trong bảng:

  ```bash
  python eval/eval_cli.py --retrieval-only --embedding BAAI/bge-m3 --search vector --reranker none
  python eval/eval_cli.py --retrieval-only --embedding BAAI/bge-m3 --reranker BAAI/bge-reranker-v2-m3 --sweep
  ```

- Tiền tố của từng model được thêm trong `01_minimal_rag.embedding_prefixes()`. Họ e5 dùng `query:` và `passage:`. Qwen3 chỉ thêm instruction cho câu hỏi: "Given a question about math or machine-learning lessons, retrieve the lesson passages that answer it". bge-m3 và AITeamVN không cần tiền tố.
- Máy đo là Apple M5 16 GB, chạy trên GPU (MPS), với torch 2.15, sentence-transformers 6.3 và transformers 5.27. Thời gian trên CPU được đo riêng bằng cách ép `device="cpu"`.
- Như lab 00, retrieval-only là tất định: chạy lại cấu hình mặc định mới hai lần cho kết quả giống nhau đến từng điểm. Vì vậy mình dùng ngưỡng "khoảng 2 câu" và đếm thắng thua theo cặp.

## Số đo

### 1. Retrieval

Hai cột từ chối dùng ngưỡng đã chọn ở mục 4. "Từ chối đúng" tính trên 8 câu `not_in_docs`, "từ chối nhầm" tính trên 48 câu có đáp án.

| Embedding | Bước 1 | Rerank | recall@1 | recall@5 | recall@10 | MRR@4 | nDCG@10 | Từ chối đúng | Từ chối nhầm |
|---|---|---|---|---|---|---|---|---|---|
| e5-small | vector | không | 0,271 | 0,677 | 0,750 | 0,474 | 0,540 | - | - |
| e5-small | hybrid | không | 0,344 | 0,760 | 0,875 | 0,549 | 0,638 | - | - |
| **e5-small (mặc định cũ)** | hybrid | mmarco | 0,510 | 0,823 | 0,833 | 0,644 | 0,696 | 5/8 | 0/48 |
| e5-small | hybrid | bge-reranker | 0,583 | 0,854 | 0,896 | 0,696 | 0,754 | 5/8 | 2/48 |
| Qwen3-0.6B | vector | không | 0,490 | 0,844 | 0,865 | 0,656 | 0,698 | - | - |
| Qwen3-0.6B | hybrid | không | 0,438 | 0,885 | 0,917 | 0,656 | 0,719 | - | - |
| Qwen3-0.6B | hybrid | mmarco | 0,510 | 0,854 | 0,854 | 0,660 | 0,712 | 4/8 | 0/48 |
| **Qwen3-0.6B (mặc định mới)** | hybrid | bge-reranker | 0,604 | 0,875 | 0,917 | 0,717 | 0,776 | 5/8 | 2/48 |
| bge-m3 | vector | không | 0,344 | 0,771 | 0,875 | 0,516 | 0,623 | - | - |
| bge-m3 | hybrid | không | 0,427 | 0,844 | 0,917 | 0,620 | 0,694 | - | - |
| bge-m3 | hybrid | mmarco | 0,531 | 0,844 | 0,875 | 0,670 | 0,724 | 3/8 | 0/48 |
| bge-m3 | hybrid | bge-reranker | 0,604 | 0,896 | 0,917 | 0,717 | 0,777 | 5/8 | 2/48 |
| AITeamVN | vector | không | 0,365 | 0,844 | 0,885 | 0,562 | 0,650 | - | - |
| AITeamVN | hybrid | không | 0,510 | 0,844 | 0,906 | 0,661 | 0,718 | - | - |
| AITeamVN | hybrid | mmarco | 0,510 | 0,844 | 0,875 | 0,655 | 0,717 | 4/8 | 0/48 |
| AITeamVN | hybrid | bge-reranker | 0,604 | 0,875 | 0,917 | 0,717 | 0,775 | 5/8 | 2/48 |

So theo cặp với mặc định cũ (e5-small + mmarco), tính trên từng câu:

| Cấu hình | recall@5: thắng / thua | Chunk đúng ở hạng 1: thắng / thua |
|---|---|---|
| e5-small + bge-reranker | 3 / 1 | 5 / 1 |
| Qwen3 + mmarco | 2 / 0 | 1 / 1 |
| Qwen3 + bge-reranker | 4 / 1 | 6 / 1 |
| bge-m3 + bge-reranker | 5 / 1 | 6 / 1 |
| AITeamVN + bge-reranker | 4 / 1 | 6 / 1 |

### 2. recall@5 theo nhóm

Ở mức chỉ vector, bảng dưới cho thấy riêng phần đóng góp của embedding model:

| Embedding | fact_single (18) | summary (8) | reasoning (8) | exact_term (8) | multi_hop (6) | cross_lingual (7) | no_diacritics (5) | keyword_only (7) | formula_table (6) |
|---|---|---|---|---|---|---|---|---|---|
| e5-small | 0,89 | 0,50 | 0,62 | 0,38 | 0,75 | 0,71 | 0,40 | 0,43 | 0,83 |
| Qwen3-0.6B | 0,94 | 0,88 | 0,75 | 0,75 | 0,75 | 1,00 | 0,60 | 0,71 | 1,00 |
| bge-m3 | 0,94 | 0,88 | 0,75 | 0,38 | 0,67 | 1,00 | 0,60 | 0,29 | 0,83 |
| AITeamVN | 1,00 | 0,88 | 0,75 | 0,75 | 0,58 | 1,00 | 0,60 | 0,71 | 0,83 |

Còn đây là pipeline đầy đủ (hybrid + rerank), mặc định cũ so với các cấu hình dùng bge-reranker:

| Cấu hình | fact_single | summary | reasoning | exact_term | multi_hop | cross_lingual | no_diacritics | keyword_only | formula_table | metamorphic_kl (3) |
|---|---|---|---|---|---|---|---|---|---|---|
| e5-small + mmarco (cũ) | 0,89 | 0,62 | 0,75 | 1,00 | 0,75 | 0,71 | 0,20 | 1,00 | 1,00 | 0,33 |
| e5-small + bge-reranker | 0,94 | 0,62 | 0,75 | 1,00 | 0,83 | 0,86 | 0,40 | 1,00 | 0,83 | 1,00 |
| Qwen3 + bge-reranker (mới) | 0,94 | 0,75 | 0,75 | 1,00 | 0,83 | 1,00 | 0,40 | 1,00 | 0,83 | 1,00 |
| bge-m3 + bge-reranker | 0,94 | 0,88 | 0,75 | 1,00 | 0,83 | 1,00 | 0,60 | 1,00 | 0,83 | 1,00 |

### 3. Thời gian và RAM

Embedding model (780 chunk; "trọng số" là dung lượng trọng số khi đã nạp vào bộ nhớ):

| Model | Trọng số | Embed cả corpus trên GPU (MPS) | Embed cả corpus trên CPU | Hybrid search mỗi câu (GPU) |
|---|---|---|---|---|
| e5-small | 449 MB (float32) | 4,7 s (6 ms/chunk) | 11 s (15 ms/chunk) | 15 ms |
| Qwen3-0.6B | 1.136 MB (bfloat16) | 48 s (61 ms/chunk); bản float32 mất 108 s | float32: 158 s (203 ms/chunk); bfloat16: khoảng 44 phút (3,4 s/chunk) | 27 đến 33 ms |
| bge-m3 | 2.166 MB (float32) | 47 s (60 ms/chunk) | 90 s (115 ms/chunk) | 24 đến 29 ms |
| AITeamVN | 2.166 MB (float32) | 47 s (61 ms/chunk) | chưa đo; model cùng kiến trúc với bge-m3 | 22 đến 24 ms |

Reranker (20 ứng viên mỗi câu):

| Model | Trọng số | Mỗi câu trên GPU | Mỗi câu trên CPU |
|---|---|---|---|
| mmarco | 449 MB | 0,13 s | 0,30 s |
| bge-reranker-v2-m3, float32 | 2.166 MB | 1,28 đến 1,45 s | 2,35 s |
| bge-reranker-v2-m3, float16 (chỉ trên GPU) | 1.083 MB | 0,37 đến 0,39 s | không dùng |

Bản float16 của bge-reranker cho thứ hạng giống bản float32: mọi chỉ số đều bằng nhau, 59/60 câu giữ nguyên vị trí của chunk đúng, và điểm lệch nhau nhiều nhất 0,0017.

Bộ nhớ GPU mà driver MPS giữ cho cả tiến trình:

| Cấu hình | Bộ nhớ MPS |
|---|---|
| e5-small + mmarco (cũ) | 2,1 GB |
| Qwen3 + bge-reranker float16 (mới) | 3,2 GB |
| Qwen3 + bge-reranker float32 | 4,2 GB |
| bge-m3 + bge-reranker float32 | 5,1 GB |

Peak RSS của tiến trình nằm trong khoảng 0,9 đến 2,4 GB và dao động giữa các lần chạy, nên mình không dùng con số này để so model.

Hai phát hiện khi đo:

- Qwen3-Embedding được lưu ở dạng bfloat16, và transformers nạp đúng kiểu đó. Trên CPU của máy này, bfloat16 chậm hơn float32 khoảng 17 lần, nên embed cả corpus mất khoảng 44 phút. `get_embeddings` vì vậy ép float32 khi máy không có GPU. Trên GPU, model vẫn giữ bfloat16 vì nhanh gấp đôi float32.
- Server Qdrant trong Docker không tạo được collection mới, vì thư mục `qdrant_storage/` mà container mount vào đã không còn trên máy. Các collection cũ của e5-small vẫn đọc được. `vector_db.get_or_build_store` giờ tự lưu tập chunk mới bằng local mode (`qdrant_local/`) khi server báo lỗi, nên các model mới vẫn chạy được.

### 4. Ngưỡng điểm rerank

Luật này nằm trong `rag_lib.apply_rerank_threshold` và được dùng ở trang 04, 05, 06 và `eval_cli.py`:

- Chunk trong top k có điểm dưới **ngưỡng giữ chunk** bị bỏ khỏi prompt.
- Nếu cả top k đều dưới ngưỡng nhưng chunk đầu vẫn trên **mức sàn**, app giữ riêng chunk đầu để tránh từ chối oan.
- Nếu chunk đầu cũng dưới mức sàn, app trả lời "Tài liệu không có thông tin này." và không gọi LLM.

`eval_cli.py --sweep` thử nhiều mức sàn trên điểm đã lưu. Với Qwen3 + bge-reranker (điểm từ 0 đến 1), kết quả như sau:

| Mức sàn | Từ chối đúng (not_in_docs) | Từ chối nhầm (có đáp án) |
|---|---|---|
| 0,001 | 3/8 | 2/48 |
| 0,003 | 4/8 | 2/48 |
| 0,015 đến 0,073 | 5/8 | 2/48 |
| 0,167 | 6/8 | 4/48 |
| 0,354 | 7/8 | 6/48 |
| 0,501 | 8/8 | 7/48 |

Với mmarco (logit), các mức sàn từ −5,05 đến −4,55 từ chối 4/8 câu `not_in_docs` mà không từ chối nhầm câu nào, khi đi cùng Qwen3. Muốn từ chối được 5/8 thì phải từ chối nhầm 3 câu có đáp án.

Ngưỡng giữ chunk chỉ quyết định có bao nhiêu chunk vào prompt. Với bge-reranker, ngưỡng 0,1 giữ trung bình 3,3 trong 4 chunk mà không mất câu nào có evidence trong top 4. Từ ngưỡng 0,3 trở lên thì bắt đầu mất evidence.

Giá trị được chọn (lưu trong `rag_lib.RERANK_THRESHOLDS`):

| Reranker | Ngưỡng giữ chunk | Mức sàn | Từ chối đúng | Từ chối nhầm | Câu có evidence còn trong prompt |
|---|---|---|---|---|---|
| bge-reranker-v2-m3 | 0,1 | 0,03 | 5/8 | 2/48 | 41/48 (không mất câu nào so với khi không dùng ngưỡng) |
| mmarco | −3,0 | −4,8 | 5/8 với e5-small, 4/8 với Qwen3 | 0/48 | 39/48 với e5-small |

Mức sàn được dò trên cả 60 câu. Khi tách theo split, cấu hình mới từ chối đúng 3/5 câu `not_in_docs` ở dev và 2/3 ở holdout. Mỗi split có 1 câu bị từ chối nhầm.

Hai câu bị từ chối nhầm đều là câu không dấu: "co nhung cach lay mau xac suat nao" và "khao sat o trung tam thuong mai ...". bge-reranker cho chunk đầu của chúng điểm gần 0 (0,0003 và 0,00004). Cả hai câu vốn đã trượt top 4, nên việc từ chối không làm mất câu trả lời đúng nào. Ba câu `not_in_docs` vẫn lọt qua là t-SNE so với PCA, tích có hướng, và bất đẳng thức Jensen. Cả ba đều thuộc loại `near_miss`: corpus có chunk nói về chủ đề rất gần (PCA, vector, phân kỳ KL), nên reranker chấm điểm khá cao. Hai câu `no_retrieval` (câu chào hỏi) cũng bị từ chối. Câu chào hỏi đúng ra nên được trả lời mà không cần tài liệu, nên đây là việc của router ở cấp 6, không phải của ngưỡng.

## Kết luận

1. **Giả thuyết 1 đúng ở bước tìm, nhưng phụ thuộc vào reranker đi kèm.** Khi chỉ tìm bằng vector, Qwen3 tăng recall@5 từ 0,677 lên 0,844 (thêm 8 câu) và recall@1 từ 0,271 lên 0,490. Nhóm `cross_lingual` lên 1,00 với cả ba model lớn. Nhưng mmarco sắp xếp lại mạnh tới mức xoá gần hết khác biệt. Với Qwen3, thêm mmarco còn làm recall@5 giảm từ 0,885 (hybrid) xuống 0,854, và recall@10 giảm từ 0,917 xuống 0,854. Nhóm `no_diacritics` vẫn là chỗ yếu nhất: không cấu hình nào vượt 0,60.
2. **Giả thuyết 2 đúng.** Với cả bốn embedding model, bge-reranker đều cho recall@5, MRR và recall@1 cao hơn mmarco. So theo cặp với mặc định cũ, chỉ đổi reranker (vẫn giữ e5-small) đã đưa chunk đúng lên hạng 1 ở thêm 5 câu và chỉ làm tụt 1 câu. Khi đi cùng một embedding lớn, con số là 6 câu thắng và 1 câu thua. Từng cặp riêng lẻ chưa vượt ngưỡng 2 câu ở recall@5 một cách chắc chắn, nhưng cả bốn embedding đều tăng theo cùng một hướng.
3. **Giả thuyết 3 đúng một phần.** Mức sàn từ chối đúng 5/8 câu ngoài tài liệu mà không gọi LLM. Các câu lọt qua là câu `near_miss`, đúng loại khó nhất. Cái giá là 2/48 câu không dấu bị từ chối nhầm, nhưng hai câu này vốn đã trượt top 4.
4. **Chi phí đo được và chấp nhận được trên máy có GPU.** Embed lại corpus mất khoảng 48 s cho một lần, rồi vector được lưu lại. Rerank bằng bge-reranker float16 mất khoảng 0,4 s mỗi câu, rất nhỏ so với vài chục giây gemma4 cần để trả lời. Bộ nhớ GPU tăng từ 2,1 lên 3,2 GB. Trên CPU, cấu hình mới chậm hơn rõ: embed mất khoảng 2,6 phút và rerank 2,35 s mỗi câu.

**Mặc định mới:**

- Embedding: **`Qwen/Qwen3-Embedding-0.6B`**. Model này cho bước tìm tốt nhất: cao nhất ở mức chỉ vector (recall@5 0,844, recall@1 0,490) và ở mức hybrid (recall@5 0,885). Điều này quan trọng vì trang 01 đến 03 không có rerank. Trọng số của Qwen3 chỉ bằng một nửa bge-m3 khi chạy trên GPU.
- Reranker: **`BAAI/bge-reranker-v2-m3`**, chạy float16 khi có GPU.
- Ngưỡng điểm rerank: ngưỡng giữ chunk 0,1, mức sàn 0,03. Ở trang 04, 05, 06, ô ngưỡng được bật sẵn và có thể tắt.

So với mặc định cũ, recall@5 tăng từ 0,823 lên 0,875 (+0,052), MRR@4 từ 0,644 lên 0,717 (+0,073), recall@1 từ 0,510 lên 0,604 (+0,094) và recall@10 từ 0,833 lên 0,917.

**Những điểm cần nói rõ:**

- bge-m3 + bge-reranker hơn Qwen3 + bge-reranker đúng 1 câu ở recall@5 (0,896 so với 0,875). Câu đó là `fact-005` (kỳ vọng và phương sai của phân phối hình học, thuộc split holdout): với Qwen3, chunk đúng đứng hạng 6. Vì vậy, nếu tách split thì cấu hình mới tăng mạnh ở dev (recall@5 từ 0,806 lên 0,919) nhưng thấp hơn mặc định cũ ở holdout (0,794 so với 0,853). bge-m3 + bge-reranker thì không thua ở split nào (0,919 và 0,853). Mình vẫn chọn Qwen3 vì chênh lệch chỉ một câu, còn Qwen3 tốt hơn rõ ở bước tìm và nhẹ hơn. Nếu golden set lớn hơn cho thấy bge-m3 hơn thật thì nên đổi lại.
- Model được chọn trên cả 48 câu, không chỉ trên dev. Số ở holdout vì vậy chưa phải một phép thử độc lập hoàn toàn.
- Máy 16 GB đang chạy gemma4 (9,6 GB) sẽ khá chật. Nếu máy bị swap thì đặt `EMBEDDING_MODEL=intfloat/multilingual-e5-small` và `RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` trong `.env` để quay về cấu hình cũ. Ngưỡng của mmarco đã được dò sẵn.
- AITeamVN/Vietnamese_Embedding được fine-tune từ bge-m3 và tốt hơn bge-m3 ở bước tìm (chỉ vector: recall@5 0,844 so với 0,771). Tuy vậy, model này không hơn Qwen3 ở mức nào: recall@5 bằng nhau, còn recall@1 và MRR thấp hơn (0,365 và 0,562 so với 0,490 và 0,656 khi chỉ tìm bằng vector). Sau bge-reranker, model này kém bge-m3 một câu. License của model cũng chưa rõ, nên model chỉ nằm trong danh sách để học.

## Việc tiếp theo

- Câu không dấu vẫn trượt ở mọi cấu hình. Có thể thử thêm dấu cho câu hỏi trước khi tìm, hoặc để agent viết lại câu hỏi ở cấp 6.
- Cấp 4 (parent-child) nên đo lại với mặc định mới. bge-m3 và Qwen3 đọc được context dài, nên late chunking ở cấp 9 cũng đáng xem lại.
- Khi golden set có thêm câu, nên chạy lại bảng ở mục 1 để chốt lựa chọn giữa Qwen3 và bge-m3.
