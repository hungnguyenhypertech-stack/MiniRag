# Lab 11. GraphRAG: graph entity do LLM dựng và graph kiểu Zero

Ngày viết: 21/12/2026. Lý thuyết và cách làm nằm trong [GRAPHRAG_GUIDE_vi.md](../GRAPHRAG_GUIDE_vi.md). Lab note này chỉ ghi số đo.

> **Trạng thái:** graph kiểu Zero đã đo. Graph entity **chưa đo**: việc trích xuất bằng gemma4 đã dừng ở 181/780 chunk (gần hết chương 02 và 4 chunk của bài Bayes) theo quyết định của người dùng, vì `data/` chỉ là dữ liệu mẫu. Đo trên graph thiếu sẽ cho số sai lệch, nên phần này để trống, kèm lệnh để chạy sau.

## Giả thuyết

1. Graph search giúp câu `multi_hop` và `summary`, vì nó kéo vào chunk nối hai khái niệm, kể cả khi chunk đó không giống câu hỏi.
2. Graph không làm hại câu `fact_single` và `exact_term`, vì reranker vẫn chấm lại mọi ứng viên.
3. Graph kiểu Zero (kNN graph của chunk) giúp ít hơn graph entity, vì cạnh của nó lấy từ chính các vector mà vector search đã dùng.

## Cách đo

Mọi lần chạy dùng cùng thiết lập mặc định: chiến lược C 800/100, `Qwen/Qwen3-Embedding-0.6B`, hybrid 20 ứng viên, rerank `BAAI/bge-reranker-v2-m3`, k = 4, ngưỡng 0,1/0,03, golden set `golden_set_all_vi.json` (60 câu, 48 câu có chấm điểm).

```bash
.venv/bin/python eval/eval_cli.py --retrieval-only --label l11-base
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --graph-kind zero --label l11-zero --compare latest
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --graph-kind zero --graph-hops 0 --label l11-zero-h0
```

## Kết quả: graph kiểu Zero

| Chỉ số | Không graph | Zero, 1 hop | Zero, 0 hop |
|---|---|---|---|
| hit@4 | 0,854 | 0,854 | 0,854 |
| MRR@4 | 0,717 | 0,717 | 0,717 |
| recall@5 | 0,875 | 0,875 | 0,875 |
| recall@10 | 0,917 | 0,896 | 0,917 |
| nDCG@10 | 0,776 | 0,769 | 0,776 |
| recall@5 `multi_hop` (6 câu) | 0,833 | 0,833 | 0,833 |
| recall@5 `summary` (8 câu) | 0,750 | 0,750 | 0,750 |
| Ứng viên mới mỗi câu | | 6,3 | 0 |
| Thời gian graph search | | 54 ms/câu | |

Chỉ hai câu đổi hạng: `fact-005` (6 → 7) và `sum-004` (9 → ngoài top 10). Mức chênh recall@10 (−0,021) đúng bằng một câu, tức là nằm trong mức nhiễu của `00-baseline.md`.

**Đọc kết quả.**

- Với 0 hop, graph kiểu Zero chỉ trả về 5 chunk đầu của vector search, nên kết quả giống hệt khi không có graph. Đây là phép kiểm tra code đúng.
- Với 1 hop, PageRank đưa thêm trung bình 6,3 ứng viên mới cho mỗi câu. Trong riêng danh sách của graph, bằng chứng thường đứng hạng 1 đến 3 (ví dụ `mh-004` hạng 1, `mh-003` hạng 2). Nhưng các chunk này hầu hết đã có trong 20 ứng viên của hybrid, và reranker xếp chúng giống như trước. Vì vậy top 4 không đổi.
- Giả thuyết 3 đúng trên bộ dữ liệu này: kNN graph lấy cạnh từ cùng embedding với vector search, nên nó chỉ tìm ra những chunk "nghe giống" các chunk vector đã tìm. Các câu vẫn hỏng (`mh-004`, `sum-003`, `sum-004`, "weight decay", …) hỏng ở bước rerank hoặc ở cách hỏi, không phải vì thiếu ứng viên.

## Kết quả: graph entity

Chưa đo. Khi muốn đo, trích xuất hết rồi chạy:

```bash
.venv/bin/python learn/11_graphrag.py extract        # khoảng 2,5 giờ với gemma4, chạy tiếp từ chỗ đã dừng
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --label l11-entity --compare <file l11-base>
.venv/bin/python eval/eval_cli.py --retrieval-only --graph --graph-hops 0 --label l11-entity-h0
```

## Kết luận tạm

Graph kiểu Zero không đáng bật trên `data/` hiện tại: không cải thiện chỉ số nào, và tốn thêm khoảng 54 ms cùng vài ứng viên cho reranker ở mỗi câu. Graph search vẫn để **tắt** theo mặc định.
