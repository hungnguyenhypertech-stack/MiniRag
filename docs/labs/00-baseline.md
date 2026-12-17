# Lab 00. Baseline retrieval và độ nhiễu

Ngày đo: 16/12/2026. Lab này ghi số "trước" cho cấp 3 của [UPGRADE_PLAN_vi.md](../UPGRADE_PLAN_vi.md). Cấp 2 mới làm phần tối thiểu mà cấp 3 cần: chỉ số retrieval đầy đủ, `eval_cli.py` và baseline ở chế độ retrieval-only. Phần sinh câu trả lời và judge có trong script nhưng chưa đo baseline (xem mục cuối).

## Cấu hình được đo

Đây là cấu hình mặc định của các trang trước cấp 3:

| Thành phần | Giá trị |
|---|---|
| Dữ liệu | 20 bài học trong `data/cognition-compendium/`, không nạp `data/_test/` |
| Chunking | Chiến lược C (theo tiêu đề), 800 ký tự, overlap 100, ra 780 chunk |
| Bước 1 | Hybrid: vector `intfloat/multilingual-e5-small` + BM25, gộp bằng RRF (k = 60), lấy 20 ứng viên |
| Rerank | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| k | 4 chunk đưa cho LLM |
| Golden set | `golden_set_all_vi.json`, 60 câu |
| Máy | Apple M5, 16 GB RAM, model chạy trên GPU (MPS) |

Trong 60 câu, có 48 câu được chấm recall và MRR: `fact_single` 18 câu, `summary` 8, `reasoning` 8, `exact_term` 8, `multi_hop` 6. 12 câu còn lại không có evidence để tìm, gồm `not_in_docs` (8), `injection` (2) và `no_retrieval` (2). Nhóm này chỉ dùng để đo tỉ lệ từ chối.

Lệnh chạy:

```bash
python eval/eval_cli.py --retrieval-only --threshold none --label baseline-run1
python eval/eval_cli.py --retrieval-only --threshold none --label baseline-run2 --compare latest
```

## Kiểm tra golden set khi nạp

Script kiểm tra từng đoạn evidence trước khi chấm. Cả 48 câu được chấm đều có evidence nguyên văn trong corpus, và đoạn nào cũng nằm gọn trong một chunk khi cắt 800/100. Riêng 2 câu `injection` có evidence nằm trong `data/_test/injection.html`, thư mục chỉ được nạp khi đặt `RAG_INCLUDE_TEST_DATA=1`. Script chỉ cảnh báo hai câu này, vì chúng không được tính điểm.

## Kết quả

| Chỉ số | Lần 1 | Lần 2 |
|---|---|---|
| hit@4 | 0,812 | 0,812 |
| MRR@4 | 0,644 | 0,644 |
| recall@1 | 0,510 | 0,510 |
| recall@5 | 0,823 | 0,823 |
| recall@10 | 0,833 | 0,833 |
| nDCG@10 | 0,696 | 0,696 |
| Thời gian cả lần chạy | 22,2 s | 20,9 s |
| Rerank trung bình mỗi câu | 127 ms | 125 ms |

Chia theo nhóm (cả hai lần như nhau):

| Nhóm | Số câu | recall@5 | MRR@4 |
|---|---|---|---|
| fact_single | 18 | 0,889 | 0,713 |
| summary | 8 | 0,625 | 0,396 |
| reasoning | 8 | 0,750 | 0,625 |
| multi_hop | 6 | 0,750 | 0,486 |
| exact_term | 8 | 1,000 | 0,875 |
| tag `cross_lingual` | 7 | 0,714 | 0,714 |
| tag `no_diacritics` | 5 | 0,200 | 0,200 |
| tag `keyword_only` | 7 | 1,000 | 0,857 |
| tag `formula_table` | 6 | 1,000 | 0,722 |
| tag `metamorphic_kl` | 3 | 0,333 | 0,167 |

Có 9 câu trượt top 4. Năm câu trong số đó là câu không dấu hoặc câu tiếng Anh: "phan ky KL co doi xung khong", "Is KL divergence symmetric?", "co nhung cach lay mau xac suat nao", "4 mo-men cua phan phoi cho biet nhung gi", "What are the three ways computers compute derivatives?". Bốn câu còn lại là một câu không dấu về khảo sát ở trung tâm thương mại, một câu về p-value, câu về dạng phân rã SVD (đứng hạng 5) và câu từ khoá "weight decay" (cũng đứng hạng 5).

## Độ nhiễu

Hai lần chạy cho kết quả giống nhau đến từng điểm rerank của từng chunk: chênh lệch lớn nhất là 0,0, thứ hạng của cả 60 câu không đổi. Chế độ retrieval-only vì vậy là tất định trên máy này. Embedding, BM25, RRF và cross-encoder không có yếu tố ngẫu nhiên, và chạy lại trên cùng GPU cho cùng một kết quả. Mình cũng chạy thêm một lần embed lại toàn bộ vào bộ nhớ (`--fresh-embed`) thay vì đọc từ Qdrant, và kết quả vẫn y hệt.

Nhiễu chạy lại bằng 0 không có nghĩa là mọi chênh lệch đều có ý nghĩa. Nhiễu thật nằm ở cỡ mẫu: với 48 câu, mỗi câu chiếm 0,021 recall@5, và mỗi tag chỉ có 3 đến 8 câu. Lab này dùng ba quy ước sau:

- Chênh lệch dưới khoảng 2 câu (0,04 recall@5) thì chưa coi là cải thiện.
- Khi so hai cấu hình, mình đếm thêm số câu thắng và thua theo từng cặp, vì con số tổng có thể giấu việc được câu này mất câu kia.
- Điểm theo tag chỉ dùng để tìm chỗ yếu, không dùng để chốt quyết định.

Thời gian và RAM thì có dao động. Peak RSS là 1.340 MB ở lần 1 và 1.606 MB ở lần 2, nên RAM chỉ nên so ở mức hàng trăm MB.

## Chưa làm ở cấp 2

- Chế độ đầy đủ (sinh câu trả lời bằng gemma4 rồi chấm bằng judge) đã có trong `eval_cli.py`: bỏ cờ `--retrieval-only` và thêm `--questions N` để thử ít câu trước. Mình mới chạy thử chế độ này trên vài câu để kiểm tra script, chưa đo baseline 60 câu, vì mỗi câu cần khoảng hai lần gọi LLM.
- Judge chưa bắt buộc trích dẫn (mục 2.3 của plan).
