# Lab 07: chat nhiều lượt (cấp 7)

Ngày đo: 17/12/2026. Code: `minirag/conversation.py`, `minirag/evaluation/multiturn.py`, `golden_set_multiturn_vi.json`, API `POST /api/chat` (từ lượt thứ hai).

## Giả thuyết

Câu hỏi tiếp theo như "Nó có đối xứng không?" không chứa chủ đề, nên đem đi tìm y nguyên thì retrieval trượt. Nếu cho LLM viết lại câu đó thành câu đứng độc lập dựa trên lịch sử chat, rồi mới chạy graph, thì recall@5 sẽ gần bằng khi người dùng gõ sẵn câu đầy đủ.

## Cách làm

- Graph cấp 6 giữ nguyên (quyết định 2 trong [APP_REDESIGN_PROPOSAL_vi.md](../APP_REDESIGN_PROPOSAL_vi.md)). Bước viết lại (`condense`) chạy **trước** graph, dùng gemma4 ở chế độ JSON, temperature 0, chỉ gửi 3 lượt gần nhất và cắt mỗi câu trả lời còn 400 ký tự. Lỗi thì dùng câu gốc.
- Bộ 8 câu nhiều lượt: 5 câu dùng đại từ ("nó", "its"), 3 câu tỉnh lược ("Loại I là gì?", "Còn với IQR thì sao?"), 1 câu tiếng Anh, 1 câu có hai lượt lịch sử. Evidence lấy từ golden set chung, nên đã được kiểm tra là có trong corpus.
- Mỗi câu chạy cùng pipeline retrieval của profile mặc định (C 800/100, hybrid, bge-reranker-v2-m3) ba lần: câu gốc, câu đã viết lại, và câu chuẩn do người viết.

Lệnh: `python -m minirag.evaluation.multiturn` (dừng API trước nếu Qdrant đang ở local mode), hoặc nút **Chạy eval nhiều lượt** ở màn Đánh giá.

## Kết quả

| Biến thể | recall@5 | MRR |
|---|---|---|
| Câu gốc, tìm y nguyên | 0,500 | xem eval run `1cba8ba569d64748` |
| Câu đã viết lại theo lịch sử | **1,000** | |
| Câu chuẩn do người viết | 1,000 | |

Bốn câu trượt khi tìm y nguyên ("Nó có đối xứng không?", "Nó hội tụ nhanh cỡ nào?", "Công thức của nó viết thế nào?", "Why does its error shrink so slowly?") đều tìm đúng sau khi viết lại. Bốn câu còn lại đã tìm đúng ngay cả khi chưa viết lại, vì câu gốc còn từ khóa ("Poisson" không có, nhưng "kỳ vọng và phương sai" đủ hẹp; "Loại I", "IQR", "đủ lớn").

Mỗi lần viết lại tốn thêm một lần gọi LLM, khoảng 10 đến 20 giây với gemma4 trên máy này.

## Kết luận

- Cấp 7 đạt mục tiêu về retrieval trên bộ 8 câu: câu nhiều lượt tìm đúng bằng câu một lượt. Bộ còn nhỏ, mỗi câu là 0,125 recall@5, nên cần thêm câu khó hơn (đổi chủ đề giữa chừng, hai đại từ trong một câu) trước khi tin hẳn.
- Phần "mang nguồn của lượt trước sang lượt sau" trong UPGRADE_PLAN chưa làm, vì cần sửa bên trong graph. Với kết quả trên, phần đó chưa cần thiết.
- Chưa đo độ đúng của câu trả lời cuối (judge) cho câu nhiều lượt; mới đo retrieval.
