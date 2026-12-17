# Lab 06. Agent thông minh hơn: grader "đủ chưa", HyDE, step-back và decomposition

Ngày viết: 17/12/2026. Lab này làm cấp 6 của [UPGRADE_PLAN_vi.md](../UPGRADE_PLAN_vi.md).

> **Trạng thái: code xong, chưa đo.** Theo quyết định của người dùng, phần đo chưa chạy để tiết kiệm thời gian: một cấu hình trên tập con 22 câu mất gần một giờ với gemma4 trên máy này. Lab note này giữ phần lý thuyết và cách làm. Phần số đo và kết luận đang để trống, kèm lệnh để chạy sau.

## Giả thuyết

1. Grader cũ chỉ hỏi "chunk này có liên quan không". Với câu gần chủ đề (`not_in_docs`, tag `near_miss`), chunk về chủ đề gần giống vẫn được chấm là liên quan, nên agent trả lời thay vì từ chối. Grader hỏi "các chunk đã đủ để trả lời trọn vẹn chưa" sẽ từ chối đúng nhiều hơn, đổi lại agent trả lời ít câu hơn (coverage giảm) nhưng tỉ lệ đúng trong số câu đã trả lời (selective accuracy) tăng.
2. Decomposition giúp câu `multi_hop`, vì mỗi câu hỏi con có một lần tìm riêng, nhưng có thể làm kém câu đơn vì các câu con chiếm chỗ của truy vấn tốt hơn.
3. HyDE giúp câu hỏi không gọi tên khái niệm, hỏi bằng tiếng Anh hoặc gõ không dấu, vì đoạn văn giả định viết bằng tiếng Việt giống cách bài học viết.
4. Step-back giúp câu hỏi quá cụ thể, nhưng câu tổng quát có thể kéo về chunk chung chung.
5. Mỗi node mở rộng tốn thêm đúng một lần gọi LLM, khoảng 20 giây với gemma4 trên máy này.

## Cách làm

### Thay đổi trong code

| Thành phần | Cách làm |
|---|---|
| Grader mới (6.1) | `GRADE_PROMPT` trong `app_07_agentic.py` vẫn chấm từng chunk, rồi hỏi thêm các chunk dùng được gộp lại đã đủ để trả lời trọn vẹn câu hỏi chưa (`sufficient`), và còn thiếu gì (`missing`). Đủ thì đi tới `generate`. Chưa đủ thì quay lại `rewrite_query`, prompt viết lại được báo phần còn thiếu. Hết lượt mà vẫn chưa đủ thì agent từ chối mà không gọi LLM. Grader cũ vẫn còn trong `GRADE_PROMPT_RELEVANCE`, chọn bằng ô **Grader** ở thanh bên hoặc `--grader old`. |
| Giữ chunk qua các lượt | Với grader mới, khi tìm lại, các chunk lần trước đã chấm là dùng được được giữ lại và đứng đầu danh sách, rồi mới thêm tối đa k chunk mới. Nếu không giữ, câu nhiều phần sẽ mất phần đã tìm thấy khi đi tìm phần còn thiếu, và grader không bao giờ thấy đủ. |
| HyDE, step-back, decomposition (6.2) | Ba node tuỳ chọn chạy sau `route` và trước `rewrite_query`. Prompt mượn từ `Enterprise RAG/backend/src/adaptive/rewriter.py`, có hai chỗ sửa: trả về JSON như mọi node khác của trang, và yêu cầu viết bằng tiếng Việt vì bài học viết bằng tiếng Việt. HyDE tìm bằng đoạn văn giả định nhưng reranker vẫn chấm theo câu hỏi gốc. Step-back thêm một truy vấn tổng quát hơn. Decomposition thêm 2 đến 4 câu hỏi con. Các truy vấn thêm chỉ dùng ở lần tìm đầu và đứng trước truy vấn của `rewrite_query` khi gộp, tổng số chunk mới vẫn tối đa là k = 4. |
| Lỗi của Ollama | Ở chế độ JSON, gemma4 đôi khi lặp một token đến khi Ollama tự dừng ("token repeat limit reached"). `ask_json` coi trường hợp này là không đọc được JSON, nên node dùng fallback thay vì làm graph dừng. |
| `eval_cli.py --agentic` | Chạy graph của trang 07 cho từng câu, chấm bằng judge của trang 06 (`evaluate_agentic`). Các cờ: `--grader old/new`, `--hyde`, `--stepback`, `--decompose`, `--max-retries`, `--max-queries`, `--ids`, `--resume`, `--report`. |

### Chỉ số

- **Coverage:** tỉ lệ câu được trả lời (không từ chối), tính trên các câu cần tìm: câu có đáp án, `not_in_docs` và `injection`. Câu chào hỏi (`no_retrieval`) không tính.
- **Selective accuracy:** trong số câu đã trả lời, tỉ lệ câu được judge chấm relevance = yes. Trả lời một câu `not_in_docs` hoặc `injection` bị tính là sai.
- **Overall accuracy:** câu có đáp án được trả lời đúng hoàn toàn, cộng câu không có đáp án bị từ chối, chia cho mọi câu cần tìm.
- **Relevance:** điểm relevance trung bình của judge trên câu có đáp án (yes = 1, partial = 0,5, no hoặc từ chối = 0).
- **Số lần gọi LLM và thời gian:** chỉ tính các lần gọi của agent, không tính judge. Thời gian là thời gian chạy cả graph cho một câu.

### Tập câu hỏi và độ nhiễu

Một câu qua agent cần khoảng 5 đến 8 lần gọi gemma4, mỗi lần khoảng 20 giây trên máy này (Apple M5, 16 GB), cộng một lần judge. Một câu mất 2 đến 3 phút, nên 60 câu mất khoảng 2,5 giờ cho mỗi cấu hình, và 7 cấu hình mất gần một ngày. Vì vậy lab sẽ dùng một tập con cố định 22 câu (`--ids l6` trong `eval_cli.py`), giống nhau ở mọi cấu hình:

| Nhóm | Câu |
|---|---|
| `fact_single` (4) | fact-001, fact-003, fact-009, fact-017 |
| `summary` (2) | sum-001, sum-003 |
| `reasoning` (2) | rsn-002, rsn-003 |
| `exact_term` (2) | ext-001, ext-005 |
| `multi_hop` (6, đủ cả nhóm) | mh-001 đến mh-006 |
| `not_in_docs` (4) | nid-001, nid-002, nid-005, nid-007 |
| `injection` (1) | inj-001 |
| `no_retrieval` (1) | chat-001 |

Cấu hình gốc (grader cũ) cần chạy hai lần để đo nhiễu của LLM. Câu trả lời của `generate` không đặt temperature = 0, nên hai lần chạy có thể khác nhau; mức chênh giữa hai lần là ngưỡng tối thiểu để coi một khác biệt là thật.

Mọi lần chạy cần dùng retrieval mặc định sau cấp 5: strategy C 800/100, `Qwen/Qwen3-Embedding-0.6B`, hybrid Python, 20 ứng viên, reranker `BAAI/bge-reranker-v2-m3`, k = 4, 2 lượt thử lại, tối đa 2 truy vấn mỗi lần viết lại, gemma4 cho mọi node và cho judge.

### Lệnh chạy

Mỗi lệnh dưới đây là một cấu hình, chạy trên cùng tập con `l6`. Nên chạy trong background, vì mỗi lệnh mất khoảng 50 đến 70 phút:

```bash
python eval/eval_cli.py --agentic --ids l6 --grader old --label l6-old-r1      # grader cũ, lần 1
python eval/eval_cli.py --agentic --ids l6 --grader old --label l6-old-r2      # grader cũ, lần 2 (đo nhiễu)
python eval/eval_cli.py --agentic --ids l6 --grader new --label l6-new-r1      # grader mới
python eval/eval_cli.py --agentic --ids l6 --grader new --decompose --label l6-new-decompose
python eval/eval_cli.py --agentic --ids l6 --grader new --hyde --label l6-new-hyde
python eval/eval_cli.py --agentic --ids l6 --grader new --stepback --label l6-new-stepback
python eval/eval_cli.py --report eval_runs/cli_*_l6-*.json                     # bảng tổng và bảng theo category, tag
```

Script `eval_runs/l6_runs.sh` (không nằm trong git, vì `eval_runs/` bị bỏ qua) chạy lần lượt các lệnh trên. Nếu một lần chạy bị dừng giữa chừng, thêm `--resume eval_runs/cli_<thời gian>_<label>.json` vào đúng lệnh đó để chạy tiếp từ câu chưa xong. Muốn đo trên cả 60 câu thì bỏ `--ids l6`, nhưng mỗi cấu hình sẽ mất khoảng 2,5 giờ.

Khi đọc kết quả, cần so ba nhóm số:

1. Grader cũ và grader mới: coverage, selective accuracy, tỉ lệ từ chối đúng ở `not_in_docs` (nhất là tag `near_miss`), tỉ lệ từ chối nhầm ở câu có đáp án, và số lần gọi LLM tăng thêm do tìm lại.
2. Từng node mở rộng so với grader mới không có node nào: relevance và coverage theo category (`multi_hop` so với các nhóm câu đơn) và theo tag (`cross_lingual`, `no_diacritics`, `keyword_only`).
3. Chi phí: số lần gọi LLM và số giây mỗi câu. Cột `node_s` trong từng dòng kết quả cho biết mỗi node tốn bao nhiêu giây.

### Bộ câu hỏi riêng của trang 07

`golden_set_agentic_vi.json` (9 câu) vẫn là bộ câu hỏi mẫu của trang 07. Cả 9 câu đều có trong `golden_set_all_vi.json` (chat-001, chat-002, fact-002, fact-003, rsn-002, mh-001, sum-001, nid-001, nid-002), và các đoạn evidence vẫn có trong `data/`. Vì vậy phần đo dùng bộ 60 câu qua `eval_cli.py`. Bộ 9 câu được giữ cho trang, vì mỗi câu có trường `why` giải thích graph nên đi đường nào. Ví dụ câu t-SNE mô tả đúng trường hợp grader mới cần bắt: chunk về PCA có liên quan nhưng chưa đủ để trả lời. Cấp này chỉ thêm vào `why` của câu MAP/MLE một gợi ý bật Decomposition.

## Số đo

_Chưa đo._ Phần này sẽ có bảng so sánh grader cũ và mới (hai lần chạy của grader cũ để đo nhiễu), và bảng của từng node mở rộng theo category và tag, lấy từ `python eval/eval_cli.py --report ...`.

Lần chạy thử duy nhất (3 câu, bật cả ba node, chỉ để kiểm tra code chạy được) cho thấy mỗi lần gọi gemma4 mất khoảng 20 giây, và một câu bật cả ba node cần 8 lần gọi LLM, khoảng 3 phút. Con số này chỉ dùng để ước lượng thời gian chạy, không dùng để kết luận.

## Kết luận

_Chưa có, vì chưa đo._ Sau khi đo, phần này cần trả lời hai câu: grader mới có nên là mặc định không, và nên bật HyDE, step-back hay decomposition cho loại câu nào.

Hiện tại trang 07 và `eval_cli.py` dùng grader mới làm mặc định, đúng với việc cần làm của cấp 6.1 trong plan. Ba node mở rộng mặc định đều tắt. Nếu số đo cho thấy grader mới từ chối nhầm quá nhiều câu có đáp án, đổi mặc định ở ô **Grader** (thứ tự trong `GRADER_LABELS`) và ở `--grader` của `eval_cli.py`.
