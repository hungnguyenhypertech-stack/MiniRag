"""
Giải thích dùng chung cho cả 7 trang: nội dung icon ? cạnh mỗi thiết lập, và popup
"Bi-encoder và cross-encoder khác nhau thế nào?".

Icon ?: Streamlit tự vẽ icon này khi widget có tham số help=... Nội dung tooltip viết bằng
Markdown, nên xuống dòng bằng "\\n\\n" và dùng được **in đậm**, `code`, danh sách "- ".
Mỗi trang lấy giải thích từ dict HELP, ví dụ:

    st.slider("Số chunk lấy về (k)", 1, 10, 4, help=HELP["k_01"])

Một thiết lập dùng ở nhiều trang thì chỉ có một dòng ở đây, sửa một chỗ là cả 7 trang đổi theo.
Thiết lập nào có ý nghĩa khác nhau theo trang (ví dụ k, số ứng viên) thì có key riêng cho từng trang.

Popup: gọi encoder_button("một_key_không_trùng") ở chỗ muốn đặt nút.
"""

import streamlit as st

# --- Nội dung icon ? -------------------------------------------------------------

HELP = {
    # ---------- Dữ liệu và chunking ----------
    "scope":
        "**Phạm vi tài liệu** đưa vào pipeline: tất cả file, chỉ các file nằm ngay trong `data/`, "
        "hoặc một thư mục (ví dụ một chương).\n\n"
        "Ít tài liệu thì load, chunk và embed nhanh hơn, hợp để thử nhanh.\n\n"
        "Khi chấm điểm trên golden set thì chọn **tất cả file**: golden set có câu hỏi từ mọi chương, "
        "thiếu chương nào thì câu hỏi của chương đó chắc chắn trượt.",
    "strategies":
        "Chọn các chiến lược chunking muốn đặt cạnh nhau:\n\n"
        "- **A**: cắt cố định N ký tự\n"
        "- **B**: đệ quy, tách theo đoạn → dòng → câu → từ\n"
        "- **C**: theo tiêu đề, mỗi chunk mở đầu bằng dòng `[file | mục > mục con]`\n"
        "- **D, E**: chunk của C cộng thêm ngữ cảnh do LLM viết\n"
        "- **F**: parent-child. Chunk con nhỏ (khoảng 128 token) được dùng để tìm, còn LLM đọc chunk cha "
        "(khoảng 512 token, cắt theo tiêu đề như C)\n\n"
        "Mỗi chiến lược tạo một tập chunk riêng và phải embed riêng, nên chọn càng nhiều thì lần đầu "
        "càng lâu. D và E cần tạo ngữ cảnh bằng LLM trước, ở mục **Context-aware chunking** trên trang.",
    "strategy":
        "Cách cắt tài liệu thành chunk, đã so sánh ở trang 02:\n\n"
        "- **A**: cắt cố định N ký tự, kể cả giữa một từ\n"
        "- **B**: đệ quy, tách theo đoạn → dòng → câu → từ\n"
        "- **C**: theo tiêu đề, mỗi chunk mở đầu bằng dòng `[file | mục > mục con]`\n"
        "- **D, E**: chunk của C cộng thêm ngữ cảnh do LLM viết (tạo trước ở trang 02)\n"
        "- **F**: parent-child. App tìm trên chunk con rồi đổi sang chunk cha trước khi rerank. Kích thước "
        "của F cố định trong rag_lib.py, nên ô kích thước chunk không áp dụng cho F\n\n"
        "Mặc định là **C**: dòng tiêu đề giúp BM25, embedding và cross-encoder đều biết chunk thuộc mục nào.",
    "chunk_size":
        "Độ dài tối đa của một chunk, tính bằng **ký tự** (không phải token).\n\n"
        "- **Nhỏ** (300–500): mỗi chunk bám một ý nên vector khớp câu hỏi sát hơn, nhưng dễ thiếu "
        "ngữ cảnh và cần lấy nhiều chunk mới đủ câu trả lời.\n"
        "- **Lớn** (1500+): đủ ngữ cảnh hơn, nhưng một vector phải gánh nhiều ý nên bị \"loãng\", prompt "
        "cũng dài hơn. Embedding model chỉ đọc tối đa 512 token, chunk quá dài thì phần cuối bị bỏ qua.\n\n"
        "800 là điểm khởi đầu hợp lý. Đổi giá trị thì chunk thay đổi, các chunk mới phải embed lại.",
    "chunk_size_02":
        "Độ dài tối đa của một chunk (ký tự), dùng cho chiến lược **B, C, D, E**. A có ô riêng bên dưới.\n\n"
        "- **Nhỏ**: vector bám sát một ý, nhưng dễ thiếu ngữ cảnh.\n"
        "- **Lớn**: đủ ngữ cảnh hơn, nhưng vector bị \"loãng\" vì chứa nhiều ý.\n\n"
        "Với C, chunk thực tế có thể dài hơn số này một chút vì có thêm dòng tiêu đề.",
    "overlap":
        "Số ký tự cuối chunk trước được **lặp lại** ở đầu chunk sau.\n\n"
        "Mục đích: một câu hay một ý nằm vắt qua ranh giới vẫn xuất hiện trọn vẹn trong ít nhất một chunk. "
        "Thường đặt khoảng 10–20% kích thước chunk (800 thì 100–150).\n\n"
        "Overlap lớn thì số chunk tăng, nội dung trùng nhiều, top k dễ bị chiếm bởi mấy chunk gần như "
        "giống nhau. Overlap phải nhỏ hơn kích thước chunk.",
    "fixed_size":
        "Kích thước chunk **chỉ cho chiến lược A**: cứ đúng N ký tự cắt một lần, **không overlap**, "
        "kể cả khi đang giữa một từ.\n\n"
        "A là mốc để so sánh: chạy A cạnh B, C để thấy cắt bừa làm hỏng retrieve ra sao. "
        "`02_chunking.py` dùng 300.",
    "embedding_model":
        "Model biến chunk và câu hỏi thành vector (một **bi-encoder**, xem popup *Bi-encoder vs "
        "cross-encoder* ở trang 04).\n\n"
        "Mặc định là `Qwen/Qwen3-Embedding-0.6B`. Model này hiểu tiếng Việt và tiếng Anh, cho vector "
        "1024 chiều. Mặc định cũ là `intfloat/multilingual-e5-small`. Model cũ nhỏ hơn và embed nhanh hơn "
        "khoảng 10 lần, nhưng tìm đúng chunk ít hơn. Danh sách còn có `BAAI/bge-m3` và `AITeamVN/Vietnamese_Embedding`. "
        "Kết quả so sánh nằm trong `docs/labs/03-models.md`.\n\n"
        "Mỗi model cần một kiểu tiền tố riêng, và app tự thêm cho bạn: họ e5 dùng `query:` cho câu hỏi "
        "và `passage:` cho chunk, Qwen3 thêm một câu instruction trước câu hỏi, còn bge-m3 thì không "
        "cần gì.\n\n"
        "Đổi model thì phải **embed lại toàn bộ** chunk, vì mỗi model có không gian vector riêng và vector "
        "của hai model không so với nhau được. Lần đầu dùng model mới, app sẽ tải model về từ Hugging Face.",
    "reload":
        "Dùng sau khi thêm, sửa hoặc xoá file trong `data/`. Nút này xoá cache tài liệu và index trong "
        "bộ nhớ. Chunk nào không đổi sẽ dùng lại vector đã lưu trong vector DB, chỉ chunk mới hoặc "
        "đã sửa mới phải embed.",

    # ---------- k: mỗi trang dùng k theo một cách ----------
    "k_01":
        "Số chunk gần câu hỏi nhất (theo cosine similarity) được đưa vào prompt cho LLM.\n\n"
        "- **k nhỏ**: prompt gọn, trả lời nhanh, nhưng dễ thiếu thông tin.\n"
        "- **k lớn**: ít bỏ sót hơn, nhưng prompt dài, chậm hơn, và LLM dễ bị nhiễu bởi chunk không liên quan.\n\n"
        "Với chunk 800 ký tự, 3–5 là vừa.",
    "k_02":
        "Mỗi chiến lược chunking lấy về top k chunk cho câu hỏi, đặt cạnh nhau để so sánh.\n\n"
        "Khi chấm golden set, hit rate và MRR cũng tính trên top k này. k càng lớn thì càng dễ \"trúng\", "
        "nên so các chiến lược với nhau phải cùng một k.",
    "k_03":
        "Số kết quả hiện ở mỗi cột (BM25, vector, hybrid) và dùng để tính hit rate @k, MRR khi chấm "
        "golden set.\n\nĐây là số chunk cuối cùng, sau khi RRF đã gộp hai danh sách.",
    "k_04":
        "Cross-encoder chấm lại **toàn bộ** ứng viên, rồi chỉ **k chunk điểm cao nhất** được giữ lại để "
        "đưa cho LLM (ở trang 05 trở đi).\n\n"
        "Hit rate @k và MRR cũng tính trên top k này. Rerank tốt thì k nhỏ vẫn đủ, vì chunk đúng đã được "
        "kéo lên đầu.",
    "k_05":
        "Số nguồn đưa vào prompt. Mỗi nguồn được đánh số [1], [2], … để LLM ghi trích dẫn.\n\n"
        "Nhiều nguồn thì dễ có câu trả lời hơn, nhưng prompt dài hơn và model nhỏ dễ ghi nhầm số nguồn hơn.",
    "k_06":
        "Số chunk đưa vào prompt cho mỗi câu hỏi khi chạy evaluation.\n\n"
        "k lớn: dễ có chunk đúng hơn (retrieval hit tăng), nhưng nhiều chunk nhiễu hơn, LLM dễ thêm ý "
        "không cần thiết. Đổi k rồi chạy lại để xem các điểm thay đổi ra sao.",
    "k_07":
        "Số chunk tối đa đưa cho LLM. Áp dụng cho **mỗi truy vấn**, và cho **tổng** sau khi gộp các truy "
        "vấn (khi agent tách câu hỏi thành nhiều truy vấn).\n\n"
        "Node chấm chunk của agent có thể loại bớt chunk không liên quan, nên số chunk thật sự vào prompt "
        "có thể ít hơn k.",

    # ---------- Hybrid search và rerank ----------
    "candidates_03":
        "Mỗi phương pháp (BM25 và vector) trả về chừng này chunk, rồi RRF gộp hai danh sách và giữ top k.\n\n"
        "Số lớn hơn giúp một chunk đứng thấp ở bên này vẫn có cơ hội được bên kia kéo lên. Tốn thêm rất ít "
        "thời gian, vì cả hai cách tìm đều nhanh.",
    "candidates_rerank":
        "Hybrid search trả về chừng này chunk, cross-encoder chấm điểm lại **tất cả**, rồi giữ top k.\n\n"
        "Đây là **trần** của rerank: chunk đúng không nằm trong danh sách này thì cross-encoder không bao "
        "giờ thấy nó. Nhiều ứng viên hơn thì ít bỏ sót hơn, nhưng rerank chậm hơn (thời gian tăng gần như "
        "tỉ lệ thuận, mỗi ứng viên là một lần chạy model).",
    "rrf_k":
        "RRF (Reciprocal Rank Fusion) cộng điểm **1 / (k + hạng)** từ mỗi danh sách (BM25, vector).\n\n"
        "Ví dụ với k = 60: hạng 1 được 1/61 ≈ 0,0164, hạng 10 được 1/70 ≈ 0,0143. Chunk có mặt ở cả hai "
        "danh sách được cộng hai lần nên thường lên đầu.\n\n"
        "- **k nhỏ** (ví dụ 5): hạng 1 vượt hẳn các hạng sau, kết quả nghiêng theo phương pháp nào xếp "
        "chunk đó hạng 1.\n"
        "- **k lớn** (ví dụ 200): điểm các hạng sát nhau, chunk xuất hiện ở cả hai bên được lợi hơn.\n\n"
        "60 là giá trị dùng trong bài báo gốc về RRF.",
    "rrf_weights":
        "**RRF có trọng số** cho mỗi danh sách một trọng số w: chunk ở hạng r nhận **1 / (k + r / w)** điểm. "
        "Trọng số kéo giãn hoặc thu hẹp hạng: với w = 0,5 thì hạng 2 được tính như hạng 4.\n\n"
        "Cặp số ở đây là **dense / sparse**. 1 / 1 là RRF thường.\n\n"
        "Cần chú ý: trọng số nhỏ không làm cả danh sách nhẹ đi đều nhau. Với k = 60 và w = 0,3, hạng 1 "
        "chỉ mất 4% điểm, nhưng hạng 20 mất 37%. Danh sách có trọng số nhỏ vì vậy chỉ còn \"tin\" mấy chunk "
        "đầu của nó. Ví dụ 0,7 / 0,3 giúp chunk đứng hạng 1 ở từ khoá vượt lên, như câu \"ma tran "
        "Toeplitz\" trong golden set.\n\n"
        "Qdrant hỗ trợ RRF có trọng số từ bản 1.17, nên phép gộp chạy ngay trong query. "
        "Lab `docs/labs/05-hybrid-qdrant.md` đo vài cặp trên golden set.",
    "chapter_filter":
        "Mỗi point trong collection hybrid có trường `chapter` trong payload (thư mục chương của file, "
        "ví dụ `chapter 04 - statistics`). Chọn một chương thì Qdrant **lọc ngay trong query**: cả "
        "prefetch dense lẫn prefetch sparse chỉ xét các point của chương đó, nên bạn vẫn nhận đủ k kết "
        "quả.\n\n"
        "Nếu lọc *sau* khi đã có kết quả, top k của toàn bộ tài liệu có thể chỉ còn vài chunk thuộc "
        "chương đó, thậm chí không còn chunk nào. Phân quyền theo tài liệu cũng lọc trong query như vậy.",
    "use_rerank":
        "**Bật**: hybrid search lấy các ứng viên, cross-encoder chấm lại từng cặp (câu hỏi, chunk) rồi giữ "
        "top k, như trang 04.\n\n"
        "**Tắt**: lấy thẳng top k của hybrid search. Nhanh hơn, nhất là trên CPU, nhưng thứ tự chunk kém "
        "chính xác hơn. Tắt rồi so kết quả để xem rerank giúp được bao nhiêu.",
    "reranker":
        "Model chấm lại từng cặp (câu hỏi, chunk). Khác embedding model ở chỗ nó **đọc câu hỏi và chunk "
        "cùng lúc** (cơ chế attention), nên phân biệt được \"cùng chủ đề\" với \"trả lời đúng câu hỏi\", "
        "đổi lại chậm hơn nhiều.\n\n"
        "- `bge-reranker-v2-m3`: mặc định, đa ngôn ngữ, ~2,3 GB. Trên golden set 60 câu, model này xếp "
        "chunk đúng lên cao hơn mmarco, đổi lại chậm hơn khoảng 3 lần (số đo ở `docs/labs/03-models.md`).\n"
        "- `mmarco-mMiniLMv2`: mặc định cũ, đa ngôn ngữ, ~470 MB, hợp với máy ít RAM.\n"
        "- `ms-marco-MiniLM-L-6-v2`: chỉ biết tiếng Anh, ~90 MB, dùng để xem model sai ngôn ngữ thì ra sao.\n\n"
        "Giải thích chi tiết và ví dụ: nút popup trong phần định nghĩa của trang 04.",
    "rerank_threshold":
        "Cross-encoder cho mỗi chunk một điểm. Điểm thấp nghĩa là chunk gần như không liên quan tới "
        "câu hỏi.\n\n"
        "- **Ngưỡng giữ chunk**: chunk có điểm dưới ngưỡng này bị bỏ khỏi prompt, nên LLM đọc ít "
        "chunk lạc đề hơn.\n"
        "- Nếu cả top k đều dưới ngưỡng thì app nhìn sang **mức sàn**.\n\n"
        "Mỗi cross-encoder chấm theo một thang riêng: mmarco cho logit (khoảng −10 đến 10), còn "
        "bge-reranker-v2-m3 cho điểm từ 0 đến 1. Vì vậy mỗi model có giá trị gợi ý riêng, được dò trên "
        "golden set (xem `docs/labs/03-models.md`).",
    "rerank_floor":
        "Mức sàn thấp hơn ngưỡng giữ chunk. Khi mọi chunk đều dưới ngưỡng mà chunk đầu vẫn trên mức "
        "sàn, app giữ lại riêng chunk đó để tránh từ chối oan một câu có đáp án.\n\n"
        "Nếu chunk đầu cũng dưới mức sàn thì app trả lời “Tài liệu không có thông tin này.” và **không "
        "gọi LLM**. Mức sàn cao thì từ chối đúng nhiều câu ngoài tài liệu hơn, nhưng cũng dễ từ chối nhầm "
        "câu có đáp án.",

    # ---------- LLM ----------
    "provider":
        "Nơi chạy LLM:\n\n"
        "- **ollama**: model chạy ngay trên máy, không cần key, không tốn tiền, nhưng chậm trên CPU và "
        "model nhỏ trả lời kém hơn.\n"
        "- **anthropic**: Claude qua API, cần `ANTHROPIC_API_KEY` trong `.env`, nhanh và trả lời tốt hơn, "
        "tính phí theo token.\n\n"
        "Giá trị mặc định lấy từ `LLM_PROVIDER` trong `.env`.",
    "model_ollama":
        "Tên model Ollama đã pull về máy, phải khớp đúng một dòng trong kết quả `ollama list` "
        "(ví dụ `gemma4`).\n\n"
        "Model càng lớn thì trả lời càng tốt nhưng càng chậm. Mặc định lấy từ `OLLAMA_MODEL` trong `.env`.",
    "model_claude":
        "Tên model Claude, mặc định lấy từ `RAG_CLAUDE_MODEL` trong `.env`. Cần `ANTHROPIC_API_KEY`.\n\n"
        "Model lớn trả lời và trích dẫn chính xác hơn, model nhỏ rẻ và nhanh hơn.",
    "native_citations":
        "Không dùng prompt yêu cầu ghi [n] nữa. Claude Citations API tự trả về **nguyên văn** đoạn được "
        "trích cho từng ý (`rag_lib.answer_with_citations`), nên không cần kiểm tra trùng từ.\n\n"
        "Model lấy từ `RAG_CLAUDE_MODEL` trong `.env`, không lấy từ ô bên trên.",
    "threshold":
        "Sau khi LLM trả lời, mỗi câu có trích dẫn [n] được so với nguồn n: tính **tỉ lệ từ của câu có "
        "xuất hiện trong nguồn**. Tỉ lệ ≥ ngưỡng thì coi là nguồn thật sự chứa ý đó, thấp hơn thì đánh "
        "dấu 🟡 nguồn yếu.\n\n"
        "- **Ngưỡng thấp**: dễ dãi, ít báo nhầm, nhưng dễ bỏ lọt trích dẫn sai chỗ.\n"
        "- **Ngưỡng cao**: khắt khe, câu được diễn đạt lại bằng từ khác dễ bị báo là nguồn yếu dù ý vẫn đúng.\n\n"
        "Đây là kiểm tra thô. Đổi ngưỡng không gọi lại LLM, chỉ chấm lại câu trả lời cũ.",

    # ---------- Trang 06: evaluation ----------
    "max_questions":
        "Số câu trong golden set được chạy. Mỗi câu cần 2 lần gọi LLM (trả lời + judge chấm điểm). Với "
        "gemma4 trên CPU, mỗi câu mất khoảng 1 đến 2 phút.\n\n"
        "Bắt đầu với vài câu cho nhanh, khi đã chốt cấu hình thì chạy cả bộ để điểm ổn định hơn.",
    "keep_unanswerable":
        "Luôn thêm câu hỏi **không có trong tài liệu** (giá vé máy bay) để chấm việc từ chối.\n\n"
        "RAG tốt phải trả lời \"không biết\" thay vì bịa. Câu này luôn được chạy, không tính vào số câu tối đa.",
    "retrieval_only":
        "Chỉ chấm phần retrieve (chunk đúng có nằm trong top k không), không gọi LLM trả lời và không "
        "gọi judge.\n\n"
        "Chạy trong vài giây, hợp để so nhanh nhiều cấu hình chunking và rerank trước khi chạy đầy đủ.",
    "model_answer":
        "Model sinh câu trả lời từ các chunk đã retrieve. Mặc định là `OLLAMA_MODEL` hoặc "
        "`RAG_CLAUDE_MODEL` trong `.env`, tuỳ provider.",
    "judge_model":
        "Model đọc câu hỏi, nguồn và câu trả lời rồi chấm **faithfulness** (có bịa không) và "
        "**relevance** (có trả lời đúng câu hỏi không).\n\n"
        "Mặc định dùng cùng model trả lời. Nếu máy có model lớn hơn thì dùng nó làm judge, điểm sẽ đáng tin "
        "hơn: model tự chấm mình thường dễ dãi.",

    # ---------- Trang 07: agent ----------
    "max_retries":
        "Số lần graph được **quay lại** để sửa: viết lại truy vấn (`rewrite_query`) khi chunk không liên "
        "quan, hoặc sinh lại câu trả lời (`generate`) khi kiểm tra thấy chưa ổn. Mỗi lần quay lại tính là "
        "một lượt.\n\n"
        "Đặt 0 thì graph chạy thẳng một lần, giống bước 05. Nhiều lượt hơn thì có cơ hội sửa sai hơn, "
        "nhưng mỗi lượt là thêm vài lần gọi LLM.",
    "max_queries":
        "Khi viết lại truy vấn, agent được tách câu hỏi thành tối đa chừng này truy vấn con.\n\n"
        "Câu hỏi nhiều phần (ví dụ so sánh hai khái niệm) cần nhiều truy vấn, mỗi truy vấn là một lần "
        "hybrid search riêng, kết quả được gộp lại.",
    "grader":
        "Node `grade_documents` chấm các chunk vừa tìm được theo một trong hai cách.\n\n"
        "- **Đủ để trả lời chưa (cấp 6):** grader chấm từng chunk, rồi xét các chunk dùng được gộp lại "
        "đã đủ để trả lời **trọn vẹn** câu hỏi chưa. Chưa đủ thì agent tìm lại bằng truy vấn khác, nhắm vào "
        "phần còn thiếu, và giữ lại các chunk đã dùng được. Hết lượt mà vẫn chưa đủ thì agent từ chối.\n"
        "- **Có liên quan không (cũ):** chỉ cần một chunk liên quan là agent đi tiếp tới `generate`. "
        "Cách này hay trả lời cả khi tài liệu chỉ nói về một chủ đề gần giống.\n\n"
        "Cách đo và so sánh hai grader nằm trong `docs/labs/06-agentic.md`.",
    "hyde":
        "**HyDE** (Hypothetical Document Embeddings): LLM viết thử một đoạn văn ngắn trả lời câu hỏi, "
        "như thể trích từ bài học. Agent tìm bằng đoạn văn đó, vì nó gần với cách bài học viết hơn câu hỏi, "
        "còn reranker vẫn chấm theo câu hỏi gốc.\n\n"
        "Bật lên thì mỗi câu hỏi tốn thêm một lần gọi LLM. Đoạn văn giả định có thể sai, nên nó chỉ dùng để tìm, "
        "không bao giờ đưa vào câu trả lời.",
    "step_back":
        "**Step-back:** LLM viết lại câu hỏi thành một câu tổng quát hơn (ví dụ từ một con số cụ thể lùi về "
        "khái niệm chứa nó), rồi agent tìm thêm bằng câu đó.\n\n"
        "Cách này giúp khi câu hỏi quá cụ thể so với cách bài học viết. Mỗi câu hỏi tốn thêm một lần gọi LLM.",
    "decompose":
        "**Decomposition:** LLM tách câu hỏi thành 2 đến 4 câu hỏi con, mỗi câu con là một lần tìm riêng.\n\n"
        "Cách này nhắm vào câu nhiều phần (`multi_hop`). Với câu hỏi đơn, các câu con thường lặp lại nhau và "
        "chiếm chỗ của truy vấn tốt hơn. Mỗi câu hỏi tốn thêm một lần gọi LLM.",
    "model_agent":
        "Cùng một model làm mọi node: router, viết truy vấn, chấm chunk, trả lời và kiểm tra.\n\n"
        "Agent gọi LLM nhiều lần cho một câu hỏi, nên model nhỏ trên CPU sẽ chậm. Model yếu cũng dễ "
        "quyết định sai ở router hoặc node chấm chunk.",
}


# --- Popup: bi-encoder và cross-encoder --------------------------------------------

# Ví dụ trong popup. Điểm là điểm thật, chạy bằng hai model mặc định trên máy (12/2026).
# Hai model dùng trong popup bi-encoder và cross-encoder (bảng ví dụ và tab "Tự thử").
POPUP_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
POPUP_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

EXAMPLE_QUESTION = "Định lý Bayes dùng để làm gì?"
EXAMPLE_TOPIC = ("Định lý Bayes là một định lý nổi tiếng trong xác suất thống kê, mang tên nhà toán học "
                 "Thomas Bayes, được nhắc đến trong nhiều giáo trình.")
EXAMPLE_ANSWER = ("Định lý Bayes cho phép cập nhật xác suất của một giả thuyết khi có thêm dữ liệu mới: "
                  "P(A|B) = P(B|A)·P(A) / P(B).")

BI_ENCODER_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eef4ff", color="#4a6fa5", fontname="Helvetica", fontsize=11];
  edge [color="#4a6fa5"];
  q  [label="Câu hỏi"];
  d  [label="Chunk"];
  m1 [label="Encoder", fillcolor="#dbe7ff"];
  m2 [label="Encoder\\n(cùng model)", fillcolor="#dbe7ff"];
  v1 [label="vector q\\n[0.12, -0.03, …]"];
  v2 [label="vector d\\n[0.09, 0.01, …]\\n(tính sẵn khi index)"];
  s  [label="cosine(q, d)\\n(chunk B ở tab 3: 0.887)", shape=ellipse, fillcolor="#fff4d6", color="#b8860b"];
  q -> m1 -> v1 -> s;
  d -> m2 -> v2 -> s;
}
"""

CROSS_ENCODER_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#eefaf0", color="#3c8d50", fontname="Helvetica", fontsize=11];
  edge [color="#3c8d50"];
  p [label="[CLS] câu hỏi [SEP] chunk [SEP]\\n(một chuỗi duy nhất)"];
  t [label="Transformer\\nself-attention qua mọi token\\ncủa CẢ câu hỏi lẫn chunk", fillcolor="#d5f2dc"];
  h [label="vector [CLS]\\n→ lớp linear"];
  s [label="điểm liên quan\\n(chunk B ở tab 3: 6.147)", shape=ellipse, fillcolor="#fff4d6", color="#b8860b"];
  p -> t -> h -> s;
}
"""


@st.dialog("Bi-encoder và cross-encoder khác nhau thế nào?", width="large")
def explain_encoders():
    st.markdown(
        "RAG trong bài này dùng hai loại model để đo mức liên quan giữa câu hỏi và chunk. "
        "Cả hai đều là transformer, khác nhau ở **cách đưa câu hỏi và chunk vào model**."
    )
    tab_bi, tab_cross, tab_example, tab_try = st.tabs(
        ["1 · Bi-encoder", "2 · Cross-encoder", "3 · Ví dụ: cùng chủ đề ≠ trả lời đúng", "4 · Tự thử"])

    with tab_bi:
        st.markdown(
            "**Bi-encoder** chính là *embedding model* (ở đây là `multilingual-e5-small`), dùng ở bước "
            "EMBED và RETRIEVE của trang 01 đến 03.\n\n"
            "Câu hỏi và chunk được đưa qua model **riêng rẽ**, mỗi bên ra một vector 384 chiều. "
            "Sau đó so hai vector bằng **cosine similarity**:"
        )
        st.graphviz_chart(BI_ENCODER_DOT)
        st.latex(r"\cos(q, d) = \frac{q \cdot d}{\lVert q \rVert \, \lVert d \rVert}")
        st.markdown(
            "- Cosine đo **góc** giữa hai vector, nằm trong khoảng −1 đến 1. Càng gần 1 thì hai vector "
            "càng cùng hướng, tức là nghĩa càng gần.\n"
            "- Vector đã được chuẩn hoá (độ dài = 1) nên cosine chỉ còn là tích vô hướng $q \\cdot d$, "
            "tính rất nhanh.\n"
            "- Với e5, điểm thực tế thường dồn trong khoảng hẹp, chừng 0,7–0,9. Vì vậy chênh 0,02 "
            "cũng đủ đổi thứ hạng.\n\n"
            "**Điểm mạnh:** vector của chunk tính sẵn một lần lúc index. Khi có câu hỏi, chỉ cần embed "
            "câu hỏi rồi tìm vector gần nhất trong vector DB, nên tìm được trong cả kho rất nhanh.\n\n"
            "**Điểm yếu:** model nén cả chunk thành một vector **trước khi biết câu hỏi là gì**. "
            "Vector giữ được \"chunk này nói về chủ đề gì\", nhưng không giữ được \"chunk này có trả lời "
            "câu hỏi X không\". Hai đoạn cùng chủ đề sẽ nằm gần nhau dù chỉ một đoạn có câu trả lời."
        )

    with tab_cross:
        st.markdown(
            "**Cross-encoder** (ở đây là `mmarco-mMiniLMv2`) là model reranker ở trang 04. "
            "Nó **không tạo vector** cho từng bên. Câu hỏi và chunk được ghép thành **một chuỗi** rồi "
            "đưa qua model cùng lúc (ký hiệu `[CLS]`, `[SEP]` cụ thể tuỳ tokenizer):"
        )
        st.graphviz_chart(CROSS_ENCODER_DOT)
        st.markdown("Bên trong, mỗi lớp transformer tính **attention** giữa mọi cặp token:")
        st.latex(r"\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V")
        st.markdown(
            "- Mỗi token tự hỏi \"mình nên chú ý tới token nào\", và vì câu hỏi với chunk nằm chung "
            "một chuỗi, token của câu hỏi **nhìn thẳng được token của chunk** và ngược lại.\n"
            "- Ví dụ cụm *\"dùng để làm gì\"* trong câu hỏi có thể dồn attention vào *\"cho phép cập nhật "
            "xác suất\"* trong chunk. Bi-encoder không làm được việc này, vì hai bên không bao giờ gặp nhau "
            "trong model.\n"
            "- Sau lớp cuối, vector của token `[CLS]` đi qua một lớp linear, ra **một con số** "
            "(logit). Con số này **không phải cosine**: không bị chặn trong −1..1, có thể âm. "
            "Muốn đọc như xác suất thì qua sigmoid. Điểm chỉ dùng để **so các chunk với nhau** khi chấm "
            "bằng cùng một model.\n\n"
            "**Điểm mạnh:** chấm đúng câu hỏi cụ thể, phân biệt được \"cùng chủ đề\" với \"trả lời đúng\".\n\n"
            "**Điểm yếu:** không tính sẵn được gì. Mỗi cặp (câu hỏi, chunk) phải chạy cả model một lần, "
            "nên chỉ dùng để chấm lại khoảng 20 ứng viên, không dùng để tìm trong cả kho."
        )
        st.markdown("**So sánh nhanh**")
        st.table({
            "": ["Input", "Output", "Cơ chế", "Tính sẵn cho chunk", "Tốc độ", "Dùng ở"],
            "Bi-encoder": ["câu hỏi và chunk riêng rẽ", "2 vector → cosine similarity (−1..1)",
                           "so vector sau khi encode", "có, lúc index", "rất nhanh, tìm cả kho",
                           "RETRIEVE (trang 01–03)"],
            "Cross-encoder": ["cặp (câu hỏi, chunk) ghép chung", "1 điểm liên quan (logit, không chặn)",
                              "attention giữa token hai bên", "không", "chậm, vài chục cặp",
                              "RERANK (trang 04–07)"],
        })

    with tab_example:
        st.markdown(f"**Câu hỏi:** {EXAMPLE_QUESTION}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Chunk A: cùng chủ đề, không trả lời**")
            st.info(EXAMPLE_TOPIC)
        with right:
            st.markdown("**Chunk B: trả lời đúng câu hỏi**")
            st.success(EXAMPLE_ANSWER)
        st.table({
            "Chunk": ["A · cùng chủ đề", "B · trả lời đúng"],
            "Bi-encoder (cosine)": ["0.910", "0.887"],
            "Hạng theo bi-encoder": ["🥇 1", "2"],
            "Cross-encoder (logit)": ["4.388", "6.147"],
            "Sigmoid": ["0.988", "0.998"],
            "Hạng sau rerank": ["2", "🥇 1"],
        })
        st.caption("Điểm thật, chạy bằng `intfloat/multilingual-e5-small` và "
                   "`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`. Đổi model thì con số sẽ khác. "
                   "Thử lại ở tab **4 · Tự thử**.")
        st.markdown(
            "**Vì sao bi-encoder xếp A lên đầu?** A lặp lại gần đủ các chữ của câu hỏi (\"Định lý Bayes\", "
            "\"xác suất\") và nói *về* định lý Bayes. Vector của A vì vậy rất gần vector câu hỏi. Nhưng A "
            "không hề nói Bayes **dùng để làm gì**.\n\n"
            "**Vì sao cross-encoder đảo lại?** Model đọc cả cặp cùng lúc, nên cụm *\"dùng để làm gì\"* khớp "
            "với *\"cho phép cập nhật xác suất… khi có thêm dữ liệu mới\"* trong B. B lên hạng 1.\n\n"
            "Đây đúng là lỗi \"nói về cùng chủ đề\" ≠ \"trả lời đúng câu hỏi\" mà rerank sinh ra để sửa. "
            "Trong RAG, nếu chỉ lấy top 1 thì không rerank sẽ đưa A cho LLM, và LLM không có gì để trả lời."
        )
        st.warning(
            "Cross-encoder nhỏ không phải lúc nào cũng đúng. Với câu *\"Đạo hàm của hàm hợp được tính như "
            "thế nào?\"*, chính model mMiniLM này vẫn xếp một đoạn giới thiệu chung về đạo hàm (0.955) "
            "trên đoạn nêu quy tắc dây chuyền (−1.197). Vì vậy trang 04 chấm MRR trước và sau rerank "
            "trên golden set, thay vì mặc định rerank luôn tốt hơn."
        )

    with tab_try:
        st.markdown("Sửa câu hỏi và hai chunk rồi bấm **Chấm điểm** để chạy cả hai model trên máy. "
                    "Lần đầu phải nạp model, mất vài giây.")
        question = st.text_input("Câu hỏi", EXAMPLE_QUESTION, key="enc_try_q")
        chunk_a = st.text_area("Chunk A", EXAMPLE_TOPIC, key="enc_try_a", height=90)
        chunk_b = st.text_area("Chunk B", EXAMPLE_ANSWER, key="enc_try_b", height=90)
        if st.button("Chấm điểm", type="primary", key="enc_try_run"):
            with st.spinner("Đang nạp model và chấm điểm..."):
                try:
                    rows = score_pair(question, [chunk_a, chunk_b])
                except Exception as error:  # ví dụ: chưa tải model và đang mất mạng
                    st.error(f"Không chạy được model: {error}")
                    return
            st.table(rows)
            st.caption("Hạng chỉ so giữa A và B. Cosine và logit có thang khác nhau, "
                       "không so trực tiếp hai con số đó với nhau.")


def score_pair(question: str, chunks: list[str]) -> dict:
    """Chấm cosine (bi-encoder) và điểm cross-encoder cho từng chunk, trả về bảng để hiển thị."""
    import math

    # Import ở đây để tránh vòng import: các trang import ui_help, ui_help lại cần hàm của trang.
    from app_04_reranking import cached_reranker

    # Popup dùng đúng hai model của ví dụ (e5-small và mmarco), để số tự chạy khớp với bảng ví dụ
    # và cột "Sigmoid" có nghĩa (mmarco trả logit). Mặc định của các trang có thể là model khác.
    embeddings = cached_embeddings(POPUP_EMBEDDING_MODEL)
    q_vec = embeddings.embed_query(question)
    d_vecs = embeddings.embed_documents(chunks)
    # Vector đã chuẩn hoá nên cosine = tích vô hướng.
    cosines = [sum(a * b for a, b in zip(q_vec, d)) for d in d_vecs]

    reranker, _ = cached_reranker(POPUP_RERANKER_MODEL)
    logits = [float(s) for s in reranker.predict([(question, c) for c in chunks])]

    def ranks(scores):
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return {i: position for position, i in enumerate(order, start=1)}

    bi_rank, cross_rank = ranks(cosines), ranks(logits)
    names = [chr(ord("A") + i) for i in range(len(chunks))]
    return {
        "Chunk": names,
        "Bi-encoder (cosine)": [f"{c:.3f}" for c in cosines],
        "Hạng bi-encoder": [bi_rank[i] for i in range(len(chunks))],
        "Cross-encoder (logit)": [f"{s:.3f}" for s in logits],
        "Sigmoid": [f"{1 / (1 + math.exp(-s)):.3f}" for s in logits],
        "Hạng cross-encoder": [cross_rank[i] for i in range(len(chunks))],
    }


@st.cache_resource(show_spinner=False)
def cached_embeddings(model_name: str):
    """Nạp embedding model một lần cho popup (cùng cách nạp với các trang)."""
    from app_02_chunking import step01
    return step01.get_embeddings(model_name)


def encoder_button(key: str, label: str = "❓ Bi-encoder vs cross-encoder") -> None:
    """Nút mở popup. key phải khác nhau nếu đặt nhiều nút trên cùng một trang."""
    if st.button(label, key=key, help="Mở popup giải thích hai loại model, kèm ví dụ có điểm thật.",
                 width="stretch"):
        explain_encoders()


# --- Chọn embedding model và ngưỡng rerank (dùng chung cho các trang) ----------------

OTHER_MODEL = "Khác (tự nhập tên trên Hugging Face)"


def embedding_model_picker(key: str = "embedding_model") -> str:
    """Ô chọn embedding model ở thanh bên. Trả về tên model trên Hugging Face.

    Danh sách lấy từ rag_lib.EMBEDDING_MODELS. Model đặt trong .env (EMBEDDING_MODEL) được
    chọn sẵn; nếu tên đó không có trong danh sách thì nó được thêm vào đầu danh sách.
    Chọn "Khác" thì hiện ô gõ tên, như cách làm cũ.
    """
    import rag_lib

    names = list(rag_lib.EMBEDDING_MODELS)
    default = rag_lib.EMBEDDING_MODEL
    if default not in names:
        names.insert(0, default)
    choice = st.selectbox("Embedding model", names + [OTHER_MODEL], index=names.index(default),
                          key=key, help=HELP["embedding_model"])
    if choice == OTHER_MODEL:
        return st.text_input("Tên embedding model trên Hugging Face", default, key=f"{key}_custom").strip()
    note = rag_lib.EMBEDDING_MODELS.get(choice)
    if note:
        st.caption(note)
    return choice


def rerank_threshold_controls(reranker_name: str, disabled: bool = False,
                              key: str = "rerank_threshold") -> tuple[float | None, float | None]:
    """Một checkbox và hai ô số cho ngưỡng điểm rerank (xem rag_lib.apply_rerank_threshold).

    Trả về (threshold, floor), hoặc (None, None) khi tắt. Giá trị gợi ý lấy từ
    rag_lib.RERANK_THRESHOLDS, vì mỗi cross-encoder chấm điểm theo một thang riêng.
    """
    import rag_lib

    suggested = rag_lib.RERANK_THRESHOLDS.get(reranker_name)
    use = st.checkbox("Từ chối khi điểm rerank quá thấp", value=suggested is not None and not disabled,
                      disabled=disabled or suggested is None, key=key, help=HELP["rerank_threshold"])
    if suggested is None and not disabled:
        st.caption("Model này chưa có ngưỡng được dò sẵn, nên ô này đang tắt.")
    if not use or disabled or suggested is None:
        return None, None
    threshold = st.number_input("Ngưỡng giữ chunk", value=float(suggested[0]), step=0.01, format="%.4f",
                                key=f"{key}_value_{reranker_name}", help=HELP["rerank_threshold"])
    floor = st.number_input("Mức sàn (dưới mức này thì từ chối)", value=float(suggested[1]), step=0.001,
                            format="%.4f", key=f"{key}_floor_{reranker_name}", help=HELP["rerank_floor"])
    return threshold, min(floor, threshold)


# --- Hit rate @k và MRR -------------------------------------------------------------

def explain_retrieval_metrics(k: int) -> None:
    """Khung giải thích hit rate @k và MRR, kèm một ví dụ tính tay. Đặt trong mục SCORE."""
    with st.container(border=True):
        st.markdown(
            f"**Hit rate @{k} và MRR là gì?**\n\n"
            "Golden set là danh sách câu hỏi, mỗi câu kèm một *đoạn bằng chứng* (evidence) mà chunk "
            f"đúng phải chứa. Với mỗi câu, mình chạy tìm kiếm lấy top {k}, rồi xem chunk chứa bằng chứng "
            "đứng hạng mấy. Chỉ tính các câu có đáp án (N câu).\n\n"
            f"- **Hit rate @{k}**: tỉ lệ câu hỏi có chunk đúng nằm trong top {k}. Chỉ quan tâm *có hay "
            f"không*, đứng hạng 1 hay hạng {k} đều tính như nhau.\n"
            "- **MRR** (Mean Reciprocal Rank, trung bình của nghịch đảo hạng): mỗi câu được **1 / hạng** "
            f"của chunk đúng (hạng 1 → 1, hạng 2 → 0,5, hạng 3 → 0,33, không có trong top {k} → 0), rồi "
            "lấy trung bình. MRR thưởng cho việc đưa chunk đúng lên **sát đầu**, vì LLM đọc kỹ các chunk "
            "đầu hơn, và rerank chỉ giữ lại vài chunk."
        )
        st.latex(r"\text{Hit rate@}k = \frac{\text{số câu có chunk đúng trong top } k}{N}"
                 r"\qquad \text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{hạng}_i}")
        st.markdown("**Ví dụ tính tay** với 4 câu hỏi, k = 4:")
        st.table({
            "câu": ["1", "2", "3", "4"],
            "hạng của chunk đúng": ["1", "3", "không có trong top 4", "2"],
            "trúng @4": ["✅", "✅", "❌", "✅"],
            "trúng @1": ["✅", "❌", "❌", "❌"],
            "1 / hạng": ["1", "0,333", "0", "0,5"],
        })
        st.markdown(
            "- Hit rate @4 = 3 / 4 = **0,75**\n"
            "- Hit rate @1 = 1 / 4 = **0,25**\n"
            "- MRR = (1 + 0,333 + 0 + 0,5) / 4 = **0,458**\n\n"
            "Cả hai đều từ 0 đến 1, càng cao càng tốt. Hai phương pháp có cùng hit rate thì phương pháp "
            "nào MRR cao hơn là phương pháp đưa chunk đúng lên đầu tốt hơn."
        )


# --- Bảng thuật ngữ (glossary) cuối mỗi trang ----------------------------------------

GLOSSARY = {
    # Nền tảng
    "RAG": "Retrieval-Augmented Generation. Tìm vài đoạn tài liệu liên quan rồi đưa vào prompt, để LLM "
           "trả lời dựa trên tài liệu của bạn, không chỉ dựa vào những gì model đã học.",
    "LLM": "Large Language Model, model sinh văn bản (gemma4 qua Ollama, Claude qua API). Trong RAG, LLM là "
           "bước cuối: đọc các chunk và viết câu trả lời.",
    "Chunk": "Một đoạn nhỏ cắt ra từ tài liệu. RAG tìm và đưa cho LLM theo đơn vị chunk, không đưa cả file.",
    "Chunk size": "Độ dài tối đa của một chunk, tính bằng ký tự (không phải token).",
    "Chunk overlap": "Số ký tự cuối chunk trước được lặp lại ở đầu chunk sau, để một ý nằm vắt qua ranh giới "
                     "vẫn có mặt trọn vẹn trong một chunk.",
    "Embedding": "Biến một đoạn chữ thành vector sao cho hai đoạn gần nghĩa có vector gần nhau.",
    "Embedding model": "Model tạo embedding, mặc định là `Qwen3-Embedding-0.6B`. Câu hỏi và chunk được "
                       "encode riêng rẽ, nên còn gọi là bi-encoder.",
    "Vector": "Dãy số biểu diễn nghĩa của một đoạn chữ. Với Qwen3-Embedding-0.6B, mỗi vector có 1024 con "
              "số; với e5-small là 384.",
    "Cosine similarity": "Độ giống nhau giữa hai vector, đo bằng góc giữa chúng, từ −1 đến 1. Càng gần 1 thì "
                         "hai đoạn chữ càng gần nghĩa. Khi tìm theo vector, chunk được xếp hạng theo điểm này.",
    "Vector DB (Qdrant)": "Nơi lưu vector của mọi chunk trên disk và tìm nhanh các vector gần nhất với vector "
                          "câu hỏi. Nhờ vậy, khởi động lại app thì không phải embed lại.",
    "Collection": "Một \"bảng\" trong vector DB. Mỗi tổ hợp (dữ liệu, chiến lược chunking, kích thước, overlap, "
                  "embedding model) được lưu thành một collection riêng.",
    "Retrieve": "Bước tìm các chunk liên quan nhất tới câu hỏi.",
    "Top k": "k kết quả đứng đầu danh sách sau khi tìm (hoặc sau khi rerank). Bạn chỉnh k ở thanh bên.",
    "Prompt": "Toàn bộ nội dung gửi cho LLM: system prompt, các chunk (context) và câu hỏi.",
    "System prompt": "Phần hướng dẫn cố định cho LLM, ví dụ chỉ trả lời từ tài liệu, không biết thì nói "
                     "không biết.",
    "Token": "Đơn vị chữ mà model đọc, thường là một từ hoặc một mảnh từ. Model giới hạn số token đọc được, "
             "API tính phí theo token.",
    "Provider": "Nơi chạy LLM: `ollama` chạy model ngay trên máy, `anthropic` gọi Claude qua API.",
    "Cache": "Lưu kết quả của phần chậm (nạp tài liệu, embed, tải model) để lần sau dùng lại ngay.",
    "Ký hiệu bước (1, 2, 5a, 5b…)": "Số thứ tự bước trong pipeline của trang. Chữ a, b, c là các bước con "
                                    "của cùng một bước, tách ra để xem từng phần. Ví dụ ở trang 03, 5a, 5b, 5c "
                                    "đều thuộc bước 5 RETRIEVE.",

    # Chunking
    "Chunking": "Cách cắt tài liệu thành chunk. Cắt khéo thì mỗi chunk chứa trọn một ý, retrieve dễ trúng hơn.",
    "A. Kích thước cố định": "Cứ N ký tự cắt một lần, kể cả giữa một từ. Dùng làm mốc để so sánh.",
    "B. Đệ quy (recursive)": "Tách theo đoạn văn, chưa đủ nhỏ thì theo dòng, rồi theo câu, rồi theo từ. "
                             "Chunk ít khi bị cắt đôi một câu.",
    "C. Theo tiêu đề": "Mỗi mục theo tiêu đề (#, ##, ###) thành một chunk, chunk mở đầu bằng dòng "
                       "[file | mục > mục con].",
    "D, E. Context-aware": "Gắn thêm 1–2 câu do LLM viết để chunk tự nói mình thuộc bài nào, nói về gì. "
                           "D: một câu tóm tắt cho cả tài liệu. E: câu riêng cho từng chunk "
                           "(Contextual Retrieval của Anthropic).",
    "Chunk dừng giữa câu ✂️": "Chunk kết thúc khi câu chưa xong, thường do cắt cố định. Thông tin bị chia đôi "
                              "nên cả hai nửa đều khó khớp với câu hỏi.",

    # Chấm điểm retrieval
    "Golden set": "Bộ câu hỏi soạn sẵn, mỗi câu kèm đoạn bằng chứng, dùng để chấm điểm.",
    "Evidence (bằng chứng)": "Đoạn chữ mà chunk đúng phải chứa. Chunk chứa evidence được đánh dấu ✅.",
    "Hit rate @k": "Tỉ lệ câu hỏi có chunk chứa evidence nằm trong top k. Hit rate @4 = 0,75 nghĩa là 3/4 câu "
                   "tìm được chunk đúng trong 4 kết quả đầu.",
    "Hit rate @1": "Như hit rate @k nhưng chỉ tính hạng 1: tỉ lệ câu có chunk đúng đứng ngay đầu.",
    "MRR": "Mean Reciprocal Rank. Mỗi câu được 1/hạng của chunk đúng (hạng 1 → 1, hạng 2 → 0,5, không có "
           "trong top k → 0), rồi lấy trung bình. Càng gần 1 thì chunk đúng càng sát đầu.",
    "Nhóm câu hỏi (category)": "Nhóm thử nghiệm trong bộ câu hỏi riêng của trang. MRR theo nhóm cho thấy mỗi "
                               "phương pháp mạnh, yếu ở kiểu câu hỏi nào.",

    # Hybrid search
    "Hybrid search": "Tìm cùng lúc bằng từ khoá (BM25) và bằng vector, rồi gộp hai danh sách xếp hạng.",
    "BM25": "Thuật toán tìm theo từ khoá: chunk chứa nhiều từ *hiếm* của câu hỏi thì điểm cao. BM25 không "
            "hiểu nghĩa, nhưng bắt rất tốt thuật ngữ, công thức, tên riêng. Điểm BM25 không có giới hạn trên.",
    "Tokenize": "Cắt chữ thành các từ (token) để BM25 đếm. Ở đây: chữ thường, chuẩn hoá dấu NFC, tách bằng "
                "`\\w+`, thêm cặp từ đứng cạnh nhau.",
    "NFC": "Một cách chuẩn hoá Unicode. Chữ “ệ” gõ theo hai cách khác nhau sẽ thành cùng một chuỗi byte, "
           "nhờ vậy vẫn khớp nhau.",
    "Cặp từ (bigram)": "Hai âm tiết đứng cạnh nhau, ví dụ “xác suất”. Tiếng Việt cần cặp từ, vì nếu chỉ tách theo "
                       "dấu cách thì “xác suất” chỉ còn “xác” + “suất”.",
    "IDF": "Inverse Document Frequency, trọng số cho biết một từ hiếm cỡ nào: "
           "ln((N − n + 0,5) / (n + 0,5)), với N là số chunk, n là số chunk chứa từ đó. Từ hiếm thì IDF cao.",
    "Tần suất từ f(t, D)": "Số lần từ t xuất hiện trong chunk D. BM25 cho điểm tăng theo f nhưng chậm dần "
                           "(bão hoà).",
    "avgdl": "Average document length, độ dài trung bình của một chunk (tính bằng số token). Chunk dài hơn "
             "avgdl bị BM25 trừ điểm nhẹ.",
    "k1, b": "Hai tham số của BM25: k1 = 1,5 quyết định f bão hoà nhanh hay chậm, b = 0,75 quyết định phạt độ "
             "dài chunk nặng hay nhẹ.",
    "RRF": "Reciprocal Rank Fusion. Chunk có mặt trong danh sách nào thì nhận 1 / (k + hạng) điểm từ danh sách "
           "đó, rồi cộng lại. RRF chỉ dùng hạng, nên gộp được BM25 và cosine dù hai bên có thang điểm khác nhau.",
    "Hằng số RRF": "Số k trong 1 / (k + hạng), mặc định 60. k nhỏ thì hạng đầu được tính nặng hơn hẳn.",
    "Ứng viên (candidates)": "Số chunk mỗi phương pháp trả về trước khi gộp (trang 03), hoặc trước khi rerank "
                             "(trang 04 trở đi).",
    "Fusion": "Bước gộp nhiều danh sách xếp hạng thành một.",

    # Rerank
    "Reranking": "Chấm điểm lại danh sách ứng viên bằng một model chính xác hơn (cross-encoder), rồi giữ top k.",
    "Bi-encoder": "Encode câu hỏi và chunk riêng rẽ thành hai vector rồi so bằng cosine. Cách này nhanh vì vector của "
                  "chunk tính sẵn được, nhưng hay nhầm “cùng chủ đề” với “trả lời đúng”.",
    "Cross-encoder": "Đọc câu hỏi và chunk ghép chung một chuỗi, cho ra một điểm liên quan. Cách này chính xác "
                     "hơn nhưng chậm, nên chỉ chạy trên vài chục ứng viên.",
    "Attention": "Cơ chế trong transformer: mỗi token tính xem nên chú ý tới token nào khác. Ở cross-encoder, token "
                 "của câu hỏi chú ý thẳng tới token của chunk.",
    "Logit": "Điểm thô ở đầu ra của cross-encoder, không bị chặn, có thể âm. Điểm này chỉ dùng để so các chunk với nhau.",
    "Sigmoid": "Hàm 1 / (1 + e^−x), biến logit thành số từ 0 đến 1 để đọc như xác suất.",
    "Tầng 1: recall": "Tìm nhanh, lấy rộng (hybrid search), ưu tiên không bỏ sót chunk đúng.",
    "Tầng 2: precision": "Chấm kỹ (cross-encoder), ưu tiên đưa chunk đúng lên đầu.",
    "▲ / ▼": "Chunk được rerank kéo lên (▲) hay đẩy xuống (▼) bao nhiêu hạng so với hybrid search.",
    "mMARCO": "Bản dịch đa ngôn ngữ (có tiếng Việt) của MS MARCO, bộ dữ liệu tìm kiếm dùng để train reranker.",

    # Citations
    "Citation (trích dẫn)": "Ký hiệu [n] trong câu trả lời, cho biết ý đó lấy từ nguồn số n.",
    "Nguồn [n]": "Chunk thứ n trong prompt. Các chunk được đánh số [1] đến [k] để LLM trích dẫn.",
    "Grounding (bám nguồn)": "Mọi ý trong câu trả lời đều có trong nguồn được trích.",
    "Hallucination": "Model viết ra ý không có trong nguồn (bịa), dù nghe có vẻ hợp lý.",
    "Ngưỡng trùng từ": "Tỉ lệ từ của một câu phải có trong nguồn được trích để coi là nguồn chứa ý đó.",
    "Nguồn yếu 🟡": "Câu có trích dẫn nhưng tỉ lệ từ có trong nguồn thấp hơn ngưỡng: có thể trích sai chỗ, "
                   "hoặc model chỉ diễn đạt lại bằng từ khác.",
    "Citations API": "Tính năng của Claude: API tự trả về nguyên văn đoạn được trích cho từng ý, không cần "
                     "nhờ model tự ghi [n].",

    # Evaluation
    "Evaluation": "Chạy cả pipeline trên golden set rồi chấm điểm retrieval lẫn câu trả lời, để so các cấu "
                  "hình bằng con số.",
    "Judge (LLM-as-judge)": "Dùng một LLM đọc câu hỏi, nguồn và câu trả lời rồi chấm điểm.",
    "Faithfulness": "Câu trả lời có bám nguồn không: mọi ý đều có trong chunk, không bịa thêm.",
    "Answer relevance": "Câu trả lời có trả lời đúng câu hỏi không.",
    "Từ chối đúng": "Câu không có trong tài liệu mà model trả lời là không biết.",
    "Từ chối nhầm": "Câu có đáp án trong tài liệu mà model lại nói không có thông tin.",
    "Câu không có đáp án": "Câu hỏi cố ý nằm ngoài tài liệu (ví dụ giá vé máy bay), dùng để chấm việc từ chối.",
    "MRR@k": "MRR chỉ xét top k: chunk đúng nằm ngoài top k tính là 0.",

    # Agentic RAG
    "Agentic RAG": "RAG mà LLM tự quyết định từng bước: có cần tìm không, tìm bằng truy vấn nào, chunk có dùng "
                   "được không, câu trả lời đã bám nguồn chưa. Bước nào chưa đạt thì quay lại làm.",
    "Graph (LangGraph)": "Luồng xử lý viết thành các node nối bằng cạnh. LangGraph chạy graph và giữ trạng thái "
                         "giữa các node.",
    "Node": "Một bước trong graph, ví dụ route, retrieve, generate.",
    "route": "Node đầu tiên: quyết định câu hỏi cần tìm trong tài liệu hay trả lời thẳng (ví dụ chào hỏi).",
    "rewrite_query": "Viết câu hỏi thành 1 đến 3 truy vấn tìm kiếm.",
    "grade_documents": "LLM chấm từng chunk: có giúp trả lời câu hỏi không. Không chunk nào dùng được thì quay "
                       "lại rewrite_query.",
    "generate": "Viết câu trả lời kèm trích dẫn [n] từ các chunk được giữ lại.",
    "check_grounding": "Kiểm tra câu trả lời có bám nguồn không. Chưa bám thì quay lại generate.",
    "Lượt thử lại": "Mỗi lần graph quay lại rewrite_query hoặc generate tính là một lượt. Hết lượt thì dừng.",
    "Trace": "Nhật ký của từng node: prompt, output thô, quyết định, lý do, thời gian.",
    "Fallback": "Đường lui khi không đọc được JSON do LLM trả về, để graph vẫn chạy tiếp.",
    # Trang bonus 08–10
    "Logging": "Việc ghi lại những gì hệ thống đã làm. Nhờ log, bạn biết lỗi xảy ra ở đâu mà không phải chạy lại.",
    "Trace (một câu hỏi)": "Toàn bộ những gì pipeline làm cho một câu hỏi, từ lúc nhận tới lúc trả lời. Mỗi trace "
                           "có một trace_id riêng và gồm nhiều span.",
    "Span": "Một tầng bên trong trace, ví dụ retrieve.bm25 hay generate. Span ghi đầu vào, đầu ra, thời gian chạy "
            "và lỗi nếu có.",
    "trace_id": "Mã định danh của một trace. Mọi span và feedback của cùng một câu hỏi đều mang mã này, nên ghép "
                "lại được với nhau.",
    "JSONL": "Định dạng file mà mỗi dòng là một object JSON. Ghi thêm dòng mới rất nhanh, và pandas hay jq đọc "
             "được ngay.",
    "Mức log (INFO, WARNING, ERROR)": "Mức độ nghiêm trọng của một dòng log. INFO là hoạt động bình thường, "
                                      "WARNING là có gì đó bất thường nhưng vẫn chạy, ERROR là một tầng hỏng hẳn.",
    "Failure point (FP)": "Một trong 7 điểm mà hệ thống RAG có thể hỏng, theo paper của Barnett và cộng sự "
                          "(CAIN 2024), từ FP1 Missing Content tới FP7 Incomplete.",
    "Giới hạn context": "Độ dài tối đa của phần tài liệu được ghép vào prompt. Chunk làm vượt giới hạn sẽ bị bỏ, "
                        "và đó là nguồn gốc của lỗi FP3.",
    "Latency p50 / p95": "Thời gian chạy mà 50% (hoặc 95%) số lần chạy nhanh hơn. p95 cho thấy các lần chạy chậm "
                         "bất thường mà con số trung bình che mất.",
    "PII": "Personally Identifiable Information, thông tin nhận diện được một người: tên, email, số điện thoại, "
           "số thẻ. Cần che PII trước khi ghi log.",
    "Lấy mẫu (sampling)": "Chỉ lưu một phần trace để giảm dung lượng, ví dụ lưu hết trace lỗi nhưng chỉ 5–10% "
                          "trace bình thường.",
    "OpenTelemetry": "Chuẩn mở để ghi trace. Langfuse, Phoenix và nhiều công cụ khác đều nhận dữ liệu theo chuẩn "
                     "này, nên đổi công cụ không phải viết lại code ghi trace.",
    "Langfuse, Phoenix": "Hai công cụ mã nguồn mở để xem trace và chấm điểm hệ thống LLM. Langfuse tự host được, "
                         "Phoenix gọn nhẹ để chạy trên máy khi debug.",
    "Ingestion": "Toàn bộ bước biến file gốc thành chunk tìm được: nhận diện loại file, trích nội dung, làm sạch, "
                 "gắn metadata.",
    "Magic bytes": "Vài byte đầu file cho biết loại file thật, ví dụ PDF luôn bắt đầu bằng %PDF. Cách này đáng tin "
                   "hơn đuôi file, vì đuôi file đổi được tuỳ ý.",
    "Parser": "Đoạn code đọc một loại file và trích ra nội dung. Mỗi loại file cần parser riêng.",
    "Metadata": "Thông tin đi kèm chunk nhưng không phải nội dung, ví dụ tên file, số trang, giây bắt đầu, quyền "
                "truy cập.",
    "OCR": "Optical Character Recognition, nhận dạng chữ trong ảnh. Bản scan và ảnh chụp cần OCR thì mới có text "
           "để index.",
    "VLM": "Vision-Language Model, model đọc được cả ảnh lẫn chữ. Trong RAG, VLM thường được dùng để viết mô tả "
           "cho ảnh, biểu đồ, sơ đồ.",
    "ColPali": "Một cách retrieve tài liệu bằng ảnh trang thay vì text. Mỗi trang được chia thành nhiều mảnh nhỏ "
               "(patch), mỗi mảnh có một vector riêng.",
    "Late interaction": "Cách so khớp mà từng từ của câu hỏi được so với từng vector của tài liệu, rồi mới cộng "
                        "điểm lại. ColPali dùng cách này.",
    "ASR": "Automatic Speech Recognition, chuyển tiếng nói thành chữ, ví dụ Whisper. Kết quả là transcript có "
           "timestamp.",
    "Diarization": "Việc xác định ai đang nói ở từng đoạn của bản ghi âm.",
    "Timestamp": "Mốc thời gian của một đoạn audio hay video. Nhờ timestamp trong metadata, citation trỏ được tới "
                 "đúng giây.",
    "Hash (SHA-256)": "Dấu vân tay của nội dung file. Hai file cùng nội dung thì cùng hash, nên dùng hash để bỏ "
                      "file trùng và biết file nào đã đổi.",
    "Encoding (UTF-8, Windows-1258)": "Cách lưu chữ thành byte. Tài liệu tiếng Việt cũ trên Windows hay dùng "
                                      "Windows-1258; đọc nhầm thành UTF-8 thì mất dấu.",
    "Quarantine": "Thư mục cách ly cho file lạ, file độc hoặc file parser không đọc được. File nằm đó chờ người "
                  "xem, không được index.",
    "Zip bomb": "File nén rất nhỏ nhưng giải nén ra hàng GB, làm đầy ổ đĩa hoặc treo máy.",
    "Zip slip": "File trong zip có đường dẫn kiểu ../../ để khi giải nén thì ghi ra ngoài thư mục đích.",
    "Whitelist": "Danh sách những loại được phép. Loại nào không có trong danh sách thì bị chặn.",
    "Text-to-SQL": "Cho LLM viết câu SQL từ câu hỏi, rồi chạy SQL trên bảng. Cách này hợp với câu hỏi cần tính "
                   "toán mà embedding không làm được.",
    "Router": "Bước đọc câu hỏi rồi chọn đường xử lý, ví dụ câu tra cứu thì đi RAG, câu cần tổng hợp số liệu thì "
              "đi text-to-SQL.",
    "Prompt injection gián tiếp": "Câu lệnh được giấu trong tài liệu, ví dụ chữ ẩn trong HTML. Khi tài liệu được "
                                  "đưa vào prompt, model có thể làm theo câu lệnh đó.",
    "Schema chung": "Bộ trường metadata giống nhau cho mọi loại file, để các bước sau không cần biết file gốc là "
                    "PDF hay audio.",
    "Multi-hop": "Câu hỏi cần nhiều lần tìm, vì ý sau phụ thuộc vào kết quả của ý trước.",
    "GraphRAG": "Cách làm RAG có thêm một graph gồm các khái niệm và quan hệ giữa chúng. Lúc hỏi, hệ thống đi "
                "theo các cạnh của graph để tìm chunk, thay vì chỉ so chữ hay so vector.",
    "Entity": "Một khái niệm mà tài liệu nhắc tới, ví dụ \"chuỗi Markov\" hay \"phân kỳ KL\". Mỗi entity là "
              "một node trong graph và nhớ nó xuất hiện ở những chunk nào.",
    "Quan hệ (relation)": "Một câu nối hai entity mà LLM đọc được trong chunk, ví dụ \"PageRank tính phân phối "
                          "dừng của chuỗi Markov\". Mỗi quan hệ là một cạnh trong graph.",
    "Knowledge graph": "Graph mà node là các khái niệm và cạnh là quan hệ giữa chúng. Ở bài 11, graph này do "
                       "LLM dựng từ chính tài liệu trong data/.",
    "Trích xuất entity (extraction)": "Bước LLM đọc từng chunk và trả về JSON gồm entity và quan hệ. Đây là "
                                      "bước chậm nhất của GraphRAG, nên kết quả được lưu vào cache.",
    "Entity resolution": "Việc quyết định hai tên có phải cùng một khái niệm không, ví dụ \"phân kỳ KL\" và "
                         "\"KL divergence\". Gộp thiếu thì graph bị rời rạc, gộp ẩu thì hai khái niệm khác "
                         "nhau bị dính vào nhau.",
    "Alias": "Tên khác của cùng một entity, thường là tên tiếng Anh hoặc chữ viết tắt. Bài 11 dùng alias để "
             "gộp node và để khớp câu hỏi viết bằng tên khác.",
    "Seed": "Entity của câu hỏi, tức điểm xuất phát của graph search. Seed được tìm bằng cách so tên entity "
            "với câu hỏi, theo chữ trùng hoặc theo embedding.",
    "Hop": "Một bước đi theo một cạnh của graph. Với 1 hop, graph search lấy thêm chunk của các entity nằm "
           "ngay cạnh seed.",
    "Hàng xóm (neighbour)": "Entity nối trực tiếp với một entity khác bằng một cạnh.",
    "Hub": "Entity có rất nhiều cạnh, ví dụ \"ma trận\". Hub xuất hiện ở quá nhiều chunk nên ít giúp phân "
           "biệt chunk nào đúng, vì vậy điểm của nó bị chia nhỏ.",
    "Cầu nối (bridge)": "Chunk nêu quan hệ giữa hai entity của câu hỏi. Câu hỏi multi-hop thường cần đúng "
                        "chunk này, nên graph search cho nó điểm cao nhất.",
    "Local search": "Graph search bắt đầu từ entity của câu hỏi rồi đi ra xung quanh. Cách này hợp với câu "
                    "hỏi về những khái niệm cụ thể.",
    "Global search": "Trả lời từ bản tóm tắt của các cộng đồng thay vì từ chunk. Cách này hợp với câu hỏi "
                     "tổng quát như \"tài liệu nói về những chủ đề nào\".",
    "Cộng đồng (community)": "Một nhóm entity nối với nhau dày đặc hơn với phần còn lại của graph. Mỗi "
                             "cộng đồng thường ứng với một chủ đề.",
    "Louvain / Leiden": "Hai thuật toán chia graph thành cộng đồng. Bài 11 dùng Louvain có sẵn trong "
                        "networkx; Microsoft GraphRAG dùng Leiden nhiều tầng.",
    "ACL": "Access Control List, danh sách ai được xem tài liệu nào. Hệ thống cần lọc theo ACL ngay lúc retrieve.",
    "Semantic cache": "Cache theo nghĩa: câu hỏi mới gần nghĩa với câu đã trả lời thì dùng lại câu trả lời cũ, "
                      "không phải chạy lại pipeline.",
    "Prompt caching": "Tính năng của API LLM: phần đầu prompt lặp lại giữa các lần gọi được lưu lại, nên lần gọi "
                      "sau rẻ và nhanh hơn.",
    "Ingest tăng dần": "Chỉ index lại những file mới hoặc đã đổi (so bằng hash), thay vì index lại toàn bộ.",
    "Drift (lệch version)": "Chất lượng thay đổi vì thư viện, model, prompt hoặc dữ liệu đổi mà không ai ghi lại.",
    "Rate limit": "Giới hạn số lần gọi trong một khoảng thời gian, để hệ thống không quá tải và hoá đơn API không "
                  "tăng vọt.",
}

# Thuật ngữ hiện ở cuối mỗi trang, theo thứ tự xuất hiện trên trang.
PAGE_TERMS = {
    "01": ["RAG", "LLM", "Chunk", "Chunk size", "Chunk overlap", "Embedding", "Embedding model", "Vector",
           "Vector DB (Qdrant)", "Retrieve", "Top k", "Cosine similarity", "Prompt", "System prompt", "Token",
           "Provider", "Cache", "Ký hiệu bước (1, 2, 5a, 5b…)"],
    "02": ["Chunking", "Chunk", "Chunk size", "Chunk overlap", "A. Kích thước cố định", "B. Đệ quy (recursive)",
           "C. Theo tiêu đề", "D, E. Context-aware", "Chunk dừng giữa câu ✂️", "Embedding model",
           "Vector DB (Qdrant)", "Collection", "Top k", "Golden set", "Evidence (bằng chứng)", "Hit rate @k",
           "MRR", "Nhóm câu hỏi (category)", "Ký hiệu bước (1, 2, 5a, 5b…)"],
    "03": ["Hybrid search", "BM25", "Tokenize", "NFC", "Cặp từ (bigram)", "IDF", "Tần suất từ f(t, D)",
           "avgdl", "k1, b", "Vector", "Cosine similarity", "RRF", "Hằng số RRF", "Ứng viên (candidates)",
           "Fusion", "Top k", "Golden set", "Evidence (bằng chứng)", "Hit rate @k", "MRR",
           "Nhóm câu hỏi (category)", "Ký hiệu bước (1, 2, 5a, 5b…)"],
    "04": ["Reranking", "Bi-encoder", "Cross-encoder", "Cosine similarity", "Attention", "Logit", "Sigmoid",
           "Tầng 1: recall", "Tầng 2: precision", "Ứng viên (candidates)", "Hybrid search", "RRF", "mMARCO",
           "▲ / ▼", "Top k", "Golden set", "Hit rate @1", "Hit rate @k", "MRR", "Nhóm câu hỏi (category)",
           "Ký hiệu bước (1, 2, 5a, 5b…)"],
    "05": ["Citation (trích dẫn)", "Nguồn [n]", "Grounding (bám nguồn)", "Hallucination", "Ngưỡng trùng từ",
           "Nguồn yếu 🟡", "Citations API", "Hybrid search", "Reranking", "Cross-encoder", "Top k", "Prompt",
           "System prompt", "Provider", "Token", "Ký hiệu bước (1, 2, 5a, 5b…)"],
    "06": ["Evaluation", "Golden set", "Evidence (bằng chứng)", "Câu không có đáp án", "Judge (LLM-as-judge)",
           "Hit rate @1", "Hit rate @k", "MRR@k", "Faithfulness", "Answer relevance", "Hallucination",
           "Từ chối đúng", "Từ chối nhầm", "Citation (trích dẫn)", "Ngưỡng trùng từ", "Reranking", "Provider"],
    "07": ["Agentic RAG", "Graph (LangGraph)", "Node", "route", "rewrite_query", "Retrieve", "grade_documents",
           "generate", "check_grounding", "Lượt thử lại", "Trace", "Fallback", "Hybrid search", "Reranking",
           "Citation (trích dẫn)", "Grounding (bám nguồn)", "Ngưỡng trùng từ", "Provider"],
    "08": ["Logging", "Trace (một câu hỏi)", "Span", "trace_id", "JSONL", "Failure point (FP)", "Golden set",
           "Evidence (bằng chứng)", "Ứng viên (candidates)", "RRF", "Reranking", "Top k", "Giới hạn context",
           "Mức log (INFO, WARNING, ERROR)", "Latency p50 / p95", "PII", "Lấy mẫu (sampling)", "OpenTelemetry",
           "Langfuse, Phoenix", "Judge (LLM-as-judge)"],
    "09": ["Ingestion", "Magic bytes", "Parser", "Metadata", "Schema chung", "Hash (SHA-256)",
           "Encoding (UTF-8, Windows-1258)", "OCR", "VLM", "ColPali", "Late interaction", "ASR", "Diarization",
           "Timestamp", "Text-to-SQL", "Router", "Quarantine", "Whitelist", "Zip bomb", "Zip slip",
           "Prompt injection gián tiếp", "ACL"],
    "10": ["Failure point (FP)", "Hallucination", "Hybrid search", "Reranking", "Multi-hop", "Agentic RAG",
           "Golden set", "Judge (LLM-as-judge)", "ACL", "Prompt injection gián tiếp", "Semantic cache",
           "Prompt caching", "Rate limit", "Ingest tăng dần", "Drift (lệch version)", "Latency p50 / p95"],
    "11": ["GraphRAG", "Entity", "Quan hệ (relation)", "Knowledge graph", "Trích xuất entity (extraction)",
           "Entity resolution", "Alias", "Seed", "Hop", "Hàng xóm (neighbour)", "Hub", "Cầu nối (bridge)",
           "Local search", "Global search", "Cộng đồng (community)", "Louvain / Leiden", "Multi-hop", "RRF",
           "Reranking"],
}


def show_glossary(page: str) -> None:
    """Bảng thuật ngữ cuối trang. app.py gọi hàm này sau khi vẽ xong trang, nên bảng luôn hiện
    kể cả khi trang dừng sớm (chưa bấm nút chạy)."""
    terms = PAGE_TERMS.get(page)
    if not terms:
        return
    st.divider()
    st.subheader("📖 Bảng thuật ngữ")
    st.caption("Các thuật ngữ dùng trên trang này, theo thứ tự xuất hiện.")
    lines = ["| Thuật ngữ | Giải thích |", "|---|---|"]
    for term in terms:
        # Dấu | trong nội dung sẽ làm vỡ bảng Markdown, nên phải escape.
        lines.append(f"| **{term.replace('|', '\\|')}** | {GLOSSARY[term].replace('|', '\\|')} |")
    st.markdown("\n".join(lines))


# --- Cảnh báo golden set lỗi thời ---------------------------------------------------
# Golden set chỉ đúng với bộ tài liệu lúc viết nó. App MiniRag (màn hình Dữ liệu) cho thêm và xoá
# tài liệu, nên các trang đo ở đây kiểm tra lại trước khi chấm điểm (minirag/datastore.py).

@st.cache_data(ttl=30, show_spinner=False)
def _golden_status() -> dict:
    from minirag import datastore  # import ở đây: trang nào không chấm golden set thì không cần

    return datastore.golden_status()


def golden_warning(path) -> None:
    """Hiện cảnh báo ngay trên phần chấm điểm khi file golden set này không còn khớp tài liệu trong data/.
    Không hiện gì khi golden set khớp. path: đường dẫn file golden set (Path hoặc tên file)."""
    try:
        status = _golden_status()
    except Exception as error:  # không đọc được thì chỉ báo nhẹ, không chặn trang
        st.caption(f"Không kiểm tra được golden set: {type(error).__name__}: {error}")
        return
    name = getattr(path, "name", str(path))
    item = next((s for s in status["sets"] if s["file"] == name), None)
    if item is None or item["state"] == "ok":
        return
    lines = [f"- {m['id']}: tài liệu `{m['source']}` không còn trong data/" for m in item["missing_source"]]
    lines += [f"- {m['id']}: không còn thấy evidence \"{m['evidence']}\"" for m in item["missing_evidence"]]
    lines += [f"- đã sửa: `{s}`" for s in item["changed_sources"]]
    details = "\n".join(lines[:15]) + (f"\n- ... và {len(lines) - 15} dòng nữa" if len(lines) > 15 else "")
    if item["state"] == "outdated":
        st.error(f"**{name} đã lỗi thời so với tài liệu** ({'; '.join(item['reasons'])}). Các câu này luôn bị "
                 "chấm sai, nên điểm bên dưới thấp hơn thực tế và không so được với các lần chạy cũ. Sửa file trong "
                 "`eval/golden/`, rồi bấm **Đánh dấu đã cập nhật** ở màn hình Dữ liệu của app MiniRag.\n\n" + details,
                 icon="⚠️")
    else:
        st.warning(f"**Tài liệu đã đổi từ lần kiểm tra {name} gần nhất** ({'; '.join(item['reasons'])}). Điểm vẫn "
                   "chấm được, nhưng golden set có thể thiếu câu hỏi cho phần mới. Xem lại ở màn hình Dữ liệu của "
                   "app MiniRag.\n\n" + details, icon="⚠️")
