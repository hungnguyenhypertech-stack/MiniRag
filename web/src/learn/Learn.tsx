// Learn area. The ten lessons move from Streamlit to React one by one (phase 8 of the plan);
// until a lesson is ported, its card opens the Streamlit page, which runs the same minirag/ core.
import "./learn.css";

const STREAMLIT = "http://localhost:8501";

export const LESSONS = [
  { n: "01", title: "RAG tối giản", text: "Cả pipeline trong một file: nạp, chia chunk, embed, lưu, tìm, trả lời." },
  { n: "02", title: "Chunking", text: "So các cách chia chunk trên golden set, kể cả contextual chunking và parent-child." },
  { n: "03", title: "Hybrid search", text: "BM25 và vector search gộp bằng RRF, rồi chạy cùng việc đó trong Qdrant." },
  { n: "04", title: "Reranking", text: "Tìm hai tầng: lấy ứng viên rộng rồi chấm lại bằng cross-encoder." },
  { n: "05", title: "Citations", text: "Câu trả lời có nguồn đánh số, và code kiểm tra từng trích dẫn." },
  { n: "06", title: "Evaluation", text: "Đo retrieval, dùng LLM làm judge, lưu và so các lần chạy." },
  { n: "07", title: "Agentic RAG", text: "Graph LangGraph tự định tuyến, tìm, chấm nguồn và viết lại câu hỏi." },
  { n: "08", title: "Logging và trace", text: "Ghi từng bước của pipeline để tìm ra bước làm mất bằng chứng." },
  { n: "09", title: "Nhiều loại dữ liệu", text: "Nhận diện và đọc PDF, Word, Excel, ảnh, âm thanh, file zip." },
  { n: "10", title: "Thách thức khi làm RAG", text: "Các điểm hay hỏng, cách chẩn đoán theo triệu chứng, checklist production." },
];

export function Learn() {
  return (
    <div className="page learn">
      <p className="learn-intro muted">Phần học đang được chuyển sang giao diện mới. Trong lúc chờ, mỗi bài mở trang Streamlit tương ứng (chạy <code>streamlit run app.py</code>). Cả hai dùng chung lõi <code>minirag/</code>, nên kết quả giống nhau.</p>
      <div className="learn-grid">
        {LESSONS.map((l) => (
          <a key={l.n} className="card learn-card" href={STREAMLIT} target="_blank" rel="noreferrer">
            <span className="learn-n">{l.n}</span>
            <b>{l.title}</b>
            <span className="muted">{l.text}</span>
            <span className="pill">Streamlit</span>
          </a>
        ))}
      </div>
    </div>
  );
}
