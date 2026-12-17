// Learn area: the ten lessons, viewed inside the app. Each lesson is the Streamlit page of that
// lesson, embedded (?lesson=NN&embed=true, in the app's light or dark theme), so every experiment of
// the lesson works as before and runs the same minirag/ core as the Studio. Lessons can later be
// rewritten as native React pages one by one without changing this navigation.
import { useEffect, useState } from "react";
import { Link, Navigate, useParams } from "react-router-dom";
import "./learn.css";

// Where `streamlit run app.py` listens. Set VITE_STREAMLIT_URL in web/.env to change it.
const STREAMLIT = (import.meta.env.VITE_STREAMLIT_URL as string | undefined) ?? "http://localhost:8501";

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

// The Studio screen that shows the same thing on real runs, for "Xem trong Studio".
const STUDIO: Record<string, [string, string]> = {
  "06": ["/studio/eval", "Đánh giá"], "07": ["/studio/chat", "Hỏi đáp"], "08": ["/studio/runs", "Nhật ký chạy"],
  "02": ["/studio/knowledge", "Tài liệu"],
};

function useStreamlitUp() {
  const [up, setUp] = useState<boolean | null>(null);
  useEffect(() => {
    let stop = false;
    const check = () => fetch(`${STREAMLIT}/_stcore/health`, { mode: "no-cors" })
      .then(() => !stop && setUp(true)).catch(() => !stop && setUp(false));
    check();
    const id = window.setInterval(check, 5000);
    return () => { stop = true; clearInterval(id); };
  }, []);
  return up;
}

export function Learn({ theme }: { theme: "light" | "dark" }) {
  const { lesson } = useParams();
  const up = useStreamlitUp();
  const [loaded, setLoaded] = useState(false);
  const current = LESSONS.find((l) => l.n === lesson);
  useEffect(() => setLoaded(false), [lesson, theme]);
  if (lesson && !current) return <Navigate to="/learn" replace />;

  return (
    <div className="learn">
      <nav className="card learn-nav" aria-label="Các bài học">
        {LESSONS.map((l) => (
          <Link key={l.n} to={`/learn/${l.n}`} aria-current={l.n === lesson ? "page" : undefined}>
            <span className="learn-n">{l.n}</span><span>{l.title}</span>
          </Link>
        ))}
      </nav>
      <section className="learn-main">
        {!current ? (
          <div className="learn-grid">
            {LESSONS.map((l) => (
              <Link key={l.n} className="card learn-card" to={`/learn/${l.n}`}>
                <span className="learn-n big">{l.n}</span>
                <b>{l.title}</b>
                <span className="muted">{l.text}</span>
              </Link>
            ))}
          </div>
        ) : (
          <>
            <header className="learn-head">
              <div><b>Bài {current.n}. {current.title}</b><span className="muted"> {current.text}</span></div>
              <span className="grow" />
              {STUDIO[current.n] ? <Link className="btn ghost" to={STUDIO[current.n][0]}>Xem trong Studio: {STUDIO[current.n][1]}</Link> : null}
              <a className="btn ghost" href={`${STREAMLIT}/?lesson=${current.n}`} target="_blank" rel="noreferrer">Mở tab riêng</a>
            </header>
            {up === false ? (
              <div className="card learn-off">
                <b>Phần chạy bài học chưa bật.</b>
                <p className="muted">Các bài học chạy bằng Streamlit ở {STREAMLIT}. Bạn mở một terminal trong thư mục MiniRag và chạy lệnh dưới đây, trang này sẽ tự hiện bài khi Streamlit sẵn sàng.</p>
                <pre>.venv/bin/streamlit run app.py --server.port 8501 --server.headless true</pre>
              </div>
            ) : (
              <div className={"card learn-frame" + (loaded ? " is-loaded" : "")}>
                {!loaded ? <div className="learn-loading"><span className="u086-dots" aria-label="Đang mở bài"><i></i><i></i><i></i></span> Đang mở bài {current.n}...</div> : null}
                <iframe key={`${current.n}-${theme}`} title={`Bài ${current.n}: ${current.title}`} onLoad={() => setLoaded(true)}
                  src={`${STREAMLIT}/?lesson=${current.n}&embed=true&embed_options=${theme}_theme&embed_options=show_padding`} />
              </div>
            )}
          </>
        )}
      </section>
    </div>
  );
}
