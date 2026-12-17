// Lucian UX/UI Prompt #168 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#168
// Studio > one run: a timing waterfall with one row per graph node (#168: press a row to see its
// details, press again for the whole run), then what that node decided, its LLM calls with the
// full prompt and response, and the chunks it retrieved.
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getJSON, type Source } from "../lib/api";
import { richText } from "../lib/text";
import "../lucian/lucian-168.css";
import { ms, nodeLabel, plain } from "./nodes";
import "./runs.css";

type Call = { name: string; model: string; prompt: string; response: string; parsed: unknown; parse_ok: number | null; tokens_in: number | null; tokens_out: number | null; prompt_tokens: number | null; seconds: number | null };
type Chunk = { rank: number; chunk: string; query: string; score_label: string };
type Span = { seq: number; node: string; start_ms: number; duration_ms: number; summary: string; decision: string; table: unknown; llm_calls: Call[]; retrievals: Chunk[] };
type Detail = { run: Record<string, any>; spans: Span[]; feedback: { rating: number; note: string }[] };

const COLOURS = ["#9B85BD", "#449D81"];

export function RunDetail() {
  const { id } = useParams();
  const [data, setData] = useState<Detail | null>(null);
  const [error, setError] = useState("");
  const [pick, setPick] = useState(-1);
  useEffect(() => { getJSON<Detail>(`/api/runs/${id}`).then(setData).catch((e) => setError(String(e))); }, [id]);
  if (error) return <div className="page card placeholder"><h2>Không mở được run này</h2><p className="muted">{error}</p></div>;
  if (!data) return <div className="page muted">Đang tải...</div>;
  const { run, spans } = data;
  const total = Math.max(1, spans.reduce((m, s) => Math.max(m, s.start_ms + s.duration_ms), 0));
  const span = pick >= 0 ? spans[pick] : null;
  const sources: Source[] = run.sources ?? [];  // the API gives the same shape as the chat

  return (
    <div className="page run-detail">
      <Link className="chat-log" to="/runs">← Nhật ký chạy</Link>
      <h2 className="run-q">{run.question}</h2>
      <div className="run-pills">
        <span className={"pill " + (run.status === "ok" ? "ok" : "bad")}>{run.status === "ok" ? "Chạy xong" : "Lỗi"}</span>
        <span className="pill">{ms(run.total_ms)}</span>
        {run.first_token_ms ? <span className="pill">Token đầu sau {ms(run.first_token_ms)}</span> : null}
        <span className="pill">{run.llm_calls ?? 0} lần gọi LLM</span>
        <span className="pill">{run.tokens_in ?? 0} token vào · {run.tokens_out ?? 0} token ra</span>
        {run.max_prompt_tokens ? <span className="pill">Prompt dài nhất {run.max_prompt_tokens} token</span> : null}
        {run.grounded ? <span className={"pill " + (run.grounded === "yes" ? "ok" : "warn")}>Bám nguồn: {run.grounded}</span> : null}
        {run.retries ? <span className="pill warn">{run.retries} lần thử lại</span> : null}
        <span className="pill">{run.source}{run.profile ? ` · ${run.profile}` : ""}</span>
        <span className="pill mono" title="Hash của cấu hình pipeline">{run.config_hash}</span>
      </div>

      <section className="card run-card">
        <h3>Thời gian theo từng bước</h3>
        <div className="ux u168">
          <div className="requests">
            {spans.map((s, i) => {
              const llm = (s.llm_calls ?? []).reduce((n, c) => n + (c.seconds ?? 0) * 1000, 0);
              const parts = [Math.min(llm, s.duration_ms), Math.max(0, s.duration_ms - llm)];
              return (
                <button key={s.seq} className="req" aria-pressed={pick === i} aria-label={`${nodeLabel(s.node)}: chi tiết`} onClick={() => setPick(pick === i ? -1 : i)}>
                  <span>{nodeLabel(s.node)}</span>
                  <span className="lane" style={{ ["--offset" as string]: `${(s.start_ms / total) * 100}%`, width: `${(s.duration_ms / total) * 100}%` }}>
                    {parts.map((v, j) => <i key={j} style={{ ["--w" as string]: `${(v / Math.max(1, s.duration_ms)) * 100}%`, ["--col" as string]: COLOURS[j] }} />)}
                  </span>
                </button>
              );
            })}
          </div>
          <div className="legend"><span><i style={{ ["--c" as string]: COLOURS[0] }}></i>Trong lúc gọi LLM</span><span><i style={{ ["--c" as string]: COLOURS[1] }}></i>Code (tìm, rerank, kiểm tra)</span></div>
          <div className="status" aria-live="polite">
            {span ? <>{nodeLabel(span.node)} · <b>{ms(span.duration_ms)}</b> · bắt đầu ở {ms(span.start_ms)}</> : <>Cả run · <b>{ms(total)}</b> · bấm một bước để xem chi tiết</>}
          </div>
        </div>
      </section>

      {span ? (
        <section className="card run-card">
          <h3>{nodeLabel(span.node)} <span className="muted mono">{span.node}</span></h3>
          <p dangerouslySetInnerHTML={{ __html: richText(span.summary || "") }} />
          {span.decision ? <p className="muted">Quyết định: {plain(span.decision)}</p> : null}
          {span.retrievals?.length ? (
            <table className="run-table"><thead><tr><th>#</th><th>Chunk</th><th>Truy vấn</th><th>Điểm</th></tr></thead>
              <tbody>{span.retrievals.map((c) => <tr key={c.rank}><td>{c.rank}</td><td>{c.chunk}</td><td>{c.query}</td><td className="mono">{c.score_label}</td></tr>)}</tbody></table>
          ) : null}
          {span.llm_calls?.map((c, k) => (
            <details key={k} className="run-call">
              <summary><b>LLM: {c.name}</b> <span className="muted">· {c.model} · {c.seconds?.toFixed(1)} s · {c.tokens_in ?? "?"} → {c.tokens_out ?? "?"} token{c.parse_ok === 0 ? " · không đọc được JSON" : ""}</span></summary>
              <div className="run-io"><div><small>Prompt</small><pre>{c.prompt}</pre></div><div><small>Trả về</small><pre>{c.response}</pre></div></div>
            </details>
          ))}
        </section>
      ) : null}

      <section className="card run-card">
        <h3>Câu trả lời</h3>
        {run.error ? <p className="u086-err">{run.error}</p> : null}
        <div className="run-answer" dangerouslySetInnerHTML={{ __html: richText(run.answer || "") }} />
        {sources.length ? <p className="muted run-sources">Nguồn: {sources.map((s) => <span key={s.n} className="pill" title={s.path}>{s.n}. {s.label}</span>)}</p> : null}
      </section>
    </div>
  );
}
