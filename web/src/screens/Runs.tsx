// Lucian UX/UI Prompt #317 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#317
// Lucian UX/UI Prompt #166 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#166
// Studio > Nhật ký chạy: every run, newest first. #317: change the sort and the rows fly to their
// new place (rows going up lift, rows going down recede, ▲▼ shows how far). #166: "Chỉ lỗi" keeps
// the failed runs only.
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { getJSON } from "../lib/api";
import "../lucian/lucian-166.css";
import "../lucian/lucian-317.css";
import "./runs.css";
import { ms, nodeLabel } from "./nodes";

type RunRow = {
  run_id: string; created_at: string; source: string; profile: string | null; question: string; route: string | null;
  path: string; grounded: string | null; refused: number | null; retries: number | null; llm_calls: number | null;
  tokens_in: number | null; tokens_out: number | null; total_ms: number | null; status: string; error: string | null;
};

const KEYS = [
  { label: "Mới nhất", get: (r: RunRow) => r.created_at, num: false },
  { label: "Thời gian", get: (r: RunRow) => r.total_ms ?? 0, num: true },
  { label: "Gọi LLM", get: (r: RunRow) => r.llm_calls ?? 0, num: true },
];
const SOURCE: Record<string, string> = { studio: "Studio", learn: "Streamlit", eval_cli: "eval_cli", test: "test" };
const PAIRS = [["#96F2D7", "#4DABF7"], ["#A5D8FF", "#B197FC"], ["#FFC078", "#F783AC"], ["#FFA8A8", "#FFD43B"]];
const colour = (r: RunRow) => (r.status !== "ok" ? PAIRS[3] : r.route === "direct" ? PAIRS[1] : r.refused ? PAIRS[2] : PAIRS[0]);
const when = (iso: string) => new Date(iso).toLocaleString("vi-VN", { hour: "2-digit", minute: "2-digit", day: "2-digit", month: "2-digit" });

export function Runs() {
  const [runs, setRuns] = useState<RunRow[]>([]);
  const [total, setTotal] = useState(0);
  const [onlyErrors, setOnlyErrors] = useState(false);
  const [key, setKey] = useState(0);
  const [desc, setDesc] = useState(true);
  const prev = useRef<string[]>([]);
  const [moves, setMoves] = useState<Record<string, number>>({});
  const [error, setError] = useState("");
  const navigate = useNavigate();

  useEffect(() => {
    getJSON<{ total: number; runs: RunRow[] }>(`/api/runs?limit=50${onlyErrors ? "&status=error" : ""}`)
      .then((d) => { setRuns(d.runs); setTotal(d.total); prev.current = []; setError(""); })
      .catch(() => setError("Không lấy được dữ liệu từ API. Bạn kiểm tra ./start_app.sh còn chạy không."));
  }, [onlyErrors]);

  const order = useMemo(() => {
    const k = KEYS[key];
    return [...runs].sort((a, b) => {
      const x = k.get(a), y = k.get(b);
      const c = k.num ? (x as number) - (y as number) : String(x).localeCompare(String(y));
      return desc ? -c : c;
    }).map((r) => r.run_id);
  }, [runs, key, desc]);

  // The element's place(): how far each row moved since the last order, shown for 1.3 s.
  useEffect(() => {
    const before = prev.current;
    const m: Record<string, number> = {};
    if (before.length) order.forEach((id, pos) => { const was = before.indexOf(id); if (was >= 0 && was !== pos) m[id] = was - pos; });
    prev.current = order;
    setMoves(m);
    const t = window.setTimeout(() => setMoves({}), 1300);
    return () => clearTimeout(t);
  }, [order]);

  const sort = (k: number) => { if (k === key) setDesc((d) => !d); else { setKey(k); setDesc(true); } };

  return (
    <div className="page runs">
      <div className="ux u166 runs-bar">
        <div className="inline">
          <small>var/minirag.db · {total} run</small>
          <button className="filter" aria-pressed={onlyErrors} onClick={() => setOnlyErrors((v) => !v)}>Chỉ lỗi</button>
        </div>
        <div className="status" aria-live="polite">Đang hiện {runs.length} run{onlyErrors ? " bị lỗi" : ""}. Bấm một dòng để xem từng bước.</div>
      </div>
      <div className="ux u317 runs-list">
        <div className="u317-ss" role="group" aria-label="Sắp xếp theo">
          {KEYS.map((k, i) => (
            <button key={k.label} className={"u317-s" + (i === key && desc ? " desc" : "")} type="button" aria-pressed={i === key} onClick={() => sort(i)}>
              {k.label}<svg viewBox="0 0 10 10" aria-hidden="true"><path d="M5 8V2M2 5l3-3 3 3" /></svg>
            </button>
          ))}
        </div>
        <ul className="u317-ls" aria-live="polite" style={{ height: runs.length * 48 }}>
          {runs.map((r) => {
            const pos = order.indexOf(r.run_id), d = moves[r.run_id] ?? 0;
            const [a, b] = colour(r);
            return (
              <li key={r.run_id} className={"u317-r" + (d > 0 ? " up" : d < 0 ? " dn" : "")} tabIndex={0}
                style={{ transform: `translateY(${pos * 48}px)` }}
                onClick={() => navigate(`/runs/${r.run_id}`)} onKeyDown={(e) => e.key === "Enter" && navigate(`/runs/${r.run_id}`)}>
                <i style={{ ["--a" as string]: a, ["--b" as string]: b }} title={r.status !== "ok" ? "Lỗi" : r.route === "direct" ? "Trả lời thẳng" : r.refused ? "Từ chối" : "Trả lời từ tài liệu"}></i>
                <b>{r.question}<small>{SOURCE[r.source] ?? r.source} · {r.status !== "ok" ? (r.error ?? "lỗi") : r.path.split(" → ").map(nodeLabel).slice(-1)[0]}</small></b>
                <span className={"t" + (key === 0 ? " k" : "")}>{when(r.created_at)}</span>
                <span className={"l" + (key === 2 ? " k" : "")}>{r.llm_calls ?? 0} LLM</span>
                <span className={"d" + (key === 1 ? " k" : "")}>{ms(r.total_ms)}</span>
                <em aria-hidden="true" className={d ? "show" : ""} style={{ color: d > 0 ? "var(--ux-mint)" : "var(--ux-danger)" }}>{d > 0 ? "▲" + d : d < 0 ? "▼" + -d : ""}</em>
              </li>
            );
          })}
        </ul>
        {error ? <p className="eval-error">{error}</p> : null}
        {!runs.length && !error ? <p className="muted runs-empty">Chưa có run nào. Hỏi một câu ở màn Hỏi đáp để có run đầu tiên.</p> : null}
      </div>
    </div>
  );
}
