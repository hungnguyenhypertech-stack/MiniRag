// Studio > Đánh giá: the online numbers of real runs, the golden-set eval runs, and a comparison
// of two eval runs per tag with the one-question noise band (docs/labs/00-baseline.md).
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { getJSON, postJSON } from "../lib/api";
import { SlopeChart } from "../lucian/SlopeChart";
import { Stats } from "../lucian/Stats";
import { toast } from "../lucian/Toasts";
import { ms, nodeLabel, num, pct } from "./nodes";
import "./eval.css";

type Online = {
  days: number; runs: number; errors: number; error_rate: number | null;
  latency_ms: { p50: number | null; p95: number | null; first_token_p50: number | null };
  llm_calls_avg: number | null; tokens_in_avg: number | null; tokens_out_avg: number | null; retries_avg: number | null;
  routes: Record<string, number>; refusal_rate: number | null; grounded_rate: number | null; insufficient_rate: number | null;
  json_parse_fail_rate: number | null; feedback: { up: number; down: number };
  per_day: { day: string; runs: number }[]; nodes: { node: string; count: number; p50_ms: number | null; p95_ms: number | null }[];
};
type EvalRun = { eval_run_id: string; created_at: string; source: string; label: string; mode: string; questions: number | null; headline: Record<string, number>; config_hash: string };
type Compare = {
  a: { label: string; created_at: string }; b: { label: string; created_at: string };
  deltas: { metric: string; before: number | null; after: number | null; delta: number | null; lower_is_better: boolean }[];
  groups: Record<string, { name: string; metric: string; n: number | null; before: number | null; after: number | null }[]>;
  changed: { id: string; question: string; category: string; before: number; after: number }[];
  noise: { one_question: number; scored_questions: number; note: string };
};
type Job = { job_id: string; status: string; progress: [number, number] | null; eval_run_id: string | null; log: string[]; elapsed_s: number };

const COLS: [string, string, (v: number) => string][] = [
  ["recall@5", "recall@5", (v) => num(v)], ["raw.recall@5", "recall@5 câu gốc", (v) => num(v)], ["mrr", "MRR", (v) => num(v)], ["ndcg@10", "nDCG@10", (v) => num(v)],
  ["refused.not_in_docs", "Từ chối đúng", pct], ["refused.answerable", "Từ chối sai", pct],
  ["faithfulness", "Faithfulness", (v) => num(v, 2)], ["selective_accuracy", "Selective acc.", pct], ["coverage", "Coverage", pct],
];
const MODE: Record<string, string> = { retrieval: "Retrieval", answers: "Trả lời + judge", agentic: "Agent", multiturn: "Nhiều lượt" };
const short = (v: number | null | undefined, unit: string) => (v == null ? "–" : unit === "s" ? (v / 1000).toFixed(1).replace(".", ",") : unit === "%" ? Math.round(v * 100) + "%" : String(v));

export function Eval() {
  const [days, setDays] = useState(7);
  const [online, setOnline] = useState<Online | null>(null);
  const [runs, setRuns] = useState<EvalRun[]>([]);
  const [mode, setMode] = useState("all");
  const [pick, setPick] = useState<string[]>([]);
  const [cmp, setCmp] = useState<Compare | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [params, setParams] = useSearchParams();

  const loadRuns = () => getJSON<{ runs: EvalRun[] }>("/api/eval/runs?limit=200").then((d) => setRuns(d.runs)).catch(() => {});
  useEffect(() => { getJSON<Online>(`/api/metrics/online?days=${days}`).then(setOnline).catch(() => {}); }, [days]);
  useEffect(() => { loadRuns(); }, []);
  useEffect(() => {
    if (pick.length !== 2) { setCmp(null); return; }
    const [b, a] = pick.map((id) => runs.find((r) => r.eval_run_id === id)!).sort((x, y) => y.created_at.localeCompare(x.created_at));
    getJSON<Compare>(`/api/eval/compare?a=${a.eval_run_id}&b=${b.eval_run_id}`).then(setCmp).catch(() => {});
  }, [pick]);

  async function start(kind: "retrieval" | "agentic" | "multiturn") {
    const j = kind === "multiturn"
      ? await postJSON<Job>("/api/eval/multiturn", {})
      : await postJSON<Job>("/api/eval/runs", { mode: kind, label: kind === "retrieval" ? "studio-retrieval" : "studio-agentic" });
    setJob(j);
    toast(kind === "retrieval" ? "Đã bắt đầu eval retrieval (khoảng 1 phút)" : kind === "multiturn" ? "Đã bắt đầu eval nhiều lượt (8 câu)" : "Đã bắt đầu eval agent (khá lâu với gemma4)");
  }
  useEffect(() => { if (params.get("start") === "retrieval") { setParams({}); start("retrieval"); } }, []);
  useEffect(() => {
    if (!job || job.status !== "running") return;
    const id = window.setInterval(() => getJSON<Job>(`/api/jobs/${job.job_id}`).then((j) => {
      setJob(j);
      if (j.status !== "running") {
        loadRuns();
        toast(j.status === "done" ? "Eval run đã xong và có trong bảng" : "Eval run bị lỗi, xem log bên dưới", { error: j.status !== "done" });
      }
    }), 3000);
    return () => clearInterval(id);
  }, [job?.job_id, job?.status]);

  const shown = runs.filter((r) => mode === "all" || r.mode === mode);
  const toggle = (id: string) => setPick((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id].slice(-2)));
  const maxNode = Math.max(1, ...(online?.nodes ?? []).map((n) => n.p95_ms ?? 0));
  // The slope chart has room for about 8 tags with short names: show the tags that moved most.
  const tags = (cmp?.groups.by_tag ?? cmp?.groups.by_category ?? [])
    .filter((g) => g.before != null && g.after != null)
    .sort((x, y) => Math.abs(y.after! - y.before!) - Math.abs(x.after! - x.before!))
    .slice(0, 8)
    .map((g) => ({ ...g, name: g.name.length > 12 ? g.name.slice(0, 11) + "…" : g.name }));

  return (
    <div className="page eval">
      <section>
        <div className="eval-head">
          <h2>Các lần chạy thật</h2>
          <div className="seg" role="group" aria-label="Khoảng thời gian">
            {[1, 7, 30].map((d) => <button key={d} type="button" aria-pressed={days === d} onClick={() => setDays(d)}>{d === 1 ? "Hôm nay" : `${d} ngày`}</button>)}
          </div>
        </div>
        <p className="muted eval-sub">Các số này đo được trên mọi run, không cần đáp án mẫu. Chúng cho biết agent chạy nhanh hay chậm và hay làm gì, chứ chưa nói trả lời đúng hay sai.</p>
        {online ? (
          <div className="eval-kpis">
            <Stats items={[{ value: String(online.runs), label: "run" }, { value: short(online.latency_ms.p50, "s") + "s", label: "thời gian p50" }, { value: short(online.latency_ms.p95, "s") + "s", label: "thời gian p95" }]} />
            <Stats items={[{ value: short(online.grounded_rate, "%"), label: "bám nguồn" }, { value: short(online.refusal_rate, "%"), label: "từ chối" }, { value: short(online.error_rate, "%"), label: "lỗi" }]} />
            <Stats items={[{ value: online.llm_calls_avg == null ? "–" : online.llm_calls_avg.toFixed(1).replace(".", ","), label: "lần gọi LLM / run" }, { value: short(online.latency_ms.first_token_p50, "s") + "s", label: "tới token đầu" }, { value: `${online.feedback.up}/${online.feedback.down}`, label: "👍 / 👎" }]} />
          </div>
        ) : null}
        {online?.nodes.length ? (
          <div className="card eval-nodes">
            <h3>Thời gian theo bước (p50 và p95)</h3>
            {online.nodes.map((n) => (
              <div key={n.node} className="eval-bar">
                <span>{nodeLabel(n.node)}<small> · {n.count} lần</small></span>
                <span className="eval-track">
                  <i className="p95" style={{ width: `${((n.p95_ms ?? 0) / maxNode) * 100}%` }} />
                  <i className="p50" style={{ width: `${((n.p50_ms ?? 0) / maxNode) * 100}%` }} />
                </span>
                <span className="mono">{ms(n.p50_ms)} · {ms(n.p95_ms)}</span>
              </div>
            ))}
            <p className="muted eval-foot">Router chọn: {Object.entries(online.routes).map(([k, v]) => `${k === "direct" ? "trả lời thẳng" : k === "retrieve" ? "tìm tài liệu" : k} ${v}`).join(" · ") || "chưa có"}. Grader nói "chưa đủ" ở {pct(online.insufficient_rate)} số run có tìm. LLM trả JSON không đọc được ở {pct(online.json_parse_fail_rate)} số lần gọi.</p>
          </div>
        ) : null}
      </section>

      <section>
        <div className="eval-head">
          <h2>Golden set</h2>
          <div className="seg" role="group" aria-label="Loại eval">
            {["all", "retrieval", "answers", "agentic", "multiturn"].map((m) => <button key={m} type="button" aria-pressed={mode === m} onClick={() => setMode(m)}>{m === "all" ? "Tất cả" : MODE[m]}</button>)}
          </div>
          <span className="grow" />
          <button className="btn" type="button" disabled={job?.status === "running"} onClick={() => start("retrieval")}>Chạy eval retrieval</button>
          <button className="btn ghost" type="button" disabled={job?.status === "running"} onClick={() => start("multiturn")}>Chạy eval nhiều lượt</button>
          <button className="btn ghost" type="button" disabled={job?.status === "running"} onClick={() => start("agentic")}>Chạy eval agent (câu mẫu)</button>
        </div>
        {job ? (
          <div className="card eval-job">
            <b>{job.status === "running" ? "Đang chạy" : job.status === "done" ? "Xong" : "Lỗi"}</b> · {job.elapsed_s.toFixed(0)} s
            {job.progress ? ` · câu ${job.progress[0]}/${job.progress[1]}` : ""}
            <pre>{job.log.slice(-6).join("\n")}</pre>
          </div>
        ) : null}
        <p className="muted eval-sub">Chọn hai dòng để so sánh. Chênh lệch nhỏ hơn một câu của golden set là nhiễu, chưa thể coi là cải thiện.</p>
        <div className="card eval-table-wrap">
          <table className="eval-table">
            <thead><tr><th></th><th>Thời điểm</th><th>Nhãn</th><th>Loại</th>{COLS.map(([, l]) => <th key={l}>{l}</th>)}</tr></thead>
            <tbody>
              {shown.map((r) => (
                <tr key={r.eval_run_id} className={pick.includes(r.eval_run_id) ? "on" : ""} onClick={() => toggle(r.eval_run_id)}>
                  <td><input type="checkbox" checked={pick.includes(r.eval_run_id)} onChange={() => toggle(r.eval_run_id)} aria-label={`Chọn ${r.label || r.eval_run_id}`} onClick={(e) => e.stopPropagation()} /></td>
                  <td className="mono">{new Date(r.created_at).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}</td>
                  <td>{r.label || <span className="muted">{r.source}</span>}</td>
                  <td><span className="pill">{MODE[r.mode] ?? r.mode}</span></td>
                  {COLS.map(([k, l, f]) => <td key={l} className="mono">{r.headline[k] == null ? "–" : f(r.headline[k])}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {cmp ? (
        <section className="eval-compare">
          <h2>So sánh: {cmp.a.label || "run A"} → {cmp.b.label || "run B"}</h2>
          <div className="eval-compare-grid">
            {tags.length ? <SlopeChart title="Điểm theo tag" items={tags.map((t) => ({ name: t.name, a: t.before!, b: t.after! }))} left={cmp.a.label || "A"} right={cmp.b.label || "B"} /> : null}
            <div className="card eval-deltas">
              <table className="eval-table">
                <thead><tr><th>Chỉ số</th><th>Trước</th><th>Sau</th><th>Chênh</th></tr></thead>
                <tbody>
                  {cmp.deltas.filter((d) => d.delta != null).map((d) => {
                    const noise = Math.abs(d.delta!) < cmp.noise.one_question && d.before! <= 1 && d.after! <= 1;
                    const good = d.lower_is_better ? d.delta! < 0 : d.delta! > 0;
                    return (
                      <tr key={d.metric}>
                        <td>{d.metric}</td><td className="mono">{num(d.before)}</td><td className="mono">{num(d.after)}</td>
                        <td className={"mono " + (d.delta === 0 || noise ? "muted" : good ? "up" : "down")}>{d.delta! > 0 ? "+" : ""}{num(d.delta)}{noise && d.delta !== 0 ? " (nhiễu)" : ""}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <p className="muted eval-foot">Một câu = {num(cmp.noise.one_question)} trên {cmp.noise.scored_questions} câu có chấm. {cmp.noise.note}</p>
            </div>
          </div>
          {cmp.changed.length ? (
            <div className="card eval-changed">
              <h3>Các câu đổi kết quả ({cmp.changed.length})</h3>
              {cmp.changed.slice(0, 20).map((c) => (
                <div key={c.id + c.question} className="eval-row"><span className={c.after > c.before ? "up" : "down"}>{c.after > c.before ? "▲" : "▼"}</span><span>{c.question}</span><span className="mono muted">{num(c.before)} → {num(c.after)}</span></div>
              ))}
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
