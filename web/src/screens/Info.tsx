// Studio > Agent, Tài liệu, Tình trạng: what the graph's nodes do and cost, the documents in data/,
// and whether Ollama, Qdrant and the run store are ready.
import { useEffect, useState } from "react";
import { getJSON, postJSON } from "../lib/api";
import { Stats } from "../lucian/Stats";
import { toast } from "../lucian/Toasts";
import { ms, nodeLabel, pct } from "./nodes";
import "./info.css";

type Agent = { node: string; name: string; llm: boolean; optional?: string; description: string; prompt_hash: string;
  prompt_texts: Record<string, string>; stats: { runs: number; p50_ms: number | null; p95_ms: number | null; llm_calls: number; tokens_in_avg: number | null; tokens_out_avg: number | null; json_fail_rate: number | null } };

export function Agents() {
  const [data, setData] = useState<{ agents: Agent[]; edges: { from: string; to: string; label: string }[] } | null>(null);
  const [error, setError] = useState("");
  useEffect(() => { getJSON<typeof data>("/api/agents?days=30").then(setData).catch(() => setError("Không lấy được dữ liệu từ API. Bạn kiểm tra ./start_app.sh còn chạy không.")); }, []);
  if (error) return <div className="page"><p className="eval-error">{error}</p></div>;
  if (!data) return <div className="page muted">Đang tải...</div>;
  return (
    <div className="page info">
      <p className="muted info-sub">Agent là một graph LangGraph. Mỗi node dưới đây là một bước của graph, kèm prompt đang dùng và số liệu 30 ngày từ nhật ký chạy. Hash của prompt đổi khi prompt đổi, nên số liệu trước và sau một lần sửa prompt tách được.</p>
      <div className="info-grid">
        {data.agents.map((a) => (
          <article key={a.node} className="card info-card">
            <header><b>{a.name}</b><span className="pill mono">{a.node}</span>{a.optional ? <span className="pill">Tùy chọn</span> : null}{a.llm ? <span className="pill">LLM</span> : <span className="pill ok">Không gọi LLM</span>}</header>
            <p>{a.description}</p>
            <dl>
              <div><dt>Số lần chạy</dt><dd>{a.stats.runs}</dd></div>
              <div><dt>p50 / p95</dt><dd>{ms(a.stats.p50_ms)} / {ms(a.stats.p95_ms)}</dd></div>
              {a.llm ? <div><dt>Token vào / ra</dt><dd>{a.stats.tokens_in_avg ?? "–"} / {a.stats.tokens_out_avg ?? "–"}</dd></div> : null}
              {a.stats.json_fail_rate != null ? <div><dt>JSON lỗi</dt><dd>{pct(a.stats.json_fail_rate)}</dd></div> : null}
            </dl>
            {Object.entries(a.prompt_texts).map(([name, text]) => (
              <details key={name}><summary>{name} <span className="mono muted">#{a.prompt_hash}</span></summary><pre>{text}</pre></details>
            ))}
          </article>
        ))}
      </div>
      <div className="card info-card">
        <b>Các nhánh của graph</b>
        <ul className="info-edges">{data.edges.map((e) => <li key={e.from + e.to}>{nodeLabel(e.from)} → {e.to === "__end__" ? "kết thúc" : nodeLabel(e.to)}: <span className="muted">{e.label.replace("\n", " ")}</span></li>)}</ul>
      </div>
    </div>
  );
}

type Doc = { source: string; file: string; chapter: string; chars: number; chunks: number };
type Chunk = { n: number; section: string; chars: number; text: string };

export function Knowledge() {
  const [docs, setDocs] = useState<{ documents: Doc[]; total_chunks: number; strategy: string; size: number; overlap: number } | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [chunks, setChunks] = useState<Chunk[]>([]);
  const [error, setError] = useState("");
  useEffect(() => { getJSON<typeof docs>("/api/kb/documents").then(setDocs).catch(() => setError("Không lấy được dữ liệu từ API. Bạn kiểm tra ./start_app.sh còn chạy không.")); }, []);
  useEffect(() => {
    if (!open) return;
    let current = true;  // a slow answer for an earlier document must not replace the newer one
    getJSON<{ chunks: Chunk[] }>(`/api/kb/chunks?source=${encodeURIComponent(open)}`)
      .then((d) => current && setChunks(d.chunks)).catch(() => current && setError("Không lấy được dữ liệu từ API. Bạn kiểm tra ./start_app.sh còn chạy không."));
    return () => { current = false; };
  }, [open]);
  if (error) return <div className="page"><p className="eval-error">{error}</p></div>;
  if (!docs) return <div className="page muted">Đang tải (lần đầu phải nạp và chia chunk tài liệu)...</div>;
  const chapters = [...new Set(docs.documents.map((d) => d.chapter))];
  return (
    <div className="page info">
      <Stats items={[{ value: String(docs.documents.length), label: "tài liệu" }, { value: String(docs.total_chunks), label: "chunk" }, { value: String(chapters.length), label: "chương" }]} />
      <div className="kb">
        <div className="card kb-list">
          {chapters.map((c) => (
            <div key={c}><h4>{c}</h4>
              {docs.documents.filter((d) => d.chapter === c).map((d) => (
                <button key={d.source} type="button" aria-pressed={open === d.source} onClick={() => setOpen(d.source)}>
                  <span>{d.file}</span><small>{d.chunks} chunk</small>
                </button>
              ))}
            </div>
          ))}
        </div>
        <div className="card kb-chunks">
          {open ? chunks.map((c) => (
            <article key={c.n}><header><b>#{c.n}</b> <span className="muted">{c.section || "(không có mục)"}</span> <span className="mono muted">{c.chars} ký tự</span></header><p>{c.text}</p></article>
          )) : <p className="muted">Chọn một tài liệu để xem các chunk của nó, đúng như agent nhìn thấy khi tìm.</p>}
        </div>
      </div>
    </div>
  );
}

type Health = { ok: boolean; checks: { name: string; ok: boolean; ms: number; error?: string; hint?: string; model?: string; mode?: string; where?: string; collections?: number; runs?: number; eval_runs?: number; path?: string }[];
  loaded: Record<string, boolean>; settings: Record<string, string | number> };

export function HealthPage() {
  const [h, setH] = useState<Health | null>(null);
  const [warming, setWarming] = useState(false);
  const load = () => getJSON<Health>("/api/health").then(setH).catch((e) => toast(String(e), { error: true }));
  useEffect(() => { load(); }, []);
  async function warm() {
    setWarming(true);
    try { const r = await postJSON<{ seconds: Record<string, number> }>("/api/warm", {}); toast(`Đã nạp xong trong ${Object.values(r.seconds).reduce((a, b) => a + b, 0).toFixed(0)} s`); load(); }
    catch (e) { toast("Không nạp được model: " + String(e), { error: true }); }
    finally { setWarming(false); }
  }
  if (!h) return <div className="page muted">Đang kiểm tra...</div>;
  const NAMES: Record<string, string> = { ollama: "Ollama", llm: "LLM", qdrant: "Qdrant", run_store: "Nhật ký SQLite" };
  return (
    <div className="page info">
      <div className="health">
        {h.checks.map((c) => (
          <div key={c.name} className="card health-row">
            <span className={"health-dot " + (c.ok ? "ok" : "bad")} aria-hidden="true" />
            <b>{NAMES[c.name] ?? c.name}</b>
            <span className="muted">
              {c.error ?? c.hint ?? (c.name === "ollama" ? `model ${c.model} có sẵn` : c.name === "qdrant" ? `${c.mode === "server" ? "server" : "local mode"} · ${c.collections} collection` : c.name === "run_store" ? `${c.runs} run · ${c.eval_runs} eval run` : "")}
            </span>
            <span className="mono muted">{c.ms} ms</span>
          </div>
        ))}
      </div>
      <div className="card info-card">
        <b>Đã nạp trong API</b>
        <p className="muted">{Object.entries(h.loaded).map(([k, v]) => `${k}: ${v ? "có" : "chưa"}`).join(" · ")}</p>
        <button className="btn" type="button" disabled={warming} onClick={warm}>{warming ? "Đang nạp..." : "Nạp model ngay"}</button>
        <p className="muted">Thiết lập: {Object.entries(h.settings).map(([k, v]) => `${k} = ${v}`).join(" · ")}</p>
      </div>
    </div>
  );
}
