// Golden set: build and edit the question sets the eval measures with (api/routes/golden.py).
// Pick a set (or make a new one), let the LLM draft questions from chosen documents, read and fix
// each one, try it against the retrieval, mark it reviewed, save, then measure the whole set.
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { getJSON } from "../lib/api";
import { useConfirm } from "../lucian/ConfirmDialog";
import { InlineAlert } from "../lucian/InlineAlert";
import { Tabs } from "../lucian/Tabs";
import { toast } from "../lucian/Toasts";
import { call } from "./DocEditor";
import { refreshGolden, STATE_LABEL, STATE_PILL } from "./golden";
import "./info.css";
import "./data.css";
import "./golden-builder.css";

type SetRow = {
  file: string; items: number; format: "list" | "conversation"; builtin: boolean; primary: boolean; editable: boolean;
  has_ids: boolean; statuses: Record<string, number>; categories: Record<string, number>; modified: string;
  state: "ok" | "review" | "outdated" | null; reasons: string[]; error?: string;
};
type Job = { job_id: string; kind: string; label: string; status: string; log: string[]; elapsed_s: number; progress: [number, number] | null; eval_run_id: string | null; file?: string; stop?: boolean };
type Sets = { sets: SetRow[]; categories: string[]; kinds: string[]; statuses: string[]; job: Job | null; model: string };
type Item = {
  id?: string; question: string; reference_answer?: string; evidence?: string; evidence_all?: string[]; category?: string;
  tags?: string[]; lang?: string; source?: string[] | string; origin?: string; status?: string; split?: string; why?: string;
  [key: string]: unknown;
};
type Loaded = { file: string; format: string; editable: boolean; builtin: boolean; primary: boolean; items: Item[];
  check: { problems: Record<string, string[]>; state: string | null; reasons: string[] } | null; generating: boolean };
type Check = { pieces: string[]; first_rank: Record<string, number | null>; "recall@5": number | null; k: number;
  rows: { rank: number; label: string; source: string; score: string; hits: string[]; preview: string }[] };
type Doc = { source: string; chunks: number };

const CATEGORY: Record<string, string> = {
  fact_single: "Một ý", exact_term: "Thuật ngữ", multi_hop: "Nhiều đoạn", summary: "Tóm tắt", reasoning: "Suy luận",
  not_in_docs: "Không có trong tài liệu", injection: "Prompt injection", no_retrieval: "Không cần tìm",
};
const KIND_HELP: Record<string, string> = {
  fact_single: "LLM đọc một chunk, hỏi một ý có trong đó.",
  multi_hop: "LLM đọc hai chunk của cùng tài liệu, hỏi câu cần cả hai.",
  not_in_docs: "Câu cùng chủ đề nhưng tài liệu không trả lời: agent phải từ chối.",
};
const STATUS: Record<string, [string, string]> = { draft: ["Nháp", "warn"], reviewed: ["Đã duyệt", "ok"], kept: ["Có sẵn", ""], "-": ["Chưa ghi", ""] };
const NO_EVIDENCE = ["not_in_docs", "injection", "no_retrieval"];
const keyOf = (item: Item, n: number) => item.id || `#${n + 1}`;
const asList = (v: string[] | string | undefined) => (Array.isArray(v) ? v : v ? [v] : []);
const when = (iso: string) => new Date(iso).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });

export function GoldenBuilder() {
  const [params, setParams] = useSearchParams();
  const [meta, setMeta] = useState<Sets | null>(null);
  const [error, setError] = useState("");
  const file = params.get("set") || meta?.sets.find((s) => s.primary)?.file || meta?.sets[0]?.file || "";
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [items, setItems] = useState<Item[]>([]);
  const [dirty, setDirty] = useState(false);
  const [openKey, setOpenKey] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [cat, setCat] = useState("");
  const [status, setStatus] = useState("");
  const [onlyProblems, setOnlyProblems] = useState(false);
  const [job, setJob] = useState<Job | null>(null);
  const [saving, setSaving] = useState(false);
  const [confirm, dialog] = useConfirm();
  const timer = useRef(0);

  const loadMeta = () => getJSON<Sets>("/api/golden/sets").then((d) => {
    setMeta(d); setError("");
    if (d.job && d.job.status === "running") follow(d.job);
  }).catch(() => setError("Không lấy được dữ liệu từ API. Bạn kiểm tra ./start_app.sh còn chạy không."));
  const loadSet = (f: string, fresh = false) => {
    if (!f) return;
    if (fresh) setLoaded(null);
    call<Loaded>("GET", `/api/golden/sets/${encodeURIComponent(f)}`).then((d) => { setLoaded(d); setItems(d.items); setDirty(false); })
      .catch((e) => toast((e as Error).message, { error: true }));
  };

  useEffect(() => { loadMeta(); return () => clearInterval(timer.current); }, []);
  useEffect(() => { if (file) loadSet(file, true); setOpenKey(null); }, [file]);
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) e.preventDefault(); };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty]);

  function pick(f: string) {
    if (f === file) return;
    if (dirty && !window.confirm("Bộ câu hỏi đang sửa chưa được lưu. Bỏ thay đổi và mở bộ khác?")) return;
    setParams({ set: f });
  }

  function follow(j: Job) {
    setJob(j);
    clearInterval(timer.current);
    timer.current = window.setInterval(async () => {
      try {
        const now = await getJSON<Job>(`/api/jobs/${j.job_id}`);
        setJob(now);
        if (now.kind === "golden" && now.file && now.file === fileRef.current && !dirtyRef.current) reloadItems(now.file);
        if (now.status !== "running") {
          clearInterval(timer.current);
          if (now.kind === "golden") toast(now.status === "done" ? "Đã sinh xong câu hỏi nháp, bạn đọc và duyệt từng câu" : "Sinh câu hỏi bị lỗi, xem log", { error: now.status !== "done" });
          else toast(now.status === "done" ? "Đo xong, kết quả có ở màn Đánh giá" : "Eval bị lỗi, xem log", { error: now.status !== "done" });
          loadMeta(); refreshGolden();
          if (now.file === fileRef.current && !dirtyRef.current) loadSet(now.file!);
        }
      } catch { /* API restarting: try again */ }
    }, 2500);
  }
  // The interval reads these, so keep them in refs.
  const fileRef = useRef(file); fileRef.current = file;
  const dirtyRef = useRef(dirty); dirtyRef.current = dirty;
  const reloadItems = (f: string) => call<Loaded>("GET", `/api/golden/sets/${encodeURIComponent(f)}`).then((d) => { if (!dirtyRef.current) { setLoaded(d); setItems(d.items); } }).catch(() => {});

  function edit(n: number, patch: Partial<Item>) {
    setItems((list) => list.map((it, i) => (i === n ? { ...it, ...patch } : it)));
    setDirty(true);
  }
  function removeAt(n: number) { setItems((list) => list.filter((_, i) => i !== n)); setDirty(true); setOpenKey(null); }
  function add() {
    const fresh: Item = { question: "", reference_answer: "", evidence: "", category: "fact_single", tags: [], lang: "vi", source: [], origin: "manual", status: "draft", split: "dev", why: "" };
    setItems((list) => [fresh, ...list]); setDirty(true); setOpenKey("#1"); setQuery(""); setCat(""); setStatus(""); setOnlyProblems(false);
  }
  function duplicate(n: number) {
    setItems((list) => { const copy = { ...list[n], id: undefined, status: "draft", origin: "manual" }; const out = [...list]; out.splice(n + 1, 0, copy); return out; });
    setDirty(true);
  }

  async function save() {
    if (!loaded || saving) return;
    setSaving(true);
    try {
      const r = await call<{ items: number; backup: string | null; check: Loaded["check"] }>("PUT", `/api/golden/sets/${encodeURIComponent(file)}`, { items });
      toast(`Đã lưu ${r.items} câu${r.backup ? ", bản cũ ở " + r.backup : ""}`);
      setDirty(false); loadSet(file); loadMeta(); refreshGolden();
    } catch (e) { toast((e as Error).message, { error: true }); } finally { setSaving(false); }
  }

  async function createSet(name: string, copyFrom: string) {
    try {
      const r = await call<{ file: string }>("POST", "/api/golden/sets", { name, copy_from: copyFrom || null });
      toast(`Đã tạo ${r.file}`); await loadMeta(); setParams({ set: r.file });
    } catch (e) { toast((e as Error).message, { error: true }); }
  }

  function deleteSet() {
    confirm({
      title: `Xoá ${file}?`, confirm: "Xoá bộ câu hỏi",
      body: `File eval/golden/${file} bị bỏ. Bản sao được giữ trong var/golden_backups/ nếu bạn cần lấy lại bằng tay.`,
      run: async () => {
        try { await call("DELETE", `/api/golden/sets/${encodeURIComponent(file)}`); toast(`Đã xoá ${file}`); setParams({}); setDirty(false); loadMeta(); refreshGolden(); }
        catch (e) { toast((e as Error).message, { error: true }); }
      },
    });
  }

  async function measure(onlyReviewed: boolean) {
    if (dirty) { toast("Lưu bộ câu hỏi trước rồi đo, eval đọc file trên đĩa.", { error: true }); return; }
    try { follow(await call<Job>("POST", `/api/golden/sets/${encodeURIComponent(file)}/eval`, { only_reviewed: onlyReviewed })); toast("Đã bắt đầu đo retrieval (khoảng 1 đến 2 phút)"); }
    catch (e) { toast((e as Error).message, { error: true }); }
  }

  async function stop() {
    if (!job) return;
    try { setJob(await call<Job>("POST", `/api/jobs/${job.job_id}/stop`, {})); toast("Sẽ dừng sau câu đang sinh"); } catch (e) { toast((e as Error).message, { error: true }); }
  }

  const problems = loaded?.check?.problems ?? {};
  const shown = useMemo(() => items.map((it, n) => ({ it, n })).filter(({ it, n }) => {
    if (cat && it.category !== cat) return false;
    if (status && (it.status || "-") !== status) return false;
    if (onlyProblems && !problems[keyOf(it, n)]) return false;
    const q = query.trim().toLowerCase();
    return !q || [it.id, it.question, it.evidence, it.reference_answer, ...(it.tags ?? [])].some((v) => String(v ?? "").toLowerCase().includes(q));
  }), [items, cat, status, onlyProblems, query, problems]);

  if (error) return <div className="page"><p className="eval-error">{error}</p></div>;
  if (!meta) return <div className="page muted">Đang tải...</div>;

  const row = meta.sets.find((s) => s.file === file);
  const running = job?.status === "running";
  const drafts = items.filter((i) => i.status === "draft").length;
  const reviewed = items.filter((i) => i.status === "reviewed" || i.status === "kept").length;
  const problemCount = Object.keys(problems).length;
  const editable = !!loaded?.editable;

  return (
    <div className="page info gb">
      {dialog}
      <p className="info-sub muted">Golden set là bộ đề có đáp án để đo hệ thống: mỗi câu có một đoạn <b>evidence</b> chép nguyên văn từ tài liệu, và eval tính là tìm đúng khi một chunk trả về chứa đoạn đó. Câu do LLM sinh có trạng thái <b>Nháp</b>. Bạn đọc, sửa, bấm Duyệt cho câu dùng được, rồi đo. Hướng dẫn chi tiết: <span className="mono">docs/GOLDEN_SET_GUIDE_vi.md</span>.</p>

      <div className="gb-layout">
        <aside className="card gb-sets">
          <h4>Bộ câu hỏi</h4>
          {meta.sets.map((s) => (
            <button key={s.file} type="button" aria-pressed={s.file === file} onClick={() => pick(s.file)}>
              <span className="mono">{s.file.replace(/^golden_set_/, "").replace(/\.json$/, "")}</span>
              <small>{s.items} câu{s.statuses.draft ? ` · ${s.statuses.draft} nháp` : ""}{s.primary ? " · eval của app" : s.builtin ? " · có sẵn" : ""}</small>
              {s.state && s.state !== "ok" ? <span className={"dot " + s.state} title={STATE_LABEL[s.state] + ": " + s.reasons.join("; ")} /> : null}
            </button>
          ))}
          <NewSetForm sets={meta.sets} onCreate={createSet} />
        </aside>

        <section className="gb-main">
          {!row || !loaded ? <div className="card info-card"><p className="muted">{file ? "Đang mở..." : "Chưa có bộ câu hỏi nào. Tạo một bộ ở cột bên trái."}</p></div> : (<>
            <article className="card info-card gb-head">
              <header>
                <b className="mono">{file}</b>
                {row.state ? <span className={"pill " + STATE_PILL[row.state]}>{STATE_LABEL[row.state]}</span> : null}
                {row.primary ? <span className="pill">eval của app</span> : row.builtin ? <span className="pill">có sẵn, bài học dùng</span> : <span className="pill">tạo trong app</span>}
                {dirty ? <span className="pill warn">chưa lưu</span> : null}
              </header>
              <p className="gb-counts">
                <span><b>{items.length}</b> câu</span>
                <span><b>{drafts}</b> nháp</span>
                <span><b>{reviewed}</b> đã duyệt hoặc có sẵn</span>
                <span className={problemCount ? "bad" : ""}><b>{problemCount}</b> câu có evidence không khớp tài liệu</span>
                <span className="muted">Sửa lần cuối {when(row.modified)}</span>
              </p>
              {!editable ? <InlineAlert tone="info" title="Bộ câu hỏi hội thoại">Mỗi câu có lịch sử trò chuyện (history). Màn này chỉ xem được, bạn sửa trong file JSON. Đo nó ở màn Đánh giá, mục câu hỏi nối tiếp.</InlineAlert> : null}
              {row.builtin && editable ? <p className="muted">Bộ có sẵn: {row.primary ? "eval của app và trang Đánh giá đo bằng bộ này" : "các trang của app Học RAG đọc bộ này"}. Sửa được, mỗi lần lưu app giữ bản cũ trong var/golden_backups/.</p> : null}
              <div className="data-acts">
                <button className="btn" type="button" disabled={!dirty || saving || !editable} onClick={save}>{saving ? "Đang lưu..." : "Lưu"}</button>
                <button className="btn ghost" type="button" disabled={!dirty} onClick={() => { setItems(loaded.items); setDirty(false); }}>Bỏ thay đổi</button>
                <button className="btn ghost" type="button" disabled={!editable || running} onClick={() => measure(false)}>Đo retrieval cả bộ</button>
                <button className="btn ghost" type="button" disabled={!editable || running || !reviewed} onClick={() => measure(true)} title="Chỉ các câu Đã duyệt hoặc Có sẵn">Chỉ đo câu đã duyệt</button>
                <a className="btn ghost" href={`/api/golden/sets/${encodeURIComponent(file)}/download`} download>Tải JSON</a>
                {!row.builtin ? <button className="btn ghost danger" type="button" onClick={deleteSet}>Xoá bộ</button> : null}
              </div>
              {job ? (
                <div className="gb-job">
                  <header>
                    <b>{job.kind === "golden" ? "Sinh câu hỏi" : "Đo retrieval"}</b>
                    <span className={"pill " + (job.status === "running" ? "warn" : job.status === "done" ? "ok" : "bad")}>{job.status === "running" ? (job.progress ? `${job.progress[0]}/${job.progress[1]}` : "đang chạy") : job.status === "done" ? "xong" : "lỗi"}</span>
                    <span className="muted">{Math.round(job.elapsed_s)} s</span>
                    <span className="grow" />
                    {job.kind === "golden" && job.status === "running" ? <button className="btn ghost" type="button" disabled={!!job.stop} onClick={stop}>Dừng</button> : null}
                    {job.kind === "eval" && job.status === "done" ? <Link className="btn ghost" to="/eval">Xem ở màn Đánh giá →</Link> : null}
                  </header>
                  <pre className="data-log">{job.log.slice(-6).join("\n") || "..."}</pre>
                </div>
              ) : null}
            </article>

            {editable ? <Generate file={file} model={meta.model} busy={running} onStarted={(j) => { if (dirty) toast("Câu mới được ghi thẳng vào file. Lưu hoặc bỏ thay đổi của bạn trước để không đè lên nhau.", { error: true }); follow(j); }} dirty={dirty} /> : null}

            <div className="gb-filters">
              <input className="select" value={query} placeholder="Tìm trong câu hỏi, evidence, id, tag..." onChange={(e) => setQuery(e.target.value)} aria-label="Tìm câu hỏi" />
              <select className="select" value={cat} onChange={(e) => setCat(e.target.value)} aria-label="Lọc theo loại câu">
                <option value="">Mọi loại câu</option>
                {meta.categories.map((c) => <option key={c} value={c}>{CATEGORY[c] ?? c}</option>)}
              </select>
              <select className="select" value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Lọc theo trạng thái">
                <option value="">Mọi trạng thái</option>
                {Object.entries(STATUS).map(([k, [label]]) => <option key={k} value={k}>{label}</option>)}
              </select>
              <label className="data-check"><input type="checkbox" checked={onlyProblems} onChange={(e) => setOnlyProblems(e.target.checked)} /> Chỉ câu có lỗi</label>
              <span className="grow" />
              {editable && shown.some(({ it }) => it.status === "draft") ? (
                <button className="btn ghost" type="button" onClick={() => { const keys = new Set(shown.map(({ n }) => n)); setItems((l) => l.map((it, i) => (keys.has(i) && it.status === "draft" ? { ...it, status: "reviewed" } : it))); setDirty(true); }}>
                  Duyệt {shown.filter(({ it }) => it.status === "draft").length} câu nháp đang hiện</button>
              ) : null}
              {editable ? <button className="btn" type="button" onClick={add}>Thêm câu</button> : null}
            </div>

            <div className="gb-list">
              {shown.length === 0 ? <div className="card info-card"><p className="muted">{items.length ? "Không có câu nào khớp bộ lọc." : "Bộ này chưa có câu nào. Bấm Thêm câu để viết tay, hoặc để LLM sinh nháp ở khung phía trên."}</p></div> : null}
              {shown.map(({ it, n }) => {
                const key = keyOf(it, n);
                return (
                  <QuestionRow key={key + ":" + n} item={it} label={key} problems={problems[key]} open={openKey === key} editable={editable}
                    onToggle={() => setOpenKey(openKey === key ? null : key)} onChange={(patch) => edit(n, patch)}
                    onRemove={() => removeAt(n)} onDuplicate={() => duplicate(n)} />
                );
              })}
            </div>
          </>)}
        </section>
      </div>
    </div>
  );
}

function NewSetForm({ sets, onCreate }: { sets: SetRow[]; onCreate: (name: string, copyFrom: string) => void }) {
  const [name, setName] = useState("");
  const [copy, setCopy] = useState("");
  return (
    <form className="gb-new" onSubmit={(e) => { e.preventDefault(); if (name.trim()) { onCreate(name.trim(), copy); setName(""); setCopy(""); } }}>
      <h4>Tạo bộ mới</h4>
      <input className="select" value={name} placeholder="Tên, ví dụ thử nghiệm chương 5" onChange={(e) => setName(e.target.value)} aria-label="Tên bộ câu hỏi mới" />
      <select className="select" value={copy} onChange={(e) => setCopy(e.target.value)} aria-label="Sao chép từ">
        <option value="">Bộ trống</option>
        {sets.filter((s) => s.editable).map((s) => <option key={s.file} value={s.file}>Sao chép từ {s.file}</option>)}
      </select>
      <button className="btn" type="submit" disabled={!name.trim()}>Tạo</button>
    </form>
  );
}

function Generate({ file, model, busy, dirty, onStarted }: { file: string; model: string; busy: boolean; dirty: boolean; onStarted: (j: Job) => void }) {
  const [docs, setDocs] = useState<Doc[]>([]);
  const [picked, setPicked] = useState<string[]>([]);
  const [filter, setFilter] = useState("");
  const [count, setCount] = useState(10);
  const [kinds, setKinds] = useState<string[]>(["fact_single"]);
  const [plain, setPlain] = useState(false);
  const [english, setEnglish] = useState(false);
  const [open, setOpen] = useState(false);
  useEffect(() => { if (open && !docs.length) getJSON<{ documents: Doc[] }>("/api/kb/documents").then((d) => setDocs(d.documents)).catch(() => {}); }, [open]);

  async function start() {
    if (dirty && !window.confirm("Bạn đang có thay đổi chưa lưu. LLM sẽ ghi câu mới thẳng vào file, sau đó bấm Lưu sẽ đè mất các câu mới. Vẫn sinh?")) return;
    try {
      const r = await call<{ job: Job }>("POST", "/api/golden/generate", { file, sources: picked.length ? picked : null, count, kinds, no_diacritics: plain, english });
      onStarted(r.job); toast(`Đã bắt đầu sinh ${count} câu bằng ${model}`);
    } catch (e) { toast((e as Error).message, { error: true }); }
  }

  const shownDocs = docs.filter((d) => !filter || d.source.toLowerCase().includes(filter.toLowerCase()));
  const minutes = Math.max(1, Math.round((count * 12) / 60));
  return (
    <details className="card info-card gb-gen" open={open} onToggle={(e) => setOpen((e.currentTarget as HTMLDetailsElement).open)}>
      <summary><b>Sinh câu hỏi bằng LLM</b><span className="muted">{model} đọc chunk của tài liệu và viết câu hỏi nháp, có evidence chép nguyên văn</span></summary>
      <Tabs label="Thiết lập sinh câu hỏi" tabs={[
        { id: "what", label: "Loại câu", content: (
          <div className="gb-gen-grid">
            <label>Số câu<input className="select" type="number" min={1} max={100} value={count} onChange={(e) => setCount(Math.max(1, Math.min(100, Number(e.target.value) || 1)))} /></label>
            <fieldset>
              <legend>Loại câu (luân phiên)</legend>
              {["fact_single", "multi_hop", "not_in_docs"].map((k) => (
                <label key={k} className="data-check" title={KIND_HELP[k]}>
                  <input type="checkbox" checked={kinds.includes(k)} onChange={(e) => setKinds((l) => (e.target.checked ? [...l, k] : l.filter((x) => x !== k)))} />
                  {CATEGORY[k]} <small className="muted">{KIND_HELP[k]}</small>
                </label>
              ))}
            </fieldset>
            <fieldset>
              <legend>Thêm biến thể (cùng evidence)</legend>
              <label className="data-check"><input type="checkbox" checked={plain} onChange={(e) => setPlain(e.target.checked)} /> Gõ không dấu <small className="muted">không tốn thêm lần gọi LLM</small></label>
              <label className="data-check"><input type="checkbox" checked={english} onChange={(e) => setEnglish(e.target.checked)} /> Hỏi bằng tiếng Anh <small className="muted">trong cùng lần gọi</small></label>
            </fieldset>
          </div>
        ) },
        { id: "docs", label: picked.length ? `Tài liệu (${picked.length})` : "Tài liệu", content: (
          <div className="gb-docs">
            <div className="gb-docs-head">
              <input className="select" value={filter} placeholder="Lọc tài liệu..." onChange={(e) => setFilter(e.target.value)} aria-label="Lọc tài liệu" />
              <button className="btn ghost" type="button" onClick={() => setPicked(Array.from(new Set([...picked, ...shownDocs.map((d) => d.source)])))}>Chọn {shownDocs.length} đang hiện</button>
              <button className="btn ghost" type="button" disabled={!picked.length} onClick={() => setPicked([])}>Bỏ chọn</button>
            </div>
            <p className="muted">{picked.length ? `${picked.length} tài liệu được chọn.` : "Không chọn tài liệu nào thì LLM đọc rải đều mọi tài liệu."} Chunk đã có evidence trong bộ này được đọc sau cùng.</p>
            <ul>
              {shownDocs.map((d) => (
                <li key={d.source}><label className="data-check">
                  <input type="checkbox" checked={picked.includes(d.source)} onChange={(e) => setPicked((l) => (e.target.checked ? [...l, d.source] : l.filter((x) => x !== d.source)))} />
                  <span className="mono">{d.source}</span><small className="muted">{d.chunks} chunk</small>
                </label></li>
              ))}
            </ul>
          </div>
        ) },
      ]} />
      <div className="doc-foot">
        <span className="muted">Khoảng {minutes} phút với model chạy local. Câu có evidence không khớp nguyên văn tài liệu bị bỏ.</span>
        <span className="grow" />
        <button className="btn" type="button" disabled={busy || !kinds.length} onClick={start}>Sinh {count} câu</button>
      </div>
    </details>
  );
}

function QuestionRow({ item, label, problems, open, editable, onToggle, onChange, onRemove, onDuplicate }: {
  item: Item; label: string; problems?: string[]; open: boolean; editable: boolean;
  onToggle: () => void; onChange: (patch: Partial<Item>) => void; onRemove: () => void; onDuplicate: () => void;
}) {
  const [check, setCheck] = useState<Check | null>(null);
  const [checking, setChecking] = useState(false);
  const [st, cls] = STATUS[item.status || "-"] ?? [item.status!, ""];
  const noEvidence = NO_EVIDENCE.includes(item.category || "");
  const pieces = item.evidence_all?.length ? item.evidence_all : item.evidence ? [item.evidence] : [];

  async function tryIt() {
    setChecking(true);
    try { setCheck(await call<Check>("POST", "/api/golden/check", { question: item.question, evidence: item.evidence ?? "", evidence_all: item.evidence_all ?? null, category: item.category ?? "" })); }
    catch (e) { toast((e as Error).message, { error: true }); } finally { setChecking(false); }
  }

  return (
    <article className={"card gb-q" + (open ? " open" : "") + (problems ? " has-problem" : "")}>
      <button type="button" className="gb-q-head" aria-expanded={open} onClick={onToggle}>
        <span className="mono muted">{label}</span>
        <span className={"pill " + cls}>{st}</span>
        <span className="pill">{CATEGORY[item.category || ""] ?? item.category ?? "?"}</span>
        <span className="gb-q-text">{item.question || <em className="muted">(chưa có câu hỏi)</em>}</span>
        {problems ? <span className="pill bad" title={problems.join("\n")}>evidence lỗi</span> : null}
      </button>
      {!open ? (pieces.length ? <p className="gb-q-ev"><span className="muted">evidence:</span> {pieces.join(" · ")}</p> : null) : (
        <div className="gb-q-body">
          {problems ? <p className="eval-error">{problems.join("; ")}</p> : null}
          <label>Câu hỏi<textarea className="doc-text gb-small" value={item.question} disabled={!editable} onChange={(e) => onChange({ question: e.target.value })} /></label>
          <label>Đáp án mẫu (reference_answer)<textarea className="doc-text gb-small" value={item.reference_answer ?? ""} disabled={!editable} onChange={(e) => onChange({ reference_answer: e.target.value })} /></label>
          {noEvidence ? <p className="muted">Loại câu này không cần evidence: eval chấm việc agent từ chối hoặc không tìm.</p> : item.category === "multi_hop" ? (
            <label>Evidence, mỗi dòng một đoạn (evidence_all, chép nguyên văn từ tài liệu)
              <textarea className="doc-text gb-small" value={(item.evidence_all ?? (item.evidence ? [item.evidence] : [])).join("\n")} disabled={!editable}
                onChange={(e) => { const lines = e.target.value.split("\n"); onChange({ evidence_all: lines, evidence: lines[0] ?? "" }); }} />
            </label>
          ) : (
            <label>Evidence (chép nguyên văn một đoạn ngắn từ tài liệu)<input className="select mono" value={item.evidence ?? ""} disabled={!editable} onChange={(e) => onChange({ evidence: e.target.value })} /></label>
          )}
          <div className="gb-q-meta">
            <label>Loại câu<select className="select" value={item.category ?? ""} disabled={!editable} onChange={(e) => onChange({ category: e.target.value })}>
              {Object.entries(CATEGORY).map(([k, v]) => <option key={k} value={k}>{v} ({k})</option>)}</select></label>
            <label>Trạng thái<select className="select" value={item.status ?? ""} disabled={!editable} onChange={(e) => onChange({ status: e.target.value || undefined })}>
              <option value="">(không ghi)</option>{["draft", "reviewed", "kept"].map((k) => <option key={k} value={k}>{STATUS[k][0]}</option>)}</select></label>
            <label>Split<select className="select" value={item.split ?? ""} disabled={!editable} onChange={(e) => onChange({ split: e.target.value || undefined })}>
              <option value="">(không ghi)</option><option value="dev">dev</option><option value="holdout">holdout</option></select></label>
            <label>Ngôn ngữ<select className="select" value={item.lang ?? ""} disabled={!editable} onChange={(e) => onChange({ lang: e.target.value || undefined })}>
              <option value="">(không ghi)</option><option value="vi">vi</option><option value="en">en</option></select></label>
          </div>
          <label>Tag, cách nhau bằng dấu phẩy<input className="select" value={(item.tags ?? []).join(", ")} disabled={!editable} onChange={(e) => onChange({ tags: e.target.value.split(",").map((t) => t.trim()).filter(Boolean) })} /></label>
          <label>Tài liệu nguồn (source), cách nhau bằng dấu phẩy<input className="select mono" value={asList(item.source).join(", ")} disabled={!editable} onChange={(e) => onChange({ source: e.target.value.split(",").map((t) => t.trim()).filter(Boolean) })} /></label>
          <label>Ghi chú (why)<textarea className="doc-text gb-small" value={item.why ?? ""} disabled={!editable} onChange={(e) => onChange({ why: e.target.value })} /></label>
          {item.origin ? <p className="muted">Nguồn gốc: <span className="mono">{item.origin}</span></p> : null}
          <div className="data-acts">
            {editable && item.status !== "reviewed" ? <button className="btn" type="button" onClick={() => onChange({ status: "reviewed" })}>Duyệt</button> : null}
            <button className="btn ghost" type="button" disabled={checking || !item.question.trim()} onClick={tryIt}>{checking ? "Đang tìm..." : "Thử tìm"}</button>
            {editable ? <button className="btn ghost" type="button" onClick={onDuplicate}>Nhân bản</button> : null}
            {editable ? <button className="btn ghost danger" type="button" onClick={onRemove}>Bỏ câu này</button> : null}
          </div>
          {check ? (
            <div className="gb-check">
              <p>{check.pieces.length
                ? <>{check.pieces.map((p) => <span key={p} className={"pill " + (check.first_rank[p] && check.first_rank[p]! <= 5 ? "ok" : check.first_rank[p] ? "warn" : "bad")}>{check.first_rank[p] ? `hạng ${check.first_rank[p]}` : "không có trong top 10"}</span>)}
                  {" "}recall@5 = {check["recall@5"]?.toFixed(2).replace(".", ",")}. Agent gửi {check.k} chunk đầu cho LLM.</>
                : "Câu không có evidence: xem các chunk tìm được để chắc tài liệu thật sự không trả lời."}</p>
              <ol>
                {check.rows.map((r) => (
                  <li key={r.rank} className={r.hits.length ? "hit" : ""}>
                    <b>#{r.rank}</b> <span className="mono muted">{r.score}</span> <span>{r.label}</span>
                    <small className="muted">{r.preview}</small>
                  </li>
                ))}
              </ol>
            </div>
          ) : null}
        </div>
      )}
    </article>
  );
}
