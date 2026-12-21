// Dữ liệu, in four tabs (?tab=):
//   Tài liệu   the documents: add (file, URL, written here), read the chunks, edit, rename, remove
//   Vector DB  the index and Qdrant: update, rebuild, embed again, the collections
//   Graph      GraphRAG: LLM extraction per document, build the graph
//   Thùng rác  removed documents and old versions: restore or delete for good
// The golden-set warning sits above the tabs; the sets are edited on the Golden set screen.
// API: api/routes/data.py.
import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { getJSON, postJSON } from "../lib/api";
import { useConfirm } from "../lucian/ConfirmDialog";
import { Dropzone, type UploadRow } from "../lucian/Dropzone";
import { InlineAlert } from "../lucian/InlineAlert";
import { Tabs } from "../lucian/Tabs";
import { toast } from "../lucian/Toasts";
import { DocEditor, type EditResult } from "./DocEditor";
import { goldenDetails, setGoldenStatus, type GoldenStatus } from "./golden";
import { TrashCard } from "./TrashCard";
import "./info.css";
import "./data.css";

type FileRow = { source: string; file: string; folder: string; type: string; bytes: number; modified: string; loaded: boolean };
type Job = { job_id: string; kind: string; label: string; status: string; log: string[]; elapsed_s: number };
type Collection = { name: string; where: string; points: number | null; kind: string; active: boolean; link: string | null };
type Qdrant = {
  mode: string; url: string; dashboard: string; local_dir?: string; where?: string; error?: string; errors?: string[];
  active: { collection: string; on_server: boolean; chunks: number; fallback: string | null; expected?: boolean; link: string | null } | null;
  collections: Collection[];
};
type Overview = {
  files: FileRow[]; folders: string[]; upload_types: string[]; max_mb: number; qdrant: Qdrant; golden: GoldenStatus;
  index: { state: "fresh" | "stale" | "not_loaded" | "building"; added?: string[]; removed?: string[]; changed?: string[]; job?: Job };
};
type Saved = { source: string; converted: boolean; url?: string };
type ChangeResult = { saved?: Saved[]; errors?: { file: string; error: string; status: number }[]; job: Job | null };
type Chunk = { n: number; section: string; chars: number; text: string };
type GraphState = "full" | "partial" | "none";
type GraphDoc = { source: string; chunks: number; extracted: number; entities: number; state: GraphState };
type GraphBuilt = { nodes: number; edges: number; components: number; largest_component: number; isolated_nodes: number;
  top_degree: [string, number][]; built_at: string; seconds: number; export: string | null };
type GraphOverview = { model: string; strategy: string; chunks: number; extracted: number; documents: GraphDoc[]; job: Job | null; built: GraphBuilt | null };
type Mode = "update" | "rebuild" | "reembed";
const GRAPH_LABEL: Record<GraphState, string> = { full: "Đã vào graph", partial: "Một phần", none: "Chưa có graph" };
const GRAPH_PILL: Record<GraphState, string> = { full: "ok", partial: "warn", none: "" };

const API_DOWN = "Không lấy được dữ liệu từ API. Bạn kiểm tra ./start_app.sh còn chạy không.";
const INDEX = {
  fresh: ["ok", "Đã cập nhật", "Agent đang tìm trên đúng các tài liệu trong data/."],
  stale: ["warn", "Cần cập nhật", "Tài liệu trong data/ khác với bản agent đang dùng. Bấm Cập nhật index để embed phần mới."],
  not_loaded: ["", "Chưa nạp", "API chưa nạp tài liệu. Câu hỏi đầu tiên (hoặc nút Cập nhật index) sẽ nạp và embed."],
  building: ["warn", "Đang cập nhật", "Đang đọc lại data/, embed chunk mới và ghi vào Qdrant."],
} as const;
const size = (b: number) => (b > 1048576 ? (b / 1048576).toFixed(1).replace(".", ",") + " MB" : Math.max(1, Math.round(b / 1024)) + " KB");
const when = (iso: string | null | undefined) => (iso ? new Date(iso).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit" }) : "–");

/** POST multipart with upload progress (fetch has none). */
function upload(form: FormData, onProgress: (p: number) => void): Promise<ChangeResult> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/data/upload");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(JSON.parse(xhr.responseText));
      else reject(new Error(detail(xhr.responseText) || `${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error(API_DOWN));
    xhr.send(form);
  });
}

function detail(text: string): string {
  try { const d = JSON.parse(text).detail; return typeof d === "string" ? d : JSON.stringify(d); } catch { return text; }
}

async function send<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, { method, headers: body ? { "content-type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  if (!res.ok) throw new Error(detail(await res.text()) || `${res.status}`);
  return res.json();
}

export function Data() {
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState("");
  const [folder, setFolder] = useState("");
  const [overwrite, setOverwrite] = useState(false);
  const [rows, setRows] = useState<UploadRow[]>([]);
  const [progress, setProgress] = useState(0);
  const [busy, setBusy] = useState(false);
  const [url, setUrl] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [chunks, setChunks] = useState<Chunk[] | null>(null);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [filter, setFilter] = useState("");
  const [graph, setGraph] = useState<GraphOverview | null>(null);
  const [graphJob, setGraphJob] = useState<Job | null>(null);
  const [graphFilter, setGraphFilter] = useState<"" | GraphState>("");
  const [tab, setTab] = useState<"chunks" | "text">("chunks");
  const [dirty, setDirty] = useState(false);
  const [newName, setNewName] = useState("");
  const [newText, setNewText] = useState("");
  const [trashKey, setTrashKey] = useState(0);
  const [trashCount, setTrashCount] = useState(0);
  const [adding, setAdding] = useState(false);
  const [params, setParams] = useSearchParams();
  const section = (["docs", "vector", "graph", "trash"] as const).find((t) => t === params.get("tab")) ?? "docs";
  const [confirm, dialog] = useConfirm();
  const timer = useRef(0);
  const graphTimer = useRef(0);

  const load = () => getJSON<Overview>("/api/data/overview").then((d) => {
    setData(d); setError(""); setGoldenStatus(d.golden);
    if (d.index.state === "building" && d.index.job) follow(d.index.job);
  }).catch(() => setError(API_DOWN));
  const loadCounts = () => getJSON<{ documents: { source: string; chunks: number }[] }>("/api/kb/documents")
    .then((d) => setCounts(Object.fromEntries(d.documents.map((x) => [x.source, x.chunks])))).catch(() => {});

  const loadGraph = () => getJSON<GraphOverview>("/api/data/graph").then((g) => {
    setGraph(g);
    if (g.job && g.job.status === "running") followGraph(g.job);
  }).catch(() => {});

  useEffect(() => { load(); loadCounts(); loadGraph(); return () => { clearInterval(timer.current); clearInterval(graphTimer.current); }; }, []);

  function followGraph(j: Job) {
    setGraphJob(j);
    clearInterval(graphTimer.current);
    graphTimer.current = window.setInterval(async () => {
      try {
        const now = await getJSON<Job>(`/api/jobs/${j.job_id}`);
        setGraphJob(now);
        if (now.log.length) getJSON<GraphOverview>("/api/data/graph").then(setGraph).catch(() => {});
        if (now.status !== "running") {
          clearInterval(graphTimer.current);
          const what = now.label === "build graph" ? "Build graph" : "Trích xuất graph";
          toast(now.status === "done" ? (now.label === "build graph" ? "Đã build graph" : "Trích xuất graph đã dừng hoặc chạy xong") : `${what} bị lỗi, xem log`, { error: now.status !== "done" });
          loadGraph();
        }
      } catch { clearInterval(graphTimer.current); }
    }, 3000);
  }

  async function extractGraph(sources: string[] | null) {
    try { followGraph((await postJSON<{ job: Job }>("/api/data/graph/extract", { sources })).job); }
    catch (e) { toast(detail(String((e as Error).message).replace(/^\d+ [^:]*: /, "")), { error: true }); }
  }

  async function buildGraph() {
    try { followGraph((await postJSON<{ job: Job }>("/api/data/graph/build", {})).job); }
    catch (e) { toast(detail(String((e as Error).message).replace(/^\d+ [^:]*: /, "")), { error: true }); }
  }

  async function stopGraph() {
    if (!graphJob) return;
    try { setGraphJob(await postJSON<Job>(`/api/jobs/${graphJob.job_id}/stop`, {})); toast("Sẽ dừng sau chunk đang chạy"); }
    catch (e) { toast((e as Error).message, { error: true }); }
  }

  function follow(j: Job | null) {
    if (!j) return;
    setJob(j);
    clearInterval(timer.current);
    timer.current = window.setInterval(async () => {
      try {
        const now = await getJSON<Job>(`/api/jobs/${j.job_id}`);
        setJob(now);
        if (now.status !== "running") {
          clearInterval(timer.current);
          toast(now.status === "done" ? "Index đã cập nhật, agent dùng tài liệu mới" : "Cập nhật index bị lỗi, xem log", { error: now.status !== "done" });
          load(); loadCounts(); loadGraph(); setTrashKey((k) => k + 1);
        }
      } catch { clearInterval(timer.current); }
    }, 2000);
  }

  function after(r: ChangeResult, what: string) {
    (r.errors ?? []).forEach((e) => toast(`${e.file}: ${e.error}`, { error: true }));
    if (r.saved?.length) toast(`${what} ${r.saved.length} tài liệu${r.job ? ", đang cập nhật index" : ""}`);
    follow(r.job);
    load();
  }

  async function onFiles(files: File[]) {
    if (busy) return;
    setBusy(true); setProgress(0);
    setRows(files.map((f) => ({ name: f.name, bytes: f.size, state: "running" })));
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("folder", folder);
    form.append("overwrite", String(overwrite));
    try {
      const r = await upload(form, setProgress);
      setRows(files.map((f) => {
        const err = r.errors?.find((e) => e.file === f.name);
        if (err) return { name: f.name, bytes: f.size, state: "fail", note: err.error };
        const ok = r.saved?.find((s) => s.source.split("/").pop()!.replace(/\.md$/, "") === f.name.replace(/\.[^.]+$/, "")) ?? r.saved?.[0];
        return { name: f.name, bytes: f.size, state: "done", note: `${size(f.size)} · lưu vào data/${ok?.source ?? ""}${ok?.converted ? " (đã chuyển sang Markdown)" : ""}` };
      }));
      after({ ...r, errors: [] }, "Đã thêm");
      (r.errors ?? []).forEach((e) => toast(`${e.file}: ${e.error}`, { error: true }));
    } catch (e) {
      setRows(files.map((f) => ({ name: f.name, bytes: f.size, state: "fail", note: String((e as Error).message) })));
      toast("Không tải lên được: " + (e as Error).message, { error: true });
    } finally { setBusy(false); }
  }

  async function fromUrl() {
    if (!url.trim() || busy) return;
    setBusy(true);
    try { after(await postJSON<ChangeResult>("/api/data/url", { url: url.trim(), folder, overwrite }), "Đã tải"); setUrl(""); }
    catch (e) { toast(detail(String((e as Error).message).replace(/^\d+ [^:]*: /, "")), { error: true }); }
    finally { setBusy(false); }
  }

  function remove(f: FileRow) {
    confirm({
      title: `Bỏ ${f.file}?`, confirm: "Chuyển vào thùng rác",
      body: `File data/${f.source} được chuyển vào thùng rác, chưa xoá hẳn. Bạn lấy lại được ở mục Thùng rác cuối trang. Index được cập nhật ngay sau đó.`,
      run: async () => {
        try {
          const r = await send<{ removed: { trash: string }; job: Job | null }>("DELETE", `/api/data/documents?source=${encodeURIComponent(f.source)}`);
          toast(`Đã chuyển vào ${r.removed.trash}`);
          if (open === f.source) { setOpen(null); setChunks(null); setDirty(false); }
          follow(r.job); load(); setTrashKey((k) => k + 1);
        } catch (e) { toast((e as Error).message, { error: true }); }
      },
    });
  }

  async function reindex(mode: Mode = "update") {
    try { follow((await send<{ job: Job }>("POST", "/api/data/reindex", { mode })).job); load(); }
    catch (e) { toast((e as Error).message, { error: true }); }
  }

  function rebuild(mode: Exclude<Mode, "update">) {
    confirm(mode === "rebuild" ? {
      title: "Build lại collection?", confirm: "Build lại",
      body: "App xoá collection của bộ chunk hiện tại trong Qdrant rồi ghi lại từ cache embedding. Không phải chạy embedding model nên khá nhanh. Dùng khi collection bị lỗi hoặc bị sửa tay trên dashboard.",
      run: () => reindex("rebuild"),
    } : {
      title: "Embed lại toàn bộ?", confirm: "Embed lại",
      body: "App bỏ vector đã lưu của mọi chunk hiện tại, cho embedding model đọc lại từ đầu, rồi build lại collection. Mất vài phút. Dùng khi đổi phiên bản model, hoặc nghi vector trong cache bị hỏng.",
      run: () => reindex("reembed"),
    });
  }

  function dropCollection(c: Collection) {
    confirm({
      title: "Xoá collection này?", confirm: "Xoá collection",
      body: `${c.name} (${c.kind}, ${c.points ?? "?"} vector) không phải collection agent đang dùng. Cache embedding được giữ, nên khi một bài học cần lại bộ chunk này, app ghi lại nó từ cache mà không phải embed lại.`,
      run: async () => {
        try { const r = await send<{ qdrant: Qdrant }>("DELETE", `/api/data/qdrant/collections/${encodeURIComponent(c.name)}?where=${c.where}`); setData((d) => (d ? { ...d, qdrant: r.qdrant } : d)); toast(`Đã xoá ${c.name}`); }
        catch (e) { toast((e as Error).message, { error: true }); }
      },
    });
  }

  async function createDoc() {
    if (!newName.trim() || !newText.trim() || busy) return;
    setBusy(true);
    try {
      const r = await postJSON<ChangeResult>("/api/data/document", { name: newName.trim(), folder, text: newText, overwrite });
      after(r, "Đã tạo"); setNewName(""); setNewText("");
      if (r.saved?.[0]) { setOpen(r.saved[0].source); setTab("chunks"); }
    } catch (e) { toast(detail(String((e as Error).message).replace(/^\d+ [^:]*: /, "")), { error: true }); }
    finally { setBusy(false); }
  }

  function openDoc(source: string) {
    if (source === open) return;
    if (dirty && !window.confirm("Nội dung đang sửa chưa được lưu. Bỏ thay đổi và mở tài liệu khác?")) return;
    setDirty(false); setOpen(source);
  }

  function saved(r: EditResult) {
    follow(r.job as Job | null); load(); setTrashKey((k) => k + 1);
    if (r.saved.moved) { setOpen(r.saved.source); }
    else if (open) { setChunks(null); getJSON<{ chunks: Chunk[] }>(`/api/kb/chunks?source=${encodeURIComponent(open)}`).then((d) => setChunks(d.chunks)).catch(() => setChunks([])); }
    loadCounts();
  }

  async function verify() {
    const g = data?.golden;
    if (g?.state === "outdated" && !window.confirm("Golden set vẫn còn câu trỏ tới tài liệu đã xoá hoặc evidence không còn. Đánh dấu đã cập nhật sẽ không sửa các câu đó, chúng vẫn bị báo lỗi thời. Tiếp tục?")) return;
    try {
      const r = await postJSON<{ verified_at: string; status: GoldenStatus }>("/api/golden/verify", {});
      setGoldenStatus(r.status); setData((d) => (d ? { ...d, golden: r.status } : d));
      toast("Đã ghi nhận golden set khớp với tài liệu hiện tại");
    } catch (e) { toast(String(e), { error: true }); }
  }

  useEffect(() => {
    if (!open) return;
    let current = true;
    setChunks(null);
    getJSON<{ chunks: Chunk[] }>(`/api/kb/chunks?source=${encodeURIComponent(open)}`).then((d) => current && setChunks(d.chunks)).catch(() => current && setChunks([]));
    return () => { current = false; };
  }, [open]);

  const graphOf = useMemo(() => new Map((graph?.documents ?? []).map((d) => [d.source, d])), [graph]);
  const groups = useMemo(() => {
    const out = new Map<string, FileRow[]>();
    (data?.files ?? []).filter((f) => !filter || f.source.toLowerCase().includes(filter.toLowerCase()))
      .filter((f) => !graphFilter || (f.loaded && (graphOf.get(f.source)?.state ?? "none") === graphFilter))
      .forEach((f) => out.set(f.folder, [...(out.get(f.folder) ?? []), f]));
    return [...out.entries()];
  }, [data, filter, graphFilter, graphOf]);

  if (error) return <div className="page"><p className="eval-error">{error}</p></div>;
  if (!data) return <div className="page muted">Đang tải...</div>;

  const q = data.qdrant, g = data.golden;
  const idx: readonly string[] = job?.status === "failed" ? ["bad", "Lỗi", "Lần cập nhật index vừa rồi bị lỗi (xem log). Agent vẫn dùng bản cũ cho tới khi cập nhật được."]
    : INDEX[job?.status === "running" ? "building" : data.index.state];
  const loaded = data.files.filter((f) => f.loaded);
  const totalChunks = Object.values(counts).reduce((a, b) => a + b, 0);
  const qOk = q.mode === "server" && (q.active?.on_server ?? true);
  const indexBusy = job?.status === "running";
  const graphBusy = graphJob?.status === "running";
  const editBlock = indexBusy ? "Đang cập nhật index, chờ xong rồi lưu." : undefined;

  const uploadPanel = (
    <Dropzone title={<>Kéo file vào đây hoặc <em>chọn file</em></>} hint={`${data.upload_types.join(", ")} · tối đa ${data.max_mb} MB mỗi file · PDF và Word được chuyển sang Markdown`}
      accept={data.upload_types.join(",")} disabled={busy} rows={rows} progress={progress} onFiles={onFiles} />
  );
  const urlPanel = (
    <form className="data-url" onSubmit={(e) => { e.preventDefault(); fromUrl(); }}>
      <input className="select" type="url" required value={url} placeholder="https://... (trang web, file .pdf, .md hoặc .txt)" onChange={(e) => setUrl(e.target.value)} aria-label="URL tài liệu" />
      <button className="btn" type="submit" disabled={busy || !url.trim()}>Tải từ URL</button>
    </form>
  );
  const writePanel = (
    <form className="data-write" onSubmit={(e) => { e.preventDefault(); createDoc(); }}>
      <input className="select" value={newName} placeholder="Tên file, ví dụ ghi-chu-bayes.md (không có đuôi thì thành .md)" onChange={(e) => setNewName(e.target.value)} aria-label="Tên tài liệu mới" />
      <textarea className="doc-text small" value={newText} placeholder={"# Tiêu đề\n\nNội dung viết bằng Markdown. Các tiêu đề # và ## thành mục khi chia chunk."} onChange={(e) => setNewText(e.target.value)} aria-label="Nội dung tài liệu mới" />
      <div className="doc-foot"><span className="muted">{newText.length ? `${newText.length.toLocaleString("vi-VN")} ký tự` : ""}</span><span className="grow" />
        <button className="btn" type="submit" disabled={busy || !newName.trim() || !newText.trim()}>Tạo tài liệu</button></div>
    </form>
  );

  const docs = graph?.documents ?? [];
  const gFull = docs.filter((d) => d.state === "full").length, gPartial = docs.filter((d) => d.state === "partial").length;
  const gState: GraphState = !graph || !graph.extracted ? "none" : graph.extracted === graph.chunks ? "full" : "partial";
  const appCollections = q.collections.filter((c) => !c.name.startsWith("emb_"));
  const caches = q.collections.filter((c) => c.name.startsWith("emb_"));
  const graphLabel = graphBusy ? (graphJob?.label === "build graph" ? "Đang build" : "Đang trích xuất") : gState === "full" ? "Đầy đủ" : gState === "partial" ? "Một phần" : "Chưa có";
  const graphTone = graphBusy ? "warn" : GRAPH_PILL[gState];
  const shownGraphDocs = docs.filter((d) => !graphFilter || d.state === graphFilter);
  const trashIcon = <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5" /></svg>;
  const dot = (tone: string) => <i className={"dt-dot " + tone} aria-hidden="true" />;

  // --- Tab 1: documents ---------------------------------------------------------------------
  const docsSection = (
    <div className="dt-section">
      <div className="card dt-toolbar">
        <input className="select dt-search" value={filter} placeholder="Lọc theo tên tài liệu..." onChange={(e) => setFilter(e.target.value)} aria-label="Lọc tài liệu" />
        <select className="select" value={graphFilter} onChange={(e) => setGraphFilter(e.target.value as "" | GraphState)} aria-label="Lọc theo graph">
          <option value="">Mọi trạng thái graph</option>
          <option value="full">Đã vào graph</option>
          <option value="partial">Vào graph một phần</option>
          <option value="none">Chưa có graph</option>
        </select>
        <span className="grow" />
        <span className="muted dt-count">{loaded.length} tài liệu · {totalChunks || "–"} chunk</span>
        <button className="btn" type="button" aria-expanded={adding} onClick={() => setAdding((a) => !a)}>{adding ? "Đóng" : "+ Thêm tài liệu"}</button>
      </div>

      {adding ? (
        <section className="card info-card dt-add">
          <div className="data-opts">
            <label>Lưu vào thư mục trong data/
              <input className="select" list="data-folders" value={folder} placeholder="(gốc data/) hoặc tên thư mục mới" onChange={(e) => setFolder(e.target.value)} />
              <datalist id="data-folders">{data.folders.map((f) => <option key={f} value={f} />)}</datalist>
            </label>
            <label className="data-check"><input type="checkbox" checked={overwrite} onChange={(e) => setOverwrite(e.target.checked)} /> Ghi đè file trùng tên</label>
          </div>
          <Tabs label="Cách thêm tài liệu" tabs={[
            { id: "file", label: "Tải file lên", content: uploadPanel },
            { id: "url", label: "Từ URL", content: urlPanel },
            { id: "write", label: "Viết mới", content: writePanel },
          ]} />
        </section>
      ) : null}

      <div className="kb">
        <div className="card kb-list data-list">
          {groups.length === 0 ? <p className="muted">Không có tài liệu nào khớp bộ lọc.</p> : null}
          {groups.map(([dir, files]) => (
            <div key={dir}><h4>{dir || "data/"}</h4>
              {files.map((f) => (
                <div key={f.source} className="data-row">
                  <button type="button" aria-pressed={open === f.source} onClick={() => openDoc(f.source)}
                    title={f.loaded ? f.source : "Thư mục bắt đầu bằng _ chỉ được nạp khi .env có RAG_INCLUDE_TEST_DATA=1. Bạn vẫn mở và sửa được nội dung."}>
                    <span>{f.file}</span>
                    <small>{f.loaded ? `${counts[f.source] ?? "–"} chunk · ${size(f.bytes)}` : "không nạp"}</small>
                    {f.loaded && graphOf.get(f.source) ? (() => {
                      const gd = graphOf.get(f.source)!;
                      return <small className={"data-graph " + gd.state} title={`${GRAPH_LABEL[gd.state]}: ${gd.extracted}/${gd.chunks} chunk, ${gd.entities} entity`}>
                        <span className="dot" aria-hidden="true" />graph {gd.extracted}/{gd.chunks}</small>;
                    })() : null}
                  </button>
                  <button type="button" className="data-del" aria-label={`Bỏ ${f.file}`} title="Chuyển vào thùng rác" onClick={() => remove(f)}>{trashIcon}</button>
                </div>
              ))}
            </div>
          ))}
        </div>
        <div className="card kb-chunks">
          {!open ? (
            <div className="dt-empty">
              <b>Chọn một tài liệu ở cột bên trái</b>
              <p className="muted">Tab Chunk cho thấy tài liệu được cắt ra sao, đúng như agent nhìn thấy khi tìm. Tab Nội dung để sửa text, đổi tên hoặc chuyển thư mục.</p>
            </div>
          ) : (<>
            <div className="data-doc-head">
              <span className="dt-doc-name"><b>{open.split("/").pop()}</b><small className="muted mono">data/{open.split("/").slice(0, -1).join("/")}</small></span>
              {graphOf.get(open) ? (() => {
                const gd = graphOf.get(open)!;
                return (<>
                  <span className={"pill " + GRAPH_PILL[gd.state]} title={`${gd.extracted}/${gd.chunks} chunk đã vào graph, ${gd.entities} entity`}>graph {gd.extracted}/{gd.chunks}</span>
                  {gd.state !== "full" ? <button className="btn ghost sm" type="button" disabled={graphBusy || indexBusy} onClick={() => extractGraph([open])}>Trích xuất graph</button> : null}
                </>);
              })() : null}
              <button className="btn ghost sm" type="button" onClick={() => { const f = data.files.find((x) => x.source === open); if (f) remove(f); }}>Xoá</button>
            </div>
            <Tabs label="Xem tài liệu" value={tab} onChange={(id) => setTab(id as "chunks" | "text")} tabs={[
              { id: "chunks", label: "Chunk", content: (
                chunks === null ? <p className="muted">Đang chia chunk...</p>
                  : chunks.length === 0 ? <p className="muted">Tài liệu này chưa có chunk (chưa nạp, hoặc index chưa cập nhật). Cập nhật index ở tab Vector DB rồi xem lại.</p>
                  : <div className="data-chunks">{chunks.map((c) => (
                    <article key={c.n}><header><b>#{c.n}</b> <span className="muted">{c.section || "(không có mục)"}</span> <span className="muted">· {c.chars} ký tự</span></header><p>{c.text}</p></article>
                  ))}</div>
              ) },
              { id: "text", label: dirty ? "Nội dung •" : "Nội dung", content: tab === "text" || dirty
                ? <DocEditor key={open} source={open} onDirty={setDirty} onSaved={saved} disabled={editBlock} />
                : null },
            ]} />
          </>)}
        </div>
      </div>
    </div>
  );

  // --- Tab 2: vector DB ---------------------------------------------------------------------
  const vectorSection = (
    <div className="dt-section">
      <div className="dt-grid">
        <article className="card info-card">
          <header><b>Index</b><span className={"pill " + idx[0]}>{idx[1]}</span></header>
          <p>{idx[2]}</p>
          {data.index.state === "stale" ? <p className="muted">{[["mới", data.index.added], ["đã sửa", data.index.changed], ["đã bỏ", data.index.removed]].filter(([, l]) => (l as string[])?.length).map(([k, l]) => `${(l as string[]).length} ${k}`).join(" · ")}</p> : null}
          <dl className="dt-facts">
            <div><dt>Tài liệu</dt><dd>{loaded.length}</dd></div>
            <div><dt>Chunk</dt><dd>{totalChunks || "–"}</dd></div>
          </dl>
          {job ? <pre className="data-log">{job.log.slice(-5).join("\n") || "..."}</pre> : null}
          <div className="data-acts">
            <button className="btn" type="button" disabled={indexBusy} onClick={() => reindex()}>{indexBusy ? "Đang build..." : "Cập nhật index"}</button>
            <button className="btn ghost" type="button" disabled={indexBusy} onClick={() => rebuild("rebuild")} title="Xoá collection hiện tại, ghi lại từ cache embedding. Nhanh.">Build lại collection</button>
            <button className="btn ghost" type="button" disabled={indexBusy} onClick={() => rebuild("reembed")} title="Chạy embedding model lại cho mọi chunk. Vài phút.">Embed lại toàn bộ</button>
          </div>
          <p className="muted dt-hint">Cập nhật index chỉ embed chunk mới. Build lại collection ghi lại từ cache, khá nhanh. Embed lại toàn bộ cho model đọc lại mọi chunk, mất vài phút.</p>
        </article>

        <article className="card info-card">
          <header><b>Qdrant</b><span className={"pill " + (qOk ? "ok" : "warn")}>{q.mode === "server" ? "server" : q.mode === "local" ? "local mode" : "lỗi"}</span></header>
          <p className="mono">{q.url}</p>
          {q.mode === "server" ? (
            <p>{q.active?.on_server
              ? <>Collection đang dùng: <a className="mono" href={q.active.link!} target="_blank" rel="noreferrer">{q.active.collection}</a></>
              : q.active ? <>Collection đang dùng (<span className="mono">{q.active.collection}</span>) không có trên server: {q.active.fallback ?? "server không tạo được collection mới (thư mục storage của container có thể đã hỏng), nên app lưu nó ở local mode"} ({q.local_dir}/). Dashboard không xem được collection này.</>
              : "Server đang chạy."}</p>
          ) : <p>Không thấy server, app lưu vector trong thư mục <span className="mono">{q.local_dir ?? "qdrant_local"}/</span>. Local mode không có dashboard. Chạy <span className="mono">docker start qdrant</span> rồi khởi động lại app.</p>}
          {q.error || q.errors?.length ? <p className="eval-error">{q.error ?? q.errors!.join("; ")}</p> : null}
          <div className="data-acts">
            <a className={"btn" + (q.mode === "server" ? "" : " ghost")} href={q.dashboard} target="_blank" rel="noreferrer">Mở Qdrant dashboard ↗</a>
          </div>
        </article>
      </div>

      <article className="card info-card">
        <header><b>Collection</b><span className="pill">{appCollections.length} bộ chunk</span><span className="pill">{caches.length} cache embedding</span></header>
        <p className="muted">Bộ chunk khác bộ agent đang dùng thường do các bài học tạo (kích thước chunk khác). Xoá đi thì lần sau app ghi lại nó từ cache embedding, không phải embed lại.</p>
        <div className="eval-table-wrap">
          <table className="eval-table dt-table">
            <thead><tr><th>Tên</th><th>Loại</th><th>Vector</th><th>Nơi lưu</th><th aria-label="Thao tác" /></tr></thead>
            <tbody>
              {[...appCollections, ...caches].map((c) => (
                <tr key={c.where + c.name} className={c.active ? "on" : ""}>
                  <td className="mono">{c.link ? <a href={c.link} target="_blank" rel="noreferrer">{c.name}</a> : c.name}</td>
                  <td>{c.kind}</td>
                  <td>{c.points?.toLocaleString("vi-VN") ?? "?"}</td>
                  <td>{c.where === "local" ? "local" : "server"}</td>
                  <td>{c.active ? <span className="pill ok">đang dùng</span> : c.name.startsWith("emb_") ? <span className="muted">giữ lại</span>
                    : <button type="button" className="data-del" aria-label={`Xoá ${c.name}`} title="Xoá collection này" onClick={() => dropCollection(c)}>{trashIcon}</button>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>
    </div>
  );

  // --- Tab 3: graph -------------------------------------------------------------------------
  const graphSection = (
    <div className="dt-section">
      <div className="dt-grid">
        <article className="card info-card">
          <header><b>Trích xuất entity</b><span className={"pill " + graphTone}>{graphLabel}</span></header>
          <p><b>{graph?.extracted ?? "–"}/{graph?.chunks ?? "–"}</b> chunk đã được LLM đọc · {gFull} tài liệu đầy đủ, {gPartial} một phần, {docs.length - gFull - gPartial} chưa có.</p>
          <div className="dt-bar" aria-hidden="true"><i style={{ width: graph && graph.chunks ? `${(100 * graph.extracted) / graph.chunks}%` : "0%" }} /></div>
          <p className="muted dt-hint">Mỗi chunk tốn một lần gọi {graph?.model ?? "LLM"} (khoảng 11 giây), làm một lần rồi lưu cache. Graph search ở màn Hỏi đáp chỉ tìm tới được các chunk đã vào graph.</p>
          {graphJob ? <pre className="data-log">{graphJob.log.slice(-4).join("\n") || "..."}</pre> : null}
          <div className="data-acts">
            {graphBusy
              ? <button className="btn ghost" type="button" disabled={!!(graphJob as Job & { stop?: boolean })?.stop || graphJob?.label === "build graph"} onClick={stopGraph}>Dừng</button>
              : <button className="btn" type="button" disabled={!graph || graph.extracted === graph.chunks || indexBusy} onClick={() => extractGraph(null)}>Trích xuất phần còn thiếu</button>}
          </div>
        </article>

        <article className="card info-card">
          <header><b>Graph</b>{graph?.built ? <span className="pill ok">đã build</span> : <span className="pill">chưa build</span>}</header>
          {graph?.built ? (<>
            <dl className="dt-facts">
              <div><dt>Entity</dt><dd>{graph.built.nodes.toLocaleString("vi-VN")}</dd></div>
              <div><dt>Quan hệ</dt><dd>{graph.built.edges.toLocaleString("vi-VN")}</dd></div>
              <div><dt>Cụm</dt><dd>{graph.built.components}</dd></div>
              <div><dt>Cụm lớn nhất</dt><dd>{graph.built.largest_component}</dd></div>
            </dl>
            <p className="data-chips">{graph.built.top_degree.slice(0, 10).map(([name, d]) => <span key={name} className="pill" title={`${d} quan hệ`}>{name}</span>)}</p>
            <p className="muted dt-hint">Build lúc {when(graph.built.built_at)}{graph.built.export ? <> · lưu ra <span className="mono">{graph.built.export}</span> (mở được bằng Gephi)</> : null}</p>
          </>) : <p className="muted">Build graph dựng graph từ cache trích xuất (networkx), không gọi LLM, rồi cho xem số entity, số quan hệ và các entity nối nhiều nhất. Màn Hỏi đáp cũng tự build ở câu hỏi đầu tiên bật Graph search.</p>}
          <div className="data-acts">
            <button className="btn ghost" type="button" disabled={graphBusy || !graph || !graph.extracted || indexBusy} onClick={buildGraph}>Build graph</button>
          </div>
        </article>
      </div>

      <article className="card info-card">
        <header><b>Theo tài liệu</b><span className="grow" />
          <select className="select" value={graphFilter} onChange={(e) => setGraphFilter(e.target.value as "" | GraphState)} aria-label="Lọc theo graph">
            <option value="">Mọi tài liệu</option><option value="full">Đã vào graph</option><option value="partial">Một phần</option><option value="none">Chưa có graph</option>
          </select>
        </header>
        <div className="eval-table-wrap">
          <table className="eval-table dt-table">
            <thead><tr><th>Tài liệu</th><th>Trạng thái</th><th>Chunk đã đọc</th><th>Entity</th><th aria-label="Thao tác" /></tr></thead>
            <tbody>
              {shownGraphDocs.map((d) => (
                <tr key={d.source}>
                  <td className="mono dt-src" title={d.source}>{d.source.split("/").slice(-2).join("/")}</td>
                  <td><span className={"pill " + GRAPH_PILL[d.state]}>{GRAPH_LABEL[d.state]}</span></td>
                  <td><span className="dt-mini"><i style={{ width: `${d.chunks ? (100 * d.extracted) / d.chunks : 0}%` }} /></span> {d.extracted}/{d.chunks}</td>
                  <td>{d.entities}</td>
                  <td>{d.state !== "full" ? <button className="btn ghost sm" type="button" disabled={graphBusy || indexBusy} onClick={() => extractGraph([d.source])}>Trích xuất</button> : null}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </article>
    </div>
  );

  return (
    <div className="page info data">
      {dialog}
      {g.state !== "ok" ? (
        <InlineAlert tone={g.state === "outdated" ? "danger" : "warn"}
          title={g.state === "outdated" ? "Golden set đã lỗi thời, cần cập nhật trước khi đo" : g.changes.no_snapshot ? "Golden set chưa được kiểm tra với tài liệu hiện tại" : "Tài liệu đã đổi từ lần kiểm tra golden set gần nhất"}
          details={g.sets.filter((s) => s.state !== "ok").map((s) => `${s.file}: ${s.reasons.join("; ")}\n  ${goldenDetails(s, g.changes).split("\n").join("\n  ")}`).join("\n\n")}
          actions={<>
            <Link className="u072-more" to="/golden">Sửa ở màn Golden set →</Link>
            <button className="u072-more" type="button" onClick={verify}>Đánh dấu đã cập nhật</button>
          </>}>
          {g.state === "outdated"
            ? "Sửa các câu bị báo ở màn Golden set, rồi bấm \"Đánh dấu đã cập nhật\". Màn Đánh giá sẽ cảnh báo cho tới khi xong."
            : "Xem tài liệu mới hoặc đã sửa có cần thêm câu hỏi không. Xong thì bấm \"Đánh dấu đã cập nhật\"."}
        </InlineAlert>
      ) : null}

      <Tabs label="Các phần của màn Dữ liệu" value={section} onChange={(id) => setParams(id === "docs" ? {} : { tab: id }, { replace: true })} tabs={[
        { id: "docs", label: <span className="dt-tab">Tài liệu <small>{loaded.length}</small></span>, content: docsSection },
        { id: "vector", label: <span className="dt-tab">Vector DB {dot(indexBusy ? "warn" : idx[0])}</span>, content: vectorSection },
        { id: "graph", label: <span className="dt-tab">Graph {dot(graphTone)}</span>, content: graphSection },
        { id: "trash", label: <span className="dt-tab">Thùng rác {trashCount ? <small>{trashCount}</small> : null}</span>,
          content: <TrashCard refresh={trashKey} confirm={confirm} onCount={setTrashCount} onRestored={(j) => { follow(j as Job | null); load(); loadCounts(); }} /> },
      ]} />
    </div>
  );
}
