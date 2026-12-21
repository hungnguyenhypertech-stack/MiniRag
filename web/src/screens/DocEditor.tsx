// Dữ liệu > one document > "Nội dung": the raw text of the file, edited in place. Saving can also
// rename or move the file (change its path). The old version goes to var/trash/, so a save can be
// undone from the trash list. The API refuses a save when the file changed on disk after it was opened.
import { useEffect, useState } from "react";
import { toast } from "../lucian/Toasts";

type Doc = { source: string; text: string; type: string; bytes: number; sha1: string; modified: string };
export type EditResult = { saved: { source: string; old_source: string; changed: boolean; moved: boolean; backup: string | null }; job: { job_id: string } | null };

export async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, { method, headers: body ? { "content-type": "application/json" } : {}, body: body ? JSON.stringify(body) : undefined });
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try { const d = JSON.parse(text).detail; msg = typeof d === "string" ? d : JSON.stringify(d); } catch { /* not JSON */ }
    throw new Error(msg || `${res.status}`);
  }
  return res.json();
}

export function DocEditor({ source, onDirty, onSaved, disabled }: {
  source: string; onDirty: (dirty: boolean) => void; onSaved: (r: EditResult) => void; disabled?: string;
}) {
  const [doc, setDoc] = useState<Doc | null>(null);
  const [text, setText] = useState("");
  const [path, setPath] = useState(source);
  const [error, setError] = useState("");
  const [saving, setSaving] = useState(false);

  const load = () => {
    setDoc(null); setError("");
    call<Doc>("GET", `/api/data/document?source=${encodeURIComponent(source)}`)
      .then((d) => { setDoc(d); setText(d.text); setPath(d.source); })
      .catch((e) => setError((e as Error).message));
  };
  useEffect(load, [source]);

  const dirty = !!doc && (text !== doc.text || path.trim() !== doc.source);
  useEffect(() => { onDirty(dirty); }, [dirty]);
  useEffect(() => () => onDirty(false), []);

  async function save() {
    if (!doc || !dirty || saving) return;
    setSaving(true);
    try {
      const r = await call<EditResult>("PUT", "/api/data/document", { source: doc.source, text, new_source: path.trim(), sha1: doc.sha1 });
      toast(r.saved.moved ? `Đã lưu và chuyển sang data/${r.saved.source}` : "Đã lưu" + (r.saved.backup ? ", bản cũ nằm trong thùng rác" : ""));
      onDirty(false);
      onSaved(r);
      if (!r.saved.moved) load();
    } catch (e) { toast((e as Error).message, { error: true }); } finally { setSaving(false); }
  }

  if (error) return <p className="eval-error">{error}</p>;
  if (!doc) return <p className="muted">Đang mở file...</p>;
  const lines = text.split("\n").length;
  return (
    <div className="doc-edit">
      <label className="doc-path">Đường dẫn trong data/
        <input className="select mono" value={path} onChange={(e) => setPath(e.target.value)} spellCheck={false} aria-label="Đường dẫn file" />
      </label>
      {doc.type === "html" || doc.type === "htm"
        ? <p className="muted">File HTML: agent đọc phần chữ sau khi bỏ thẻ, các thẻ h1 đến h3 thành tiêu đề mục. Sửa chữ thì giữ nguyên các thẻ quanh nó.</p>
        : null}
      <textarea className="doc-text" value={text} spellCheck={false} onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if ((e.metaKey || e.ctrlKey) && e.key === "s") { e.preventDefault(); save(); } }} aria-label="Nội dung tài liệu" />
      <div className="doc-foot">
        <span className="muted">{lines} dòng · {text.length.toLocaleString("vi-VN")} ký tự{dirty ? " · chưa lưu" : ""}</span>
        <span className="grow" />
        <button className="btn ghost" type="button" disabled={!dirty || saving} onClick={() => { setText(doc.text); setPath(doc.source); }}>Bỏ thay đổi</button>
        <button className="btn" type="button" disabled={!dirty || saving || !!disabled} title={disabled || "Lưu (⌘S)"} onClick={save}>{saving ? "Đang lưu..." : "Lưu và cập nhật index"}</button>
      </div>
    </div>
  );
}
