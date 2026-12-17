// Lucian UX/UI Prompt #032 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#032
// Drag-and-drop upload, ported to React. MiniRag: the rows are real files. onFiles uploads them and
// reports one progress number for the batch (they go in one request), then each row's own result.
import { useRef, useState } from "react";
import "./lucian-032.css";

export type UploadRow = { name: string; bytes: number; state: "running" | "done" | "fail"; note?: string };

const TYPE: Record<string, string> = { pdf: "#E5484D", docx: "#3D8BFF", html: "#22A06B", htm: "#22A06B", md: "#8B6CFF", txt: "#8E8A97" };
const size = (b: number) => (b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB");

export function Dropzone({ title, hint, accept, disabled, rows, progress, onFiles }: {
  title: React.ReactNode; hint: string; accept: string; disabled?: boolean;
  rows: UploadRow[]; progress: number; onFiles: (files: File[]) => void;
}) {
  const pick = useRef<HTMLInputElement>(null);
  const depth = useRef(0);
  const [over, setOver] = useState(false);
  const take = (list: FileList | null) => { if (list && list.length && !disabled) onFiles(Array.from(list)); };

  return (
    <div className={"ux u032" + (over ? " is-over" : "")}>
      <button className="u032-zone" type="button" disabled={disabled} onClick={() => pick.current?.click()}
        onDragEnter={(e) => { e.preventDefault(); depth.current++; if (!disabled) setOver(true); }}
        onDragOver={(e) => e.preventDefault()}
        onDragLeave={() => { if (--depth.current <= 0) { depth.current = 0; setOver(false); } }}
        onDrop={(e) => { e.preventDefault(); depth.current = 0; setOver(false); take(e.dataTransfer.files); }}>
        <svg className="u032-dash" aria-hidden="true"><rect width="100%" height="100%" rx="25" /></svg>
        <span className="u032-orb" aria-hidden="true"><svg viewBox="0 0 28 28"><path d="M8.5 20.5H7a5 5 0 0 1-.6-10 7 7 0 0 1 13.4-1.6A5.5 5.5 0 0 1 21 20.5h-1.5M14 13v10M10.5 16.5L14 13l3.5 3.5" /></svg></span>
        <b>{title}</b>
        <small>{hint}</small>
      </button>
      <input ref={pick} className="u032-file" type="file" multiple accept={accept} tabIndex={-1} aria-hidden="true"
        onChange={(e) => { take(e.target.files); e.target.value = ""; }} />
      <ul className="u032-list" aria-live="polite">
        {rows.map((r, i) => {
          const ext = (r.name.split(".").pop() || "").toLowerCase();
          const p = r.state === "running" ? progress : 1;
          return (
            <li key={r.name + i} className={"u032-row" + (r.state === "running" ? "" : " " + r.state)} style={{ ["--p" as string]: p.toFixed(3) }}>
              <span className="u032-ic" style={{ ["--c" as string]: TYPE[ext] || "#8E8A97" }} aria-hidden="true">{ext.slice(0, 4).toUpperCase() || "FILE"}</span>
              <span className="u032-meta"><b>{r.name}</b>
                <small>{r.state === "running" ? `${size(r.bytes * p)} / ${size(r.bytes)} · ${Math.round(p * 100)}%` : r.note ?? size(r.bytes)}</small>
              </span>
              <span className="u032-st">
                {r.state === "running" ? <span className="u032-spin" aria-hidden="true" />
                  : r.state === "done" ? <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3.5 8.4l3 3 6-6.4" /></svg>
                  : <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 4.5v4M8 11.2h.01" /></svg>}
              </span>
              <span className="u032-bar" aria-hidden="true" />
            </li>
          );
        })}
      </ul>
    </div>
  );
}
