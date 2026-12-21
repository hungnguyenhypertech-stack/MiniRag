// Dữ liệu > Thùng rác: documents moved out of data/ and old versions kept by an edit (var/trash/).
// "Khôi phục" puts a file back where it was; "Xoá hẳn" and "Dọn sạch" delete for good, after a dialog.
import { useEffect, useState } from "react";
import type { ConfirmRequest } from "../lucian/ConfirmDialog";
import { toast } from "../lucian/Toasts";
import { call } from "./DocEditor";

type Item = { item: string; source: string; kind: "deleted" | "old_version"; at: string | null; bytes: number; exists: boolean };
const size = (b: number) => (b > 1048576 ? (b / 1048576).toFixed(1).replace(".", ",") + " MB" : Math.max(1, Math.round(b / 1024)) + " KB");
const when = (iso: string | null) => (iso ? new Date(iso).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" }) : "–");

export function TrashCard({ refresh, confirm, onRestored, onCount }: {
  refresh: number; confirm: (r: ConfirmRequest) => void; onRestored: (job: unknown) => void; onCount?: (n: number) => void;
}) {
  const [items, setItems] = useState<Item[] | null>(null);
  const [where, setWhere] = useState("var/trash");
  const load = () => call<{ items: Item[]; where: string }>("GET", "/api/data/trash").then((d) => { setItems(d.items); setWhere(d.where); }).catch(() => setItems([]));
  useEffect(() => { load(); }, [refresh]);
  useEffect(() => { if (items) onCount?.(items.length); }, [items]);

  async function restore(i: Item) {
    let overwrite = false;
    if (i.exists) {
      if (!window.confirm(`data/${i.source} đang có file khác. Thay nó bằng bản trong thùng rác?\n\nFile hiện tại sẽ được giữ lại trong thùng rác.`)) return;
      overwrite = true;
    }
    try {
      const r = await call<{ restored: { source: string }; job: unknown }>("POST", "/api/data/trash/restore", { item: i.item, overwrite });
      toast(`Đã khôi phục data/${r.restored.source}, đang cập nhật index`);
      onRestored(r.job); load();
    } catch (e) { toast((e as Error).message, { error: true }); }
  }

  function purge(i: Item | null) {
    confirm(i ? {
      title: "Xoá hẳn file này?", confirm: "Xoá hẳn",
      body: `${i.source} (${i.kind === "old_version" ? "bản cũ trước khi sửa" : "tài liệu đã bỏ"}) sẽ bị xoá khỏi ổ đĩa và không lấy lại được.`,
      run: async () => { try { await call("DELETE", `/api/data/trash?item=${encodeURIComponent(i.item)}`); load(); } catch (e) { toast((e as Error).message, { error: true }); } },
    } : {
      title: "Dọn sạch thùng rác?", confirm: `Xoá hẳn ${items?.length ?? 0} file`,
      body: `Mọi file trong ${where}/ sẽ bị xoá khỏi ổ đĩa và không lấy lại được. Tài liệu đang có trong data/ không bị ảnh hưởng.`,
      run: async () => { try { const r = await call<{ deleted: number }>("DELETE", "/api/data/trash"); toast(`Đã xoá hẳn ${r.deleted} file`); load(); } catch (e) { toast((e as Error).message, { error: true }); } },
    });
  }

  if (!items) return null;
  return (
    <article className="card info-card data-trash">
      <header>
        <b>Thùng rác</b>
        <span className="pill">{items.length} file</span>
        <span className="muted mono">{where}/</span>
      </header>
      {items.length === 0 ? <p className="muted">Trống. Tài liệu bạn xoá và bản cũ trước mỗi lần sửa sẽ nằm ở đây cho tới khi bạn xoá hẳn.</p> : (<>
        <ul>
          {items.map((i) => (
            <li key={i.item}>
              <span className={"pill " + (i.kind === "old_version" ? "" : "warn")}>{i.kind === "old_version" ? "bản cũ" : "đã bỏ"}</span>
              <span className="mono">{i.source}</span>
              <small className="muted">{when(i.at)} · {size(i.bytes)}{i.exists ? " · data/ đang có file cùng tên" : ""}</small>
              <span className="grow" />
              <button className="btn ghost" type="button" onClick={() => restore(i)}>Khôi phục</button>
              <button type="button" className="data-del" aria-label={`Xoá hẳn ${i.source}`} title="Xoá hẳn" onClick={() => purge(i)}>
                <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5" /></svg>
              </button>
            </li>
          ))}
        </ul>
        <div className="data-acts"><button className="btn ghost" type="button" onClick={() => purge(null)}>Dọn sạch thùng rác</button></div>
      </>)}
    </article>
  );
}
