// Golden set status, shared by the Dữ liệu screen, the Đánh giá screen and the sidebar badge.
// The API checks every golden set against the documents in data/ (minirag/datastore.py):
//   outdated  a question names a removed document, or its evidence is no longer in the documents
//   review    documents changed since the golden sets were last checked by a person
import { useEffect, useSyncExternalStore } from "react";
import { Link } from "react-router-dom";
import { getJSON } from "../lib/api";
import { InlineAlert } from "../lucian/InlineAlert";

export type GoldenSet = {
  file: string; primary: boolean; items: number; has_sources: boolean; state: "ok" | "review" | "outdated"; reasons: string[];
  missing_source: { id: string; question: string; source: string }[];
  missing_evidence: { id: string; question: string; evidence: string; source: string }[];
  changed_sources: string[]; uncovered_documents: string[]; modified: string;
};
export type GoldenStatus = {
  state: "ok" | "review" | "outdated"; primary: GoldenSet | null; sets: GoldenSet[];
  changes: { added: string[]; changed: string[]; removed: string[]; no_snapshot: boolean };
  verified_at: string | null; documents: number;
};

let status: GoldenStatus | null = null;
let loading = false;
const listeners = new Set<() => void>();

export function setGoldenStatus(s: GoldenStatus) { status = s; listeners.forEach((l) => l()); }

export async function refreshGolden() {
  if (loading) return;
  loading = true;
  try { setGoldenStatus(await getJSON<GoldenStatus>("/api/golden/status")); } catch { /* API not up yet */ } finally { loading = false; }
}

export function useGolden(): GoldenStatus | null {
  const s = useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, () => status);
  useEffect(() => { if (!status) refreshGolden(); }, []);
  return s;
}

export const STATE_LABEL = { ok: "Khớp tài liệu", review: "Cần xem lại", outdated: "Đã lỗi thời" } as const;
export const STATE_PILL = { ok: "ok", review: "warn", outdated: "bad" } as const;

/** The details text of one golden set: which questions and which documents. */
export function goldenDetails(s: GoldenSet, changes?: GoldenStatus["changes"]): string {
  const lines: string[] = [];
  s.missing_source.forEach((m) => lines.push(`${m.id}: tài liệu "${m.source}" không còn trong data/`));
  s.missing_evidence.forEach((m) => lines.push(`${m.id}: không còn thấy evidence "${m.evidence}"${m.source ? ` trong ${m.source}` : ""}`));
  s.changed_sources.forEach((c) => lines.push(`đã sửa: ${c}`));
  if (s.primary && changes) changes.added.filter((a) => s.uncovered_documents.includes(a)).forEach((a) => lines.push(`mới, chưa có câu hỏi: ${a}`));
  return lines.join("\n");
}

/** The warning on a measuring screen. Shows nothing when every golden set matches the documents. */
export function GoldenWarning({ compact = false }: { compact?: boolean }) {
  const g = useGolden();
  if (!g || g.state === "ok") return null;
  const bad = g.sets.filter((s) => s.state !== "ok");
  // The app's own eval runs use the primary set; the other sets belong to the lessons.
  const primaryBad = g.primary?.state === "outdated";
  const lessonsBad = bad.filter((s) => !s.primary && s.state === "outdated").map((s) => s.file);
  const title = primaryBad ? "Golden set đã lỗi thời so với tài liệu"
    : lessonsBad.length ? `Golden set của bài học đã lỗi thời: ${lessonsBad.join(", ")}`
    : "Tài liệu đã đổi từ lần kiểm tra golden set gần nhất";
  const body = primaryBad
    ? `Một số câu của ${g.primary!.file} trỏ tới tài liệu đã xoá hoặc evidence không còn trong tài liệu, nên các câu đó luôn bị chấm sai. Điểm recall, MRR và các số khác của eval run mới vì vậy thấp hơn thực tế, và không so sánh được với các run cũ.`
    : lessonsBad.length
    ? `Eval của app (${g.primary?.file ?? "golden set chính"}) vẫn khớp tài liệu, nhưng các trang đo của app Học RAG dùng những file trên sẽ chấm sai một số câu.`
    : "Có tài liệu mới, đã sửa hoặc đã xoá. Golden set vẫn chấm được, nhưng có thể thiếu câu hỏi cho phần mới. Bạn xem lại rồi bấm \"Đánh dấu đã cập nhật\" ở màn hình Dữ liệu.";
  const details = bad.map((s) => `${s.file} (${STATE_LABEL[s.state]}): ${s.reasons.join("; ")}` + (goldenDetails(s, g.changes) ? "\n  " + goldenDetails(s, g.changes).split("\n").join("\n  ") : "")).join("\n\n");
  return (
    <InlineAlert tone={primaryBad ? "danger" : "warn"} title={title} details={compact ? undefined : details}
      actions={<Link className="u072-more" to="/data">Mở màn hình Dữ liệu →</Link>}>
      {body}
    </InlineAlert>
  );
}
