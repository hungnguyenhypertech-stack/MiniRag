// Background eval jobs, kept outside the Đánh giá screen: leaving the screen and coming back keeps
// the job, its log and its finish toast. On first use it asks the API which job is still running
// (after a reload). One job at a time; the API refuses a second one too.
import { useSyncExternalStore } from "react";
import { getJSON, postJSON } from "../lib/api";
import { toast } from "../lucian/Toasts";

export type Job = { job_id: string; kind: string; label: string; status: string; progress: [number, number] | null;
  eval_run_id: string | null; log: string[]; elapsed_s: number };
export type JobKind = "retrieval" | "agentic" | "multiturn";

let job: Job | null = null;
let timer = 0;
let starting = false;
let restored = false;
const listeners = new Set<() => void>();
const doneListeners = new Set<() => void>();
const emit = () => listeners.forEach((l) => l());

export const useJob = () => useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, () => job);
export const onJobDone = (fn: () => void) => { doneListeners.add(fn); return () => { doneListeners.delete(fn); }; };

function poll() {
  clearInterval(timer);
  timer = window.setInterval(async () => {
    if (!job) { clearInterval(timer); return; }
    try {
      const res = await fetch(`/api/jobs/${job.job_id}`);
      if (res.status === 404) {  // the API restarted and forgot the job; its result may still be saved
        job = { ...job, status: "lost" };
        clearInterval(timer); emit();
        toast("API đã khởi động lại nên không theo dõi được eval này nữa. Kết quả (nếu xong) vẫn có trong bảng.", { error: true });
        doneListeners.forEach((f) => f());
        return;
      }
      job = await res.json();
      emit();
      if (job && job.status !== "running") {
        clearInterval(timer);
        toast(job.status === "done" ? "Eval đã xong và có trong bảng" : "Eval bị lỗi, xem log bên dưới", { error: job.status !== "done" });
        doneListeners.forEach((f) => f());
      }
    } catch { /* the API is down for a moment: try again on the next tick */ }
  }, 3000);
}

/** After a reload: pick up a job that is still running on the API. */
export async function restore() {
  if (restored) return;
  restored = true;
  try {
    const d = await getJSON<{ jobs: Job[] }>("/api/jobs");
    // Index and graph jobs belong to Dữ liệu, question generation to Golden set.
    const running = d.jobs.find((j) => j.status === "running" && (j.kind === "eval" || j.kind === "multiturn"));
    if (running) { job = running; emit(); poll(); }
  } catch { /* the API is not up yet */ }
}

export async function startJob(kind: JobKind) {
  if (starting || job?.status === "running") return;
  starting = true;
  try {
    job = kind === "multiturn"
      ? await postJSON<Job>("/api/eval/multiturn", {})
      : await postJSON<Job>("/api/eval/runs", { mode: kind, label: kind === "retrieval" ? "app-retrieval" : "app-agent" });
    emit();
    poll();
    toast(kind === "retrieval" ? "Đã bắt đầu eval retrieval (khoảng 1 phút)" : kind === "multiturn" ? "Đã bắt đầu eval câu hỏi nối tiếp (8 câu)" : "Đã bắt đầu eval agent (khá lâu với model chạy local)");
  } catch (e) {
    toast(String(e).includes("409") ? "Đang có một eval khác chạy. Chờ nó xong rồi chạy tiếp." : "Không bắt đầu được eval: " + String(e), { error: true });
  } finally {
    starting = false;
  }
}
