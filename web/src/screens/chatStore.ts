// Chat state that lives outside the Chat page, so switching to another page and back keeps the
// conversation (and a question that is still streaming keeps streaming). The current conversation id
// is kept in localStorage, so a reload brings the conversation back from the run store (/api/conversations).
import { useSyncExternalStore } from "react";
import { getJSON, postJSON, type FinalEvent, type StepEvent } from "../lib/api";
import { postSSE } from "../lib/sse";
import { toast } from "../lucian/Toasts";
import { nextNode } from "./nodes";

export type Turn = {
  id: number;
  question: string;
  profile: string;
  steps: StepEvent[];
  status?: string;
  tokens: string;
  tokenNode?: string;
  final?: FinalEvent;
  error?: string;
  running: boolean;
  startedAt: number;
  runId?: string;
  rating?: number;
  standalone?: string;
};

type State = { turns: Turn[]; conversationId: string | null; profile: string; webSearch: boolean; graphSearch: boolean; loading: boolean };

const CONV_KEY = "minirag-conversation";
const PROFILE_KEY = "minirag-profile";
const WEB_KEY = "minirag-web-search";
const GRAPH_KEY = "minirag-graph-search";
let state: State = {
  turns: [],
  conversationId: localStorage.getItem(CONV_KEY),
  profile: localStorage.getItem(PROFILE_KEY) || "default",
  webSearch: localStorage.getItem(WEB_KEY) === "1",
  graphSearch: localStorage.getItem(GRAPH_KEY) === "1",
  loading: false,
};
const listeners = new Set<() => void>();
const controllers = new Map<number, AbortController>();
let hydrated = false;

function set(next: Partial<State>) {
  state = { ...state, ...next };
  if (state.conversationId) localStorage.setItem(CONV_KEY, state.conversationId);
  else localStorage.removeItem(CONV_KEY);
  localStorage.setItem(PROFILE_KEY, state.profile);
  localStorage.setItem(WEB_KEY, state.webSearch ? "1" : "0");
  localStorage.setItem(GRAPH_KEY, state.graphSearch ? "1" : "0");
  listeners.forEach((l) => l());
}
const update = (id: number, fn: (t: Turn) => Turn) => set({ turns: state.turns.map((t) => (t.id === id ? fn(t) : t)) });

export function useChat() {
  return useSyncExternalStore((l) => { listeners.add(l); return () => listeners.delete(l); }, () => state);
}

type SavedTurn = { run_id: string; created_at: string; question: string; standalone_question: string | null; profile: string | null;
  status: string; error: string | null; steps: StepEvent[]; rating: number | null; final: FinalEvent | null };

export async function load(conversationId: string) {
  controllers.forEach((c) => c.abort());
  set({ loading: true, conversationId });
  try {
    const d = await getJSON<{ turns: SavedTurn[] }>(`/api/conversations/${conversationId}`);
    set({
      loading: false,
      turns: d.turns.map((t, i) => ({
        id: Date.parse(t.created_at) + i, question: t.question, profile: t.profile || "default", steps: t.steps,
        tokens: t.final?.answer ?? "", final: t.final ?? undefined, error: t.status === "ok" ? undefined : t.error ?? "Lỗi",
        running: false, startedAt: Date.parse(t.created_at), runId: t.run_id, rating: t.rating ?? undefined,
        standalone: t.standalone_question ?? undefined,
      })),
    });
  } catch (err) {
    // 404: the conversation is gone, forget it. Anything else (API restarting, not up yet): keep the
    // id so the next visit can try again.
    const gone = String(err).startsWith("Error: 404");
    set({ loading: false, turns: [], conversationId: gone ? null : conversationId });
    if (!gone) hydrated = false;
    if (!gone) toast("Chưa mở lại được cuộc trò chuyện. API có thể đang khởi động; bạn mở lại màn Hỏi đáp sau ít giây.", { error: true });
  }
}

/** Bring back the last conversation once per page load (after a reload or a new tab). */
export function hydrate() {
  if (hydrated) return;
  hydrated = true;
  if (state.conversationId && !state.turns.length) load(state.conversationId);
}

export function newConversation() {
  controllers.forEach((c) => c.abort());
  set({ turns: [], conversationId: null });
}

export const setProfile = (profile: string) => set({ profile });
export const setWebSearch = (webSearch: boolean) => set({ webSearch });
export const setGraphSearch = (graphSearch: boolean) => set({ graphSearch });

export function stop(id: number) {
  controllers.get(id)?.abort();
}

export async function ask(question: string) {
  const id = Date.now();
  const controller = new AbortController();
  controllers.set(id, controller);
  set({ turns: [...state.turns, { id, question, profile: state.profile, steps: [], tokens: "", running: true, startedAt: Date.now() }] });
  try {
    await postSSE("/api/chat", { question, profile: state.profile, conversation_id: state.conversationId, web_search: state.webSearch, graph_search: state.graphSearch }, (event, data) => {
      if (event === "run") {
        set({ conversationId: data.conversation_id });
        update(id, (t) => ({ ...t, runId: data.run_id }));
      } else if (event === "status") update(id, (t) => ({ ...t, status: data.text }));
      else if (event === "rewrite") update(id, (t) => ({ ...t, standalone: data.rewritten ? data.standalone : undefined }));
      else if (event === "step") update(id, (t) => ({ ...t, status: undefined, steps: [...t.steps, data as StepEvent],
        // The Verifier can send the answer back to "generate": the new answer starts from empty.
        tokens: nextNode((data as StepEvent).decision) === "generate" ? "" : t.tokens }));
      else if (event === "token") update(id, (t) => ({ ...t, tokens: t.tokenNode && t.tokenNode !== data.node ? data.text : t.tokens + data.text, tokenNode: data.node }));
      else if (event === "final") update(id, (t) => ({ ...t, final: data as FinalEvent, running: false }));
      else if (event === "error") update(id, (t) => ({ ...t, error: data.message, running: false }));
    }, controller.signal);
  } catch (err) {
    const aborted = (err as Error).name === "AbortError";
    update(id, (t) => ({ ...t, running: false, error: aborted ? "Bạn đã dừng câu này. Agent vẫn chạy nốt ở server và run vẫn được ghi log." : String(err) }));
    const tooLong = String(err).includes("422");
    if (tooLong) update(id, (t) => ({ ...t, error: "Câu hỏi dài quá (tối đa 2000 ký tự)." }));
    else if (!aborted) toast("Không gọi được API. Bạn kiểm tra ./start_app.sh còn chạy không.", { error: true });
  } finally {
    controllers.delete(id);
    // The stream ended without "final" or "error" (the API stopped mid-answer, a proxy cut it, ...).
    update(id, (t) => (t.running ? { ...t, running: false, error: t.error ?? "Kết nối với API bị ngắt trước khi agent trả lời xong. Run có thể vẫn được ghi trong Nhật ký chạy." } : t));
  }
}

export async function rate(t: Turn, rating: number) {
  if (!t.final) return;
  try {
    await postJSON(`/api/runs/${t.final.run_id}/feedback`, { rating });
  } catch {
    toast("Chưa ghi được đánh giá. Bạn thử lại sau.", { error: true });
    return;
  }
  update(t.id, (x) => ({ ...x, rating }));
  toast(rating > 0 ? "Đã ghi: câu trả lời hữu ích" : "Đã ghi: câu trả lời chưa tốt");
}

export type ConversationSummary = { conversation_id: string; title: string; started: string; last_at: string; turns: number };
export const listConversations = () => getJSON<{ conversations: ConversationSummary[] }>("/api/conversations?limit=30");
