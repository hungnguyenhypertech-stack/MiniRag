// Studio > Chat: ask the agent, watch every node work, read the answer with its sources.
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { getJSON, postJSON, type FinalEvent, type GoldenItem, type Profile, type StepEvent } from "../lib/api";
import { postSSE } from "../lib/sse";
import { AgentSteps, type StepRow } from "../lucian/AgentSteps";
import { AnswerTurn } from "../lucian/AnswerTurn";
import { CitedAnswer } from "../lucian/CitedAnswer";
import { PromptBox } from "../lucian/PromptBox";
import { toast } from "../lucian/Toasts";
import { nextNode, nodeLabel, plain, secs } from "./nodes";
import "./chat.css";

type Turn = {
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
  controller?: AbortController;
};

const CHIPS = [
  { label: "Phân kỳ KL", question: "Phân kỳ KL có đối xứng không?" },
  { label: "Câu nhiều phần", question: "MAP khác MLE ở điểm nào, và phân kỳ KL có đối xứng không?" },
  { label: "Chào hỏi", question: "Chào bạn, bạn giúp được mình những gì?" },
  { label: "Hỏi bằng tiếng Anh", question: "What is the difference between variance and standard deviation?" },
];

function rows(t: Turn): StepRow[] {
  const out: StepRow[] = t.steps.map((s) => ({
    key: `${s.seq}`,
    label: nodeLabel(s.node),
    detail: plain(s.summary),
    meta: secs(s.seconds),
    state: "done",
    title: `${plain(s.summary)}\n${plain(s.decision)}`,
  }));
  if (t.running) {
    const last = t.steps[t.steps.length - 1];
    const next = last ? nextNode(last.decision) : "route";
    if (next) out.push({ key: `next-${t.steps.length}`, label: nodeLabel(next), detail: t.status, state: "run" });
  } else if (t.error) {
    out.push({ key: "err", label: "Dừng vì lỗi", detail: t.error, state: "err" });
  }
  return out;
}

export function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [profile, setProfile] = useState("default");
  const [examples, setExamples] = useState<string[]>([]);
  const conversation = useRef<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const busy = turns.some((t) => t.running);

  useEffect(() => {
    getJSON<{ profiles: Profile[] }>("/api/profiles").then((d) => setProfiles(d.profiles)).catch(() => {});
    getJSON<{ items: GoldenItem[] }>("/api/golden")
      .then((d) => setExamples(d.items.filter((i) => i.category !== "no_retrieval" && i.question.length < 70)
        .map((i) => i.question).sort(() => Math.random() - 0.5).slice(0, 8)))
      .catch(() => {});
  }, []);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns.length]);

  const update = (id: number, fn: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? fn(t) : t)));

  async function ask(question: string) {
    const id = Date.now();
    const controller = new AbortController();
    setTurns((ts) => [...ts, { id, question, profile, steps: [], tokens: "", running: true, startedAt: Date.now(), controller }]);
    try {
      await postSSE("/api/chat", { question, profile, conversation_id: conversation.current }, (event, data) => {
        if (event === "run") {
          conversation.current = data.conversation_id;
          update(id, (t) => ({ ...t, runId: data.run_id }));
        } else if (event === "status") update(id, (t) => ({ ...t, status: data.text }));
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
      if (!aborted) toast("Không gọi được API. Bạn kiểm tra uvicorn đã chạy chưa.", { error: true });
    }
    update(id, (t) => (t.running ? { ...t, running: false } : t));
  }

  async function rate(t: Turn, rating: number) {
    if (!t.final) return;
    await postJSON(`/api/runs/${t.final.run_id}/feedback`, { rating });
    update(t.id, (x) => ({ ...x, rating }));
    toast(rating > 0 ? "Đã ghi: câu trả lời hữu ích" : "Đã ghi: câu trả lời chưa tốt");
  }

  const meta = useMemo(() => (
    <>
      <label className="chat-profile">Profile
        <select className="select" value={profile} onChange={(e) => setProfile(e.target.value)} disabled={busy}>
          {(profiles.length ? profiles : [{ name: "default", label: "Mặc định" } as Profile]).map((p) => (
            <option key={p.name} value={p.name}>{p.label}</option>
          ))}
        </select>
      </label>
      {turns.length ? (
        <button type="button" className="btn ghost" disabled={busy} onClick={() => { setTurns([]); conversation.current = null; }}>
          Cuộc trò chuyện mới
        </button>
      ) : null}
    </>
  ), [profile, profiles, busy, turns.length]);

  return (
    <div className="page chat">
      {turns.length === 0 ? (
        <div className="chat-hero">
          <PromptBox variant="hero" examples={examples} chips={CHIPS} busy={busy} onSend={ask} meta={meta} />
          <p className="chat-note muted">Mỗi câu hỏi đi qua graph LangGraph của cấp 6: Router, viết lại câu hỏi, tìm hybrid và rerank, Grader, viết câu trả lời, rồi kiểm tra bám nguồn. Từ câu thứ hai, câu hỏi tiếp theo được viết lại thành câu đứng độc lập dựa trên lịch sử chat (cấp 7), nên bạn hỏi kiểu "còn nó thì sao?" được. Mọi bước được ghi vào nhật ký chạy.</p>
        </div>
      ) : (
        <>
          <div className="chat-turns">
            {turns.map((t) => (
              <section key={t.id} className="chat-turn">
                <div className="chat-steps">
                  <AgentSteps steps={rows(t)} running={t.running} startedAt={t.startedAt}
                    totalText={t.final ? `${secs(t.final.total_ms / 1000)} · ${t.steps.reduce((n, s) => n + s.llm.length, 0)} lần gọi LLM` : undefined} />
                  {t.runId && !t.running ? <Link className="chat-log" to={`/studio/runs/${t.runId}`}>Xem log chi tiết của run này →</Link> : null}
                </div>
                <div className="chat-answer">
                  <AnswerTurn question={t.question} standalone={t.standalone} streamText={t.tokens} generating={t.running} done={!!t.final}
                    error={t.error}
                    onStop={() => t.controller?.abort()}
                    onRegenerate={busy ? undefined : () => ask(t.question)}
                    extra={t.final ? (
                      <span className="chat-rate">
                        <button type="button" aria-pressed={t.rating === 1} aria-label="Câu trả lời hữu ích" onClick={() => rate(t, 1)}>👍</button>
                        <button type="button" aria-pressed={t.rating === -1} aria-label="Câu trả lời chưa tốt" onClick={() => rate(t, -1)}>👎</button>
                        <span className="pill">{t.final.grounded === "yes" ? "Bám nguồn" : t.final.grounded === "direct" ? "Không cần nguồn" : `Bám nguồn: ${t.final.grounded ?? "?"}`}</span>
                        {t.final.retries ? <span className="pill warn">{t.final.retries} lần thử lại</span> : null}
                      </span>
                    ) : null}>
                    {t.final ? <CitedAnswer answer={t.final.answer} sources={t.final.sources} /> : null}
                  </AnswerTurn>
                </div>
              </section>
            ))}
            <div ref={bottom} />
          </div>
          <div className="chat-dock">
            <PromptBox variant="dock" examples={examples} chips={CHIPS} busy={busy} onSend={ask} meta={meta} />
          </div>
        </>
      )}
    </div>
  );
}
