// Studio > Chat: ask the agent, watch every node work, read the answer with its sources.
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { getJSON, type GoldenItem, type Profile } from "../lib/api";
import { AgentSteps, type StepRow } from "../lucian/AgentSteps";
import { AnswerTurn } from "../lucian/AnswerTurn";
import { CitedAnswer } from "../lucian/CitedAnswer";
import { PromptBox } from "../lucian/PromptBox";
import { Switch } from "../lucian/Switch";
import { ask, hydrate, listConversations, load, newConversation, rate, setGraphSearch, setProfile, setWebSearch, stop, useChat, type ConversationSummary, type Turn } from "./chatStore";
import { nextNode, nodeLabel, plain, secs } from "./nodes";
import "./chat.css";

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
    else if (t.status) out.push({ key: `status-${t.steps.length}`, label: t.status, state: "run" });  // e.g. web search after the graph
  } else if (t.error) {
    out.push({ key: "err", label: "Dừng vì lỗi", detail: t.error, state: "err" });
  }
  return out;
}

export function Chat() {
  const { turns, profile, webSearch, graphSearch, loading, conversationId } = useChat();
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [examples, setExamples] = useState<string[]>([]);
  const [history, setHistory] = useState<ConversationSummary[] | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const busy = turns.some((t) => t.running);

  useEffect(() => {
    hydrate();
    getJSON<{ profiles: Profile[] }>("/api/profiles").then((d) => setProfiles(d.profiles)).catch(() => {});
    getJSON<{ items: GoldenItem[] }>("/api/golden")
      .then((d) => setExamples(d.items.filter((i) => i.category !== "no_retrieval" && i.question.length < 70)
        .map((i) => i.question).sort(() => Math.random() - 0.5).slice(0, 8)))
      .catch(() => {});
  }, []);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [turns.length]);

  const toggleHistory = () => {
    if (history) { setHistory(null); return; }
    listConversations().then((d) => setHistory(d.conversations)).catch(() => setHistory([]));
  };

  const meta = useMemo(() => (
    <>
      <label className="chat-profile">Profile
        <select className="select" value={profile} onChange={(e) => setProfile(e.target.value)} disabled={busy}>
          {(profiles.length ? profiles : [{ name: "default", label: "Mặc định" } as Profile]).map((p) => (
            <option key={p.name} value={p.name}>{p.label}</option>
          ))}
        </select>
      </label>
      <Switch label="Tìm trên web" checked={webSearch} onChange={setWebSearch} disabled={busy}
        title="Khi tài liệu không có câu trả lời, agent tìm trên web (DuckDuckGo, Google, Bing) và trả lời kèm link nguồn. Câu hỏi sẽ được gửi tới các trang tìm kiếm." />
      <Switch label="Graph search" checked={graphSearch} onChange={setGraphSearch} disabled={busy}
        title="Thêm graph search (GraphRAG) làm danh sách ứng viên thứ ba cạnh vector và BM25, trước khi rerank. Chỉ các tài liệu đã trích xuất graph (xem màn Dữ liệu) mới được graph tìm tới. Lúc hỏi không gọi thêm LLM." />
      <button type="button" className="btn ghost" aria-expanded={!!history} onClick={toggleHistory}>Lịch sử chat</button>
      {turns.length ? (
        <button type="button" className="btn ghost" disabled={busy} onClick={() => { newConversation(); setHistory(null); }}>
          Cuộc trò chuyện mới
        </button>
      ) : null}
    </>
  ), [profile, profiles, busy, turns.length, history, webSearch, graphSearch]);

  const historyPanel = history ? (
    <div className="card chat-history" role="dialog" aria-label="Lịch sử chat">
      {history.length ? history.map((c) => (
        <button key={c.conversation_id} type="button" aria-current={c.conversation_id === conversationId}
          onClick={() => { load(c.conversation_id); setHistory(null); }}>
          <b>{c.title}</b>
          <small>{c.turns} câu · {new Date(c.last_at).toLocaleString("vi-VN", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" })}</small>
        </button>
      )) : <p className="muted">Chưa có cuộc trò chuyện nào.</p>}
    </div>
  ) : null;

  return (
    <div className="page chat">
      {loading ? <p className="muted chat-note">Đang mở lại cuộc trò chuyện...</p> : turns.length === 0 ? (
        <div className="chat-hero">
          <PromptBox variant="hero" examples={examples} chips={CHIPS} busy={busy} onSend={ask} meta={meta} />
          {historyPanel}
          <p className="chat-note muted">Mỗi câu hỏi đi qua các bước của agent: Router, viết lại câu hỏi, tìm hybrid và rerank, Grader, viết câu trả lời, rồi kiểm tra câu trả lời có bám nguồn không. Từ câu thứ hai, agent viết lại câu hỏi tiếp theo thành câu đứng độc lập dựa trên lịch sử chat, nên bạn hỏi kiểu "còn nó thì sao?" được. Mọi bước được ghi vào nhật ký chạy.</p>
        </div>
      ) : (
        <>
          <div className="chat-turns">
            {turns.map((t) => (
              <section key={t.id} className="chat-turn">
                <div className="chat-steps">
                  <AgentSteps steps={rows(t)} running={t.running} failed={!!t.error && !t.final} startedAt={t.startedAt}
                    totalText={t.final ? `${secs(t.final.total_ms / 1000)} · ${t.steps.reduce((n, s) => n + s.llm.length, 0)} lần gọi LLM` : undefined} />
                  {t.runId && !t.running ? <Link className="chat-log" to={`/runs/${t.runId}`}>Xem log chi tiết của run này →</Link> : null}
                </div>
                <div className="chat-answer">
                  <AnswerTurn question={t.question} standalone={t.standalone} streamText={t.tokens} generating={t.running} done={!!t.final}
                    error={t.error}
                    onStop={() => stop(t.id)}
                    onRegenerate={busy ? undefined : () => ask(t.question)}
                    extra={t.final ? (
                      <span className="chat-rate">
                        <button type="button" aria-pressed={t.rating === 1} aria-label="Câu trả lời hữu ích" onClick={() => rate(t, 1)}>👍</button>
                        <button type="button" aria-pressed={t.rating === -1} aria-label="Câu trả lời chưa tốt" onClick={() => rate(t, -1)}>👎</button>
                        <span className={"pill" + (t.final.grounded === "web" ? " warn" : "")}>{t.final.grounded === "web" ? "Nguồn từ web" : t.final.grounded === "yes" ? "Bám nguồn" : t.final.grounded === "direct" ? "Không cần nguồn" : `Bám nguồn: ${t.final.grounded ?? "?"}`}</span>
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
            {historyPanel}
            <PromptBox variant="dock" examples={examples} chips={CHIPS} busy={busy} onSend={ask} meta={meta} />
          </div>
        </>
      )}
    </div>
  );
}
