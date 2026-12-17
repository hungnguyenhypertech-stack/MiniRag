// Lucian UX/UI Prompt #454 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#454
// Agent task steps, driven by the graph's real events: each finished node pops into a check with
// its time on the right, the node the graph goes to next spins, and the footer turns into "Xong"
// when the run ends. State lives in React; the element's CSS and motion are unchanged.
import { useEffect, useState } from "react";
import "./lucian-454.css";

export type StepRow = { key: string; label: string; detail?: string; meta?: string; state: "wait" | "run" | "done" | "err"; title?: string };

const ROW = 38;

export function AgentSteps({ steps, running, failed, startedAt, totalText, onPick }: {
  steps: StepRow[];
  running: boolean;
  failed?: boolean; // stopped or failed: the footer says so instead of "Xong"
  startedAt: number;
  totalText?: string;
  onPick?: (index: number) => void;
}) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [running]);
  const n = steps.length;
  const lastActive = Math.max(0, steps.reduce((k, s, i) => (s.state !== "wait" ? i : k), 0));
  const fill = n > 1 ? lastActive / (n - 1) : 1;
  const live = steps.find((s) => s.state === "run");
  return (
    <div className={"ux u454" + (running ? "" : " is-done") + (failed ? " is-failed" : "") + (onPick ? " is-pickable" : "")}>
      <div className="u454-c">
        <i className="u454-tr" aria-hidden="true" style={{ ["--u454-h" as string]: Math.max(0, (n - 1) * ROW) + "px" }}>
          <i style={{ ["--u454-p" as string]: fill.toFixed(3) }}></i>
        </i>
        <ol className="u454-l" aria-label="Các bước của agent">
          {steps.map((s, i) => (
            <li key={s.key} className="u454-s" data-s={s.state} aria-current={s.state === "run" ? "step" : undefined}
              title={s.title} onClick={() => s.state === "done" && onPick?.(i)}>
              <span className="u454-ic" aria-hidden="true">
                <i className="u454-d"></i><i className="u454-sp"></i>
                <span className="u454-ck"><svg viewBox="0 0 24 24"><path d="m6 12.5 4 4 8-9" /></svg></span>
              </span>
              <span className="u454-t">{s.label}{s.detail ? <small>{s.detail}</small> : null}</span>
              <span className="u454-m">{s.meta}</span>
            </li>
          ))}
        </ol>
        <div className="u454-f">
          <span className="u454-fi" aria-hidden="true">
            <i className="u454-pu"></i>
            <svg className="u454-ok" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9.2" /><path d="m8 12.3 2.8 2.8L16.2 9.6" /></svg>
          </span>
          <span className="u454-fx">
            <span className="u454-fw" aria-hidden={!running}><b>Đang chạy</b><small className="u454-el">{Math.floor((now - startedAt) / 1000)} s</small></span>
            <span className="u454-fd" aria-hidden={running}><b>{failed ? "Dừng" : "Xong"}</b><small className="u454-tot">{totalText ? "· " + totalText : ""}</small></span>
          </span>
        </div>
      </div>
      <p className="u454-live" role="status">{running ? (live ? live.label + " đang chạy" : "") : failed ? "Agent đã dừng" : "Agent đã chạy xong"}</p>
    </div>
  );
}
