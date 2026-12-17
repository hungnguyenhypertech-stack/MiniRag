// Lucian UX/UI Prompt #086 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#086
// Streaming AI answer, fed by the real token stream of the agent's "generate" node: three dots while
// the agent works, then the words float in with the blinking caret, and the control turns from
// "Dừng" into "Hỏi lại" when the answer is done. When the run ends, the body becomes the cited answer
// (element #224, CitedAnswer.tsx).
import type { ReactNode } from "react";
import "./lucian-086.css";

function StreamedWords({ text, streaming }: { text: string; streaming: boolean }) {
  const paras = text.split(/\n{2,}/);
  return (
    <>
      {paras.map((p, pi) => (
        <p key={pi}>
          {p.split(/(\s+)/).map((w, wi) =>
            /^\s+$/.test(w) ? " " : w ? <span key={wi} className="u086-w">{w}</span> : null,
          )}
          {streaming && pi === paras.length - 1 ? <span className="u086-caret" aria-hidden="true" /> : null}
        </p>
      ))}
    </>
  );
}

export function AnswerTurn({ question, standalone, streamText, generating, done, error, children, onStop, onRegenerate, extra }: {
  question: string;
  standalone?: string; // level 7: how the agent understood a follow-up
  streamText: string;
  generating: boolean;
  done: boolean;
  error?: string;
  children?: ReactNode; // the cited answer once the run is done
  onStop?: () => void;
  onRegenerate?: () => void;
  extra?: ReactNode;
}) {
  return (
    <div className={"ux u086" + (generating ? " is-gen" : "")}>
      <div className="u086-log" aria-live="polite">
        <div className="u086-q">{question}</div>
        {standalone ? <div className="u086-sq">Agent hiểu câu hỏi là: <b>{standalone}</b></div> : null}
        <div className="u086-a">
          <span className="u086-av" aria-hidden="true"></span>
          <div className="u086-body">
            {done && children ? children : streamText ? (
              <StreamedWords text={streamText} streaming={generating} />
            ) : generating ? (
              <span className="u086-dots" aria-label="Agent đang suy nghĩ"><i></i><i></i><i></i></span>
            ) : null}
            {error ? <p className="u086-err">{error}</p> : null}
            <div className="u086-row">
              {generating && onStop ? (
                <button className="u086-ctl" type="button" onClick={onStop}><i aria-hidden="true"></i>Dừng</button>
              ) : null}
              {!generating && onRegenerate ? (
                <button className="u086-ctl" type="button" onClick={onRegenerate}>
                  <svg viewBox="0 0 14 14" aria-hidden="true"><path d="M11.5 7a4.5 4.5 0 1 1-1.3-3.2M11.5 2v2.5H9" /></svg>Hỏi lại
                </button>
              ) : null}
              {extra}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
