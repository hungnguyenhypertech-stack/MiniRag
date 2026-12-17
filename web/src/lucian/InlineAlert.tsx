// Lucian UX/UI Prompt #072 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#072
// Collapsing inline alerts, ported to React as one alert row: colored by tone, an optional
// "Chi tiết" log that folds open, actions, and × that folds the row away.
import { useState, type ReactNode } from "react";
import "./lucian-072.css";

const TONE = { danger: "var(--ux-danger)", warn: "var(--ux-warn)", info: "var(--ux-accent)", ok: "var(--ux-mint)" };
const ICON = {
  danger: <path d="M8 4.5v4M8 11.2h.01" />,
  warn: <path d="M8 2.5l6 10.5H2zM8 7v2.5M8 11.3h.01" />,
  info: <path d="M8 7.5v4M8 4.8h.01" />,
  ok: <path d="M4 8.4l2.6 2.6L12 5.5" />,
};

export function InlineAlert({ tone, title, children, details, actions, onDismiss }: {
  tone: keyof typeof TONE; title: ReactNode; children?: ReactNode; details?: string; actions?: ReactNode; onDismiss?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const [gone, setGone] = useState(false);
  return (
    <div className={"ux u072-it" + (gone ? " gone" : "")} inert={gone || undefined}>
      <div>
        <div className="u072-a" role={tone === "danger" ? "alert" : "status"} style={{ ["--c" as string]: TONE[tone] }}>
          <span className="u072-ic" aria-hidden="true"><svg viewBox="0 0 16 16">{ICON[tone]}</svg></span>
          <div className="u072-tx">
            <b>{title}</b>
            {children ? <p>{children}</p> : null}
            {details || actions ? (
              <div className="u072-acts">
                {details ? (
                  <button className="u072-more" type="button" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
                    {open ? "Ẩn chi tiết " : "Chi tiết "}<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M3 4.5l3 3 3-3" /></svg>
                  </button>
                ) : null}
                {actions}
              </div>
            ) : null}
            {details ? <div className={"u072-log" + (open ? " on" : "")}><div><code>{details}</code></div></div> : null}
          </div>
          {onDismiss ? (
            <button className="u072-x" type="button" aria-label="Ẩn cảnh báo" onClick={() => { setGone(true); setTimeout(onDismiss, 500); }}>
              <svg viewBox="0 0 13 13"><path d="M3 3l7 7M10 3l-7 7" /></svg>
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}
