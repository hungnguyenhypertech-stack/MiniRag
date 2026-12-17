// Lucian UX/UI Prompt #224 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#224
// AI answer with traceable sources: every sentence ends with its [n] badges. Rest on a badge and
// the sentence is underlined while a preview of that source floats above it, with the words the
// sentence shares with the source marked; the matching source card lifts. Rest on a source card
// and every sentence that cites it is marked. The data is the agent's real answer and sources.
import { useRef, useState } from "react";
import type { Source } from "../lib/api";
import { citedSentences, excerpt, richText } from "../lib/text";
import "./lucian-224.css";

const COL = ["#6366F1", "#F59E0B", "#10B981", "#EC4899", "#0EA5E9", "#8B5CF6"];

export function CitedAnswer({ answer, sources }: { answer: string; sources: Source[] }) {
  const root = useRef<HTMLDivElement>(null);
  const sentences = citedSentences(answer);
  const [hl, setHl] = useState<{ sentence?: number; source?: number; badge?: string } | null>(null);
  const [pv, setPv] = useState<{ left: number; top: number; below: boolean; n: number; sentence: number } | null>(null);

  const clear = () => { setHl(null); setPv(null); };
  const cite = (el: HTMLElement, i: number, n: number) => {
    const rr = root.current!.getBoundingClientRect(), br = el.getBoundingClientRect();
    const top = br.top - rr.top, w = rr.width;
    setHl({ sentence: i, source: n, badge: `${i}-${n}` });
    setPv({ left: Math.max(155, Math.min(w - 155, br.left + br.width / 2 - rr.left)), top, below: top < 170, n, sentence: i });
  };
  const src = (n: number) => sources.find((s) => s.n === n);
  const letter = (s: Source) => (s.file.replace(/^\d+[-_. ]*/, "")[0] || "?").toUpperCase();
  const preview = pv ? src(pv.n) : undefined;

  return (
    <div ref={root} className="ux u224">
      <p className="u224-an" aria-live="off">
        {sentences.map((s, i) => [
          <span key={"s" + i} className={hl && (hl.sentence === i || (hl.badge === undefined && hl.source !== undefined && s.cites.includes(hl.source))) ? "is-hl" : ""}
            dangerouslySetInnerHTML={{ __html: richText(s.text) }} />,
          ...s.cites.map((n) => (
            <button key={`b${i}-${n}`} type="button" className={"u224-ct" + (hl && hl.source === n && (hl.badge === undefined || hl.badge === `${i}-${n}`) ? " is-on" : "")}
              aria-label={`${src(n)?.label ?? "Nguồn " + n}: xem nguồn`}
              onPointerEnter={(e) => cite(e.currentTarget, i, n)} onFocus={(e) => cite(e.currentTarget, i, n)}
              onPointerLeave={clear} onBlur={clear}>{n}</button>
          )),
          " ",
        ])}
      </p>
      {sources.length ? (
        <div className="u224-sr">
          <small>{sources.some((s) => s.web) ? "Trang web agent đã dùng (bấm để mở)" : "Nguồn agent đã dùng"}</small>
          <div className="u224-sl">
            {sources.map((s, k) => {
              const on = () => { setPv(null); setHl({ source: s.n }); };
              return (
                <div key={s.n} className={"u224-sc" + (hl?.source === s.n ? " is-on" : "") + (s.web ? " is-web" : "")} tabIndex={0}
                  onPointerEnter={on} onFocus={on} onPointerLeave={clear} onBlur={clear} title={s.path}
                  onClick={() => s.web && window.open(s.path, "_blank", "noopener,noreferrer")}
                  onKeyDown={(e) => s.web && e.key === "Enter" && window.open(s.path, "_blank", "noopener,noreferrer")}>
                  <header><i style={{ background: COL[k % COL.length] }}>{letter(s)}</i><em>{s.n}</em></header>
                  <b>{s.web ? s.section || s.file : s.section ? s.section.split(" > ").slice(-1)[0] : s.label}</b>
                  <small>{s.file}</small>
                </div>
              );
            })}
          </div>
        </div>
      ) : null}
      <div className={"u224-pv" + (pv ? " is-on" : "") + (pv?.below ? " is-below" : "")} role="tooltip"
        style={pv ? { left: pv.left, top: pv.top } : undefined}>
        {preview ? (
          <>
            <header><i style={{ background: COL[(preview.n - 1) % COL.length] }}>{letter(preview)}</i><span>{preview.file}</span></header>
            <b>{preview.section || preview.label}</b>
            <p dangerouslySetInnerHTML={{ __html: excerpt(sentences[pv!.sentence].text, preview.text) }} />
          </>
        ) : null}
      </div>
    </div>
  );
}
