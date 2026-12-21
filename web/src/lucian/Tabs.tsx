// Lucian UX/UI Prompt #416 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#416
// Segmented tabs, ported to React: the thumb stretches from its leading edge and the trailing edge
// catches up, the panel glides in from the side you moved to. Arrow keys, Home and End move between
// tabs. Adapted to a fluid width and panels as tall as their content (see lucian-416.css).
import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import "./lucian-416.css";

export type Tab = { id: string; label: ReactNode; content: ReactNode };

export function Tabs({ tabs, value, onChange, label }: { tabs: Tab[]; value?: string; onChange?: (id: string) => void; label: string }) {
  const [own, setOwn] = useState(tabs[0]?.id);
  const current = value ?? own;
  const cur = Math.max(0, tabs.findIndex((t) => t.id === current));
  const prev = useRef(cur);
  const dir = useRef(1);
  const list = useRef<HTMLDivElement>(null);
  const thumb = useRef<HTMLSpanElement>(null);
  const tabRefs = useRef<(HTMLButtonElement | null)[]>([]);
  const uid = useId();

  function place(i: number, d: number, instant = false) {
    const t = tabRefs.current[i], th = thumb.current, tl = list.current;
    if (!t || !th || !tl) return;
    if (instant) th.style.transition = "none";
    th.style.setProperty("--tl", d > 0 ? ".62s" : ".38s");
    th.style.setProperty("--tr", d > 0 ? ".38s" : ".62s");
    th.style.setProperty("--l", t.offsetLeft + "px");
    th.style.setProperty("--r", tl.clientWidth - t.offsetLeft - t.offsetWidth + "px");
    if (instant) { void th.offsetWidth; th.style.transition = ""; }
    // MiniRag: on a narrow screen the strip scrolls; keep the chosen tab in view.
    if (tl.scrollWidth > tl.clientWidth) {
      const l = t.offsetLeft, r = l + t.offsetWidth;
      if (l < tl.scrollLeft) tl.scrollLeft = l - 8;
      else if (r > tl.scrollLeft + tl.clientWidth) tl.scrollLeft = r - tl.clientWidth + 8;
    }
  }

  useLayoutEffect(() => {
    if (cur !== prev.current) { dir.current = cur > prev.current ? 1 : -1; place(cur, dir.current); prev.current = cur; }
  }, [cur]);
  useEffect(() => {
    place(cur, 1, true);
    const ro = new ResizeObserver(() => place(prev.current, 1, true));
    if (list.current) ro.observe(list.current);
    return () => ro.disconnect();
  }, []);

  function select(i: number, focus = false) {
    const id = tabs[i].id;
    if (value === undefined) setOwn(id);
    onChange?.(id);
    if (focus) tabRefs.current[i]?.focus({ preventScroll: true });
  }

  return (
    <div className="ux u416 mr-tabs">
      <div className="u416-tl" role="tablist" aria-label={label} ref={list}
        onKeyDown={(e) => {
          const n = tabs.length;
          const to = e.key === "ArrowRight" ? cur + 1 : e.key === "ArrowLeft" ? cur - 1 : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : null;
          if (to === null) return;
          e.preventDefault(); select((to + n) % n, true);
        }}>
        <span className="u416-th" aria-hidden="true" ref={thumb} />
        {tabs.map((t, i) => (
          <button key={t.id} ref={(el) => { tabRefs.current[i] = el; }} className="u416-tab" type="button" role="tab" id={`${uid}-t${i}`}
            aria-controls={`${uid}-p${i}`} aria-selected={i === cur} tabIndex={i === cur ? 0 : -1} onClick={() => select(i)}>{t.label}</button>
        ))}
      </div>
      <div className="u416-pv">
        {tabs.map((t, i) => (
          <div key={t.id} className={"u416-pn" + (i === cur ? " is-on" : "")} role="tabpanel" id={`${uid}-p${i}`} aria-labelledby={`${uid}-t${i}`}
            tabIndex={i === cur ? 0 : -1} inert={i !== cur || undefined}
            // A panel waits on the side it lies on, so the next one glides in from the direction you moved.
            style={{ ["--d" as string]: i > cur ? 1 : -1 }}>
            {t.content}
          </div>
        ))}
      </div>
    </div>
  );
}
