// Lucian UX/UI Prompt #426 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#426
// Stats: three big numbers whose digits roll like an odometer when they come into view, roll
// again on hover, and (MiniRag) roll again whenever the value changes.
import { useEffect, useRef } from "react";
import "./lucian-426.css";

export type Stat = { value: string; label: string };

const DIG = "01234567890123456789".split("").map((d) => "<b>" + d + "</b>").join("");

export function Stats({ items }: { items: Stat[] }) {
  const root = useRef<HTMLDivElement>(null);
  const key = items.map((i) => i.value).join("|");
  useEffect(() => {
    const r = root.current!;
    const cells = Array.from(r.querySelectorAll<HTMLElement>(".u426-c"));
    const rm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const stats = cells.map((li) => {
      const v = li.getAttribute("data-v") || "", n = li.querySelector<HTMLElement>(".u426-n")!, cols: HTMLElement[] = [];
      let k = 0;
      n.innerHTML = "";
      li.setAttribute("aria-label", v + " " + (li.querySelector("small")?.textContent ?? ""));
      n.setAttribute("aria-hidden", "true");
      v.split("").forEach((ch) => {
        if (/\d/.test(ch)) {
          const c = document.createElement("span");
          c.className = "u426-col";
          c.innerHTML = "<span>" + DIG + "</span>";
          const inner = c.firstChild as HTMLElement;
          inner.style.setProperty("--k", String(k++));
          inner.setAttribute("data-d", ch);
          n.appendChild(c); cols.push(inner);
        } else {
          const i = document.createElement("i");
          i.textContent = ch;
          n.appendChild(i);
        }
      });
      return cols;
    });
    function roll(cols: HTMLElement[], from: number | null) {
      cols.forEach((c) => { const d = +c.getAttribute("data-d")!; c.style.transition = "none"; c.style.setProperty("--d", String(from === null ? d : from)); });
      void r.offsetWidth;
      cols.forEach((c) => { c.style.transition = ""; c.style.setProperty("--d", String(+c.getAttribute("data-d")! + 10)); });
    }
    let shown = false;
    function reveal() {
      if (shown) return; shown = true;
      if (rm) { stats.forEach((cols) => cols.forEach((c) => c.style.setProperty("--d", String(+c.getAttribute("data-d")! + 10)))); return; }
      stats.forEach((cols) => roll(cols, 0));
    }
    const offs = cells.map((li, i) => {
      let busy = 0;
      const on = () => { if (!shown || rm || Date.now() - busy < 900) return; busy = Date.now(); roll(stats[i], null); };
      li.addEventListener("pointerenter", on);
      return () => li.removeEventListener("pointerenter", on);
    });
    let io: IntersectionObserver | null = null;
    if ("IntersectionObserver" in window) {
      io = new IntersectionObserver((en) => { if (en[0].isIntersecting) { reveal(); io?.disconnect(); } }, { threshold: 0.5 });
      io.observe(r);
    } else reveal();
    return () => { io?.disconnect(); offs.forEach((f) => f()); };
  }, [key]);
  return (
    <div ref={root} className="ux u426">
      <ul className="u426-cd" style={{ gridTemplateColumns: `repeat(${items.length},1fr)` }}>
        {items.map((s) => <li key={s.label} className="u426-c" data-v={s.value}><span className="u426-n"></span><small>{s.label}</small></li>)}
      </ul>
    </div>
  );
}
