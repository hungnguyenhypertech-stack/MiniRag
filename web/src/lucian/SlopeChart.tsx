// Lucian UX/UI Prompt #359 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#359
// Score-or-rank slope chart: each tag's score in run A and run B joined by a line, drawn one after
// another; risers green, fallers red; Score/Hạng slides the ends between score and rank; hover a
// line to keep only that tag and read how much it moved. The element's script runs in useEffect.
import { useEffect, useRef } from "react";
import "./lucian-359.css";

export type SlopeItem = { name: string; a: number; b: number };

export function SlopeChart({ title, items, left, right }: { title: string; items: SlopeItem[]; left: string; right: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const key = JSON.stringify(items);
  useEffect(() => {
    const root = ref.current!;
    const g = root.querySelector(".u359-g")!, info = root.querySelector<HTMLElement>(".u359-in")!, mds = root.querySelectorAll<HTMLButtonElement>(".u359-md");
    g.innerHTML = "";
    const rm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const NAME = items.map((i) => i.name), A = items.map((i) => i.a), B = items.map((i) => i.b);
    const lo = Math.min(...A, ...B), hi = Math.max(...A, ...B), span = Math.max(0.05, hi - lo);
    const XL = 112, XR = 228;
    let mode = 0, hov = -1, tw = 0;
    type It = { g: SVGGElement; hz: Element; ln: SVGLineElement; c1: Element; c2: SVGCircleElement; t1: Element; t2: SVGTextElement; y1: number; y2: number; ly1: number; ly2: number; L: number; R: number };
    const IT: It[] = [];
    const rankOf = (arr: number[]) => { const o = arr.map((_, i) => i).sort((a, b) => arr[b] - arr[a]), r: number[] = []; o.forEach((i, k) => { r[i] = k; }); return r; };
    const RA = rankOf(A), RB = rankOf(B);
    const yv = (v: number) => 270 - ((v - lo) / span) * 196;
    const step = Math.min(27, 196 / Math.max(1, NAME.length - 1));
    const yr = (k: number) => 76 + k * step;
    const fmt = (v: number) => (v * 100).toFixed(0);
    const targets = () => NAME.map((_, i) => (mode ? [yr(RA[i]), yr(RB[i])] : [yv(A[i]), yv(B[i])]));
    function relax(ys: number[]) {
      const o = ys.map((y, i) => ({ i, y })).sort((a, b) => a.y - b.y);
      for (let it = 0; it < 30; it++) for (let k = 1; k < o.length; k++) { const d = o[k].y - o[k - 1].y; if (d < 14) { const m = (14 - d) / 2; o[k].y += m; o[k - 1].y -= m; } }
      const out: number[] = []; o.forEach((p) => { out[p.i] = p.y; }); return out;
    }
    NAME.forEach((_, i) => {
      const it = document.createElementNS("http://www.w3.org/2000/svg", "g"); it.setAttribute("class", "u359-it");
      const c = B[i] > A[i] ? "#10B981" : B[i] < A[i] ? "#F43F5E" : "#8E8A97";
      it.innerHTML = '<line class="u359-hz"/><line class="u359-ln" stroke="' + c + '" pathLength="1"/><circle r="4" fill="' + c + '"/><circle r="4" fill="' + c + '"/><text text-anchor="end"></text><text></text>';
      it.addEventListener("pointerenter", () => setHov(i));
      it.addEventListener("pointerleave", () => { if (hov === i) setHov(-1); });
      g.appendChild(it);
      const el = it.children;
      IT.push({ g: it, hz: el[0], ln: el[1] as SVGLineElement, c1: el[2], c2: el[3] as SVGCircleElement, t1: el[4], t2: el[5] as SVGTextElement, y1: 0, y2: 0, ly1: 0, ly2: 0, L: 0, R: 0 });
    });
    const esc = (s: string) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]!);
    function label() {
      const t = targets(), L = relax(t.map((p) => p[0])), R = relax(t.map((p) => p[1]));
      IT.forEach((o, i) => {
        const a = mode ? "#" + (RA[i] + 1) : fmt(A[i]), b = mode ? "#" + (RB[i] + 1) : fmt(B[i]);
        o.t1.innerHTML = esc(NAME[i]) + " <tspan>" + a + "</tspan>"; o.t2.innerHTML = "<tspan>" + b + "</tspan> " + esc(NAME[i]);
        o.L = L[i]; o.R = R[i];
      });
    }
    function place() {
      IT.forEach((o) => {
        [o.hz, o.ln].forEach((l) => { l.setAttribute("x1", String(XL)); l.setAttribute("x2", String(XR)); l.setAttribute("y1", o.y1.toFixed(1)); l.setAttribute("y2", o.y2.toFixed(1)); });
        o.c1.setAttribute("cx", String(XL)); o.c1.setAttribute("cy", o.y1.toFixed(1)); o.c2.setAttribute("cx", String(XR)); o.c2.setAttribute("cy", o.y2.toFixed(1));
        o.t1.setAttribute("x", String(XL - 9)); o.t1.setAttribute("y", (o.ly1 + 3.8).toFixed(1)); o.t2.setAttribute("x", String(XR + 9)); o.t2.setAttribute("y", (o.ly2 + 3.8).toFixed(1));
      });
    }
    function go(anim: boolean) {
      const t = targets(); label();
      const from = IT.map((o) => [o.y1, o.y2, o.ly1, o.ly2]);
      cancelAnimationFrame(tw);
      if (!anim || rm) { IT.forEach((o, i) => { o.y1 = t[i][0]; o.y2 = t[i][1]; o.ly1 = o.L; o.ly2 = o.R; }); place(); return; }
      const t0 = performance.now();
      const f = (now: number) => {
        const k = Math.min(1, (now - t0) / 650), e = k < 0.5 ? 4 * k * k * k : 1 - Math.pow(-2 * k + 2, 3) / 2;
        IT.forEach((o, i) => { o.y1 = from[i][0] + (t[i][0] - from[i][0]) * e; o.y2 = from[i][1] + (t[i][1] - from[i][1]) * e; o.ly1 = from[i][2] + (o.L - from[i][2]) * e; o.ly2 = from[i][3] + (o.R - from[i][3]) * e; });
        place();
        if (k < 1) tw = requestAnimationFrame(f);
      };
      tw = requestAnimationFrame(f);
    }
    function setHov(i: number) {
      hov = i; root.classList.toggle("is-f", i >= 0);
      IT.forEach((o, k) => o.g.classList.toggle("is-hl", k === i));
      if (i < 0) { info.textContent = "Rê chuột lên một đường để so"; return; }
      const d = Math.round((B[i] - A[i]) * 1000) / 10;
      info.innerHTML = esc(NAME[i]) + " " + fmt(A[i]) + " → " + fmt(B[i]) + ' <em style="color:' + (d > 0 ? "#10B981" : d < 0 ? "#F43F5E" : "inherit") + '">(' + (d > 0 ? "+" : "") + d + ")</em>";
    }
    const onMode = (k: number) => () => { mode = k; mds.forEach((x, j) => { x.classList.toggle("is-on", j === k); x.setAttribute("aria-pressed", String(j === k)); }); go(true); };
    const handlers = Array.from(mds).map((b, k) => { const h = onMode(k); b.addEventListener("click", h); return () => b.removeEventListener("click", h); });
    go(false); setHov(-1);
    let io: IntersectionObserver | null = null;
    const anims: Animation[] = [];
    if (!rm) {
      IT.forEach((o) => { o.ln.style.strokeDasharray = "1"; o.ln.style.strokeDashoffset = "1"; o.c2.style.opacity = "0"; o.t2.style.opacity = "0"; });
      io = new IntersectionObserver((es) => {
        if (!es[0].isIntersecting) return; io?.disconnect();
        IT.forEach((o, i) => {
          const d = 200 + i * 110;
          const a = o.ln.animate([{ strokeDashoffset: 1 }, { strokeDashoffset: 0 }], { duration: 520, delay: d, easing: "cubic-bezier(.4,0,.2,1)", fill: "forwards" });
          a.onfinish = () => { o.ln.style.strokeDasharray = ""; o.ln.style.strokeDashoffset = ""; };
          anims.push(a, o.c2.animate([{ opacity: 0, transform: "scale(0)" }, { opacity: 1, transform: "scale(1)" }], { duration: 300, delay: d + 460, fill: "forwards" }),
            o.t2.animate([{ opacity: 0 }, { opacity: 1 }], { duration: 300, delay: d + 460, fill: "forwards" }));
        });
      });
      io.observe(root);
    }
    return () => { cancelAnimationFrame(tw); io?.disconnect(); anims.forEach((a) => a.cancel()); handlers.forEach((h) => h()); };
  }, [key]);
  return (
    <div ref={ref} className="ux u359">
      <div className="u359-hd"><b>{title}</b><div className="u359-seg" role="group" aria-label="Cách xem">
        <button type="button" className="u359-md is-on" aria-pressed="true">Điểm</button>
        <button type="button" className="u359-md" aria-pressed="false">Hạng</button></div></div>
      <svg className="u359-sv" viewBox="0 0 340 340">
        <line className="u359-ax" x1="112" y1="66" x2="112" y2="276" /><line className="u359-ax" x1="228" y1="66" x2="228" y2="276" />
        <text className="u359-at" x="112" y="58">{left}</text><text className="u359-at" x="228" y="58">{right}</text>
        <g className="u359-g"></g>
      </svg>
      <div className="u359-in" aria-live="polite"></div>
    </div>
  );
}
