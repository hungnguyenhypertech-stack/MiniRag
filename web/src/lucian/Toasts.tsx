// Lucian UX/UI Prompt #435 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#435
// Toast notifications. The element's script runs unchanged in spirit inside useEffect; instead of
// the demo Save button, any code calls toast("text") (or toast("text", { error: true, undo })).
import { useEffect, useRef } from "react";
import "./lucian-435.css";

type ToastOptions = { error?: boolean; undo?: () => void; undoneText?: string };
export function toast(text: string, options: ToastOptions = {}) {
  window.dispatchEvent(new CustomEvent("minirag:toast", { detail: { text, ...options } }));
}

export function Toasts() {
  const root = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const r = root.current!;
    const rg = r.querySelector<HTMLElement>(".u435-rg")!;
    const rm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const T = { undone: "Đã hoàn tác", undo: "Hoàn tác", close: "Đóng" };
    const H = 56, GAP = 8, LIFE = 4500, MAX = 3;
    type Toast = { el: HTMLElement; gone?: boolean; tm?: number; t0?: number; left?: number; undone?: boolean; dx?: number; v?: number };
    const toasts: Toast[] = [];
    let open = false, paused = false, leaveT = 0;
    const timers = new Set<number>();
    const later = (fn: () => void, ms: number) => { const id = window.setTimeout(() => { timers.delete(id); fn(); }, ms); timers.add(id); return id; };

    function layout() {
      const live = toasts.filter((t) => !t.gone), n = live.length;
      live.forEach((t, k) => {
        const i = n - 1 - k;
        const y = open ? -i * (H + GAP) : -i * 11, s = open ? 1 : 1 - i * 0.055;
        t.el.style.setProperty("--y", y + "px");
        t.el.style.setProperty("--s", s.toFixed(3));
        t.el.style.setProperty("--o", i < MAX ? "1" : "0");
        t.el.style.zIndex = String(20 - i);
        t.el.classList.toggle("is-back", !open && i > 0);
      });
      rg.style.height = (open && n > 1 ? n * H + (n - 1) * GAP : H + 20) + "px";
    }
    function timer(t: Toast) {
      clearTimeout(t.tm);
      t.t0 = Date.now();
      if (!paused) t.tm = later(() => dismiss(t), t.left!);
    }
    function bar(t: Toast, ms: number) {
      const pb = t.el.querySelector(".u435-pb")!;
      pb.innerHTML = '<i style="animation-duration:' + ms + 'ms"></i>';
      t.left = ms;
      timer(t);
    }
    function make(detail: { text: string } & ToastOptions) {
      const el = document.createElement("div");
      el.className = "u435-t" + (detail.error ? " is-err" : "");
      el.setAttribute("role", "status");
      el.innerHTML = '<span class="u435-ic" aria-hidden="true"><span class="ok"><svg viewBox="0 0 24 24"><path d="' + (detail.error ? "M7 7l10 10M17 7 7 17" : "m6 12.5 4 4 8-9") + '"/></svg></span><span class="bk"><svg viewBox="0 0 24 24"><path d="M9 14 4.5 9.5 9 5"/><path d="M4.5 9.5h9a5.5 5.5 0 0 1 0 11H11"/></svg></span></span>' +
        '<span class="u435-tx"><b></b><b aria-hidden="true"></b></span><button type="button" class="u435-un"></button><button type="button" class="u435-x"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"/></svg></button><span class="u435-pb" aria-hidden="true"></span>';
      const bs = el.querySelectorAll<HTMLElement>(".u435-tx b");
      bs[0].textContent = detail.text; bs[1].textContent = detail.undoneText || T.undone;
      const un = el.querySelector<HTMLButtonElement>(".u435-un")!;
      un.textContent = T.undo;
      if (!detail.undo) un.hidden = true;
      el.querySelector(".u435-x")!.setAttribute("aria-label", T.close);
      const t: Toast = { el };
      el.querySelector(".u435-x")!.addEventListener("click", () => dismiss(t));
      un.addEventListener("click", () => {
        if (t.undone) return;
        t.undone = true;
        detail.undo?.();
        el.classList.add("is-undo");
        bs[0].setAttribute("aria-hidden", "true"); bs[1].removeAttribute("aria-hidden");
        el.querySelector<HTMLElement>(".u435-x")!.focus({ preventScroll: true });
        bar(t, 2000);
      });
      swipe(t);
      toasts.push(t);
      if (!rm) {
        el.classList.add("is-in");
        el.style.setProperty("--y", "84px"); el.style.setProperty("--s", ".9"); el.style.setProperty("--o", "0");
        el.style.transition = "none";
        rg.appendChild(el);
        void el.offsetWidth;
        el.style.transition = "";
      } else rg.appendChild(el);
      bar(t, detail.error ? LIFE * 2 : LIFE);
      const live = toasts.filter((x) => !x.gone);
      if (live.length > MAX) dismiss(live[0], 0, true);
      layout();
    }
    function dismiss(t: Toast, dir = 0, quiet = false) {
      if (t.gone) return;
      t.gone = true;
      clearTimeout(t.tm);
      const el = t.el;
      el.style.pointerEvents = "none";
      const done = () => { el.remove(); const i = toasts.indexOf(t); if (i >= 0) toasts.splice(i, 1); };
      layout();
      if (rm || !el.animate) { done(); return; }
      const y = el.style.getPropertyValue("--y") || "0px", s = Number(el.style.getPropertyValue("--s") || "1");
      if (dir) {
        const v = Math.max(1.2, Math.abs(t.v || 0)), dist = 380, dur = Math.max(160, Math.min(320, dist / v));
        el.classList.add("is-drag");
        el.animate([{ transform: "translate3d(" + (t.dx || 0) + "px," + y + ",0) scale(" + s + ")", opacity: 1 }, { transform: "translate3d(" + dir * dist + "px," + y + ",0) scale(" + s + ") rotate(" + dir * 6 + "deg)", opacity: 0 }], { duration: dur, easing: "cubic-bezier(.2,.7,.3,1)", fill: "forwards" }).onfinish = done;
      } else {
        el.animate([{ opacity: quiet ? 0 : 1 }, { transform: "translate3d(0,calc(" + y + " + 14px),0) scale(" + s * 0.94 + ")", opacity: 0 }], { duration: 260, easing: "cubic-bezier(.4,0,.6,1)", fill: "forwards" }).onfinish = done;
      }
    }
    function swipe(t: Toast) {
      const el = t.el;
      let on = false, x0 = 0, last: [number, number][] = [];
      el.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || (e.target as HTMLElement).closest("button") || t.gone) return;
        on = true; x0 = e.clientX; t.dx = 0; t.v = 0; last = [[e.clientX, e.timeStamp]];
        el.classList.add("is-drag");
        try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
      });
      el.addEventListener("pointermove", (e) => {
        if (!on) return;
        t.dx = e.clientX - x0;
        last.push([e.clientX, e.timeStamp]);
        if (last.length > 5) last.shift();
        el.style.setProperty("--x", t.dx.toFixed(1) + "px");
        el.style.opacity = String(Math.max(0.35, 1 - Math.abs(t.dx) / 320));
      });
      const end = () => {
        if (!on) return;
        on = false;
        const a = last[0], b = last[last.length - 1];
        t.v = b && a && b[1] > a[1] ? (b[0] - a[0]) / (b[1] - a[1]) : 0;
        el.style.opacity = "";
        if (Math.abs(t.dx!) > 80 || Math.abs(t.v) > 0.6) { dismiss(t, (Math.abs(t.v) > 0.6 ? t.v : t.dx!) > 0 ? 1 : -1); return; }
        el.classList.remove("is-drag");
        el.style.setProperty("--x", "0px");
        t.dx = 0;
      };
      el.addEventListener("pointerup", end);
      el.addEventListener("pointercancel", end);
    }
    function setOpen(v: boolean) {
      if (open === v) return;
      open = v;
      paused = v;
      rg.classList.toggle("is-paused", v);
      toasts.forEach((t) => {
        if (t.gone) return;
        if (v) { clearTimeout(t.tm); t.left = Math.max(500, t.left! - (Date.now() - t.t0!)); } else timer(t);
      });
      layout();
    }
    const onEnter = () => { clearTimeout(leaveT); setOpen(true); };
    const onLeave = () => { clearTimeout(leaveT); leaveT = later(() => { if (!rg.contains(document.activeElement)) setOpen(false); }, 120); };
    const onFocusIn = () => setOpen(true);
    const onFocusOut = (e: FocusEvent) => { if (!rg.contains(e.relatedTarget as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      const el = (e.target as HTMLElement).closest(".u435-t"), t = toasts.find((x) => x.el === el);
      if (t && !t.gone) { e.preventDefault(); e.stopPropagation(); dismiss(t); }
    };
    const ac = new AbortController();  // removes every listener below on unmount (StrictMode mounts twice)
    const on = { signal: ac.signal };
    rg.addEventListener("pointerenter", onEnter, on);
    rg.addEventListener("pointerleave", onLeave, on);
    rg.addEventListener("focusin", onFocusIn, on);
    rg.addEventListener("focusout", onFocusOut, on);
    rg.addEventListener("keydown", onKey, on);
    const onToast = (e: Event) => make((e as CustomEvent).detail);
    window.addEventListener("minirag:toast", onToast, on);
    return () => {
      ac.abort();
      timers.forEach(clearTimeout);
      toasts.forEach((t) => t.el.remove());
    };
  }, []);
  return (
    <div ref={root} className="ux u435">
      <section className="u435-rg" aria-label="Thông báo"></section>
    </div>
  );
}
