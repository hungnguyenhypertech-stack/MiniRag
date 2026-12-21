// Lucian UX/UI Prompt #436 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#436
// Delete confirmation, ported to React as a dialog over the page: press the red button and the trash
// can's lid flips open, a document drops in, the lid snaps shut and the dialog goes away. Cancel or
// Esc closes it. The action runs as soon as it is confirmed; the animation only plays on top.
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import "./lucian-436.css";

export type ConfirmRequest = { title: string; body: ReactNode; confirm?: string; cancel?: string; run: () => void | Promise<unknown> };

const ICON = (uid: string) => (
  <svg viewBox="0 0 32 32">
    <defs><clipPath id={uid + "c"}><rect x="-10" y="-30" width="52" height="40.5" /></clipPath></defs>
    <g clipPath={`url(#${uid}c)`}><g className="doc"><path d="M12.5 -1.5h5l3 3v8h-8z" /><path d="M14.5 3.5h3.5M14.5 6h3.5" strokeWidth="1.2" /></g></g>
    <g className="lid"><path d="M5.5 9.5h21" /><path d="M12.5 9V7a1.5 1.5 0 0 1 1.5-1.5h4A1.5 1.5 0 0 1 19.5 7v2" /></g>
    <g className="bd"><path d="M8 10.5l1.3 14.6a2.4 2.4 0 0 0 2.4 2.2h8.6a2.4 2.4 0 0 0 2.4-2.2L24 10.5" /><path d="M13.5 15v7.5M18.5 15v7.5" /></g>
  </svg>
);

/** One dialog for the whole screen: confirm(request) opens it. */
export function useConfirm(): [(r: ConfirmRequest) => void, ReactNode] {
  const [req, setReq] = useState<ConfirmRequest | null>(null);
  return [setReq, req ? <ConfirmDialog key={req.title} req={req} onClose={() => setReq(null)} /> : null];
}

function ConfirmDialog({ req, onClose }: { req: ConfirmRequest; onClose: () => void }) {
  const root = useRef<HTMLDivElement>(null);
  const no = useRef<HTMLButtonElement>(null);
  const ok = useRef<HTMLButtonElement>(null);
  const [phase, setPhase] = useState<"" | "is-del" | "is-gone">("");
  const [live, setLive] = useState("");
  const uid = useId().replace(/:/g, "");
  const timers = useRef<number[]>([]);
  const rm = typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const busy = phase !== "";

  useEffect(() => {
    const back = document.activeElement as HTMLElement | null;
    no.current?.focus({ preventScroll: true });
    return () => { timers.current.forEach(clearTimeout); back?.focus?.({ preventScroll: true }); };
  }, []);
  const later = (fn: () => void, ms: number) => { timers.current.push(window.setTimeout(fn, ms)); };

  function close() { setPhase("is-gone"); later(onClose, rm ? 120 : 300); }
  function cancel() { if (!busy) close(); }
  function confirm() {
    if (busy) return;
    setPhase("is-del");
    Promise.resolve(req.run()).catch(() => {});
    later(() => { setLive("Đã xoá"); close(); }, rm ? 200 : 1350);
  }

  return createPortal(
    <div className={"mr-dialog-back" + (phase === "is-gone" ? " is-gone" : "")} onMouseDown={(e) => { if (e.target === e.currentTarget) cancel(); }}>
      <div ref={root} className={"ux u436 mr-dialog " + phase}
        onKeyDown={(e) => {
          if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); cancel(); return; }
          if (e.key === "Tab") {
            const a = document.activeElement;
            if (e.shiftKey && a === no.current) { e.preventDefault(); ok.current?.focus({ preventScroll: true }); }
            else if (!e.shiftKey && a === ok.current) { e.preventDefault(); no.current?.focus({ preventScroll: true }); }
          }
        }}>
        <div className="u436-d" role="alertdialog" aria-modal="true" tabIndex={-1} aria-labelledby={uid + "t"} aria-describedby={uid + "p"}>
          <div className="u436-ic" aria-hidden="true">{ICON(uid)}</div>
          <h3 id={uid + "t"}>{req.title}</h3>
          <p id={uid + "p"}>{req.body}</p>
          <div className="u436-bs">
            <button ref={no} type="button" className="u436-no" aria-disabled={busy || undefined} onClick={cancel}>{req.cancel ?? "Huỷ"}</button>
            <button ref={ok} type="button" className="u436-ok" aria-disabled={busy || undefined} onClick={confirm}>{req.confirm ?? "Xoá"}</button>
          </div>
        </div>
        <p className="u436-live" role="status">{live}</p>
      </div>
    </div>,
    document.body,
  );
}
