// Lucian UX/UI Prompt #233 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#233
// Rotating-example AI prompt box, as the chat composer. Example questions (from the golden set)
// type themselves out and erase while the border glows; a chip types its question into the box;
// Enter or the arrow sends it, and the arrow turns into a spinner while the agent runs.
import { useEffect, useRef, type ReactNode } from "react";
import "./lucian-233.css";

export function PromptBox({ examples, chips, busy, variant, onSend, meta }: {
  examples: string[];
  chips: { label: string; question: string }[];
  busy: boolean;
  variant: "hero" | "dock";
  onSend: (question: string) => void;
  meta?: ReactNode;
}) {
  const root = useRef<HTMLDivElement>(null);
  const ex = useRef(examples);
  ex.current = examples.length ? examples : ["Phân kỳ KL có đối xứng không?"];
  const send = useRef(onSend);
  send.current = onSend;
  const busyRef = useRef(busy);
  busyRef.current = busy;

  useEffect(() => {
    const r = root.current!;
    const tx = r.querySelector<HTMLTextAreaElement>(".u233-tx")!, ph = r.querySelector<HTMLElement>(".u233-ph")!, go = r.querySelector<HTMLButtonElement>(".u233-go")!;
    const rm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let k = 0, pos = 0, dir = 1, phT = 0, typeT = 0;
    function phTick() {
      clearTimeout(phT);
      if (tx.value || r.classList.contains("is-run")) { ph.textContent = ""; return; }
      const list = ex.current, s = Array.from(list[k % list.length]);
      if (rm) { ph.textContent = "Ví dụ: " + list[k % list.length]; k = (k + 1) % list.length; phT = window.setTimeout(phTick, 2600); return; }
      pos += dir; ph.textContent = "Ví dụ: " + s.slice(0, pos).join("");
      let wait = 55;
      if (dir > 0 && pos >= s.length) { dir = -1; wait = 1500; }
      else if (dir < 0 && pos <= 0) { dir = 1; k = (k + 1) % list.length; wait = 350; }
      else if (dir < 0) wait = 22;
      phT = window.setTimeout(phTick, wait);
    }
    function sync() {
      go.disabled = !tx.value.trim() || busyRef.current;
      tx.style.height = "auto";
      tx.style.height = Math.min(160, Math.max(46, tx.scrollHeight)) + "px";
      if (!tx.value) { pos = 0; dir = 1; phTick(); } else { clearTimeout(phT); ph.textContent = ""; }
    }
    function fire() {
      const q = tx.value.trim();
      if (!q || busyRef.current) return;
      send.current(q);
      tx.value = "";
      sync();
    }
    const chipClick = (e: Event) => {
      const b = (e.target as HTMLElement).closest<HTMLButtonElement>(".u233-ch");
      if (!b) return;
      clearTimeout(typeT); clearTimeout(phT); ph.textContent = "";
      const s = Array.from(b.dataset.q || "");
      let n = 0;
      if (rm) { tx.value = b.dataset.q || ""; sync(); return; }
      tx.value = "";
      (function t() { tx.value = s.slice(0, ++n).join(""); go.disabled = false; if (n < s.length) typeT = window.setTimeout(t, 28); else { sync(); tx.focus(); } })();
    };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); fire(); } };
    r.addEventListener("click", chipClick);
    go.addEventListener("click", fire);
    tx.addEventListener("input", sync);
    tx.addEventListener("keydown", onKey);
    phTick();
    return () => { clearTimeout(phT); clearTimeout(typeT); r.removeEventListener("click", chipClick); go.removeEventListener("click", fire); tx.removeEventListener("input", sync); tx.removeEventListener("keydown", onKey); };
  }, []);

  useEffect(() => {
    const go = root.current!.querySelector<HTMLButtonElement>(".u233-go")!;
    const tx = root.current!.querySelector<HTMLTextAreaElement>(".u233-tx")!;
    go.disabled = busy || !tx.value.trim();
  }, [busy]);

  return (
    <div ref={root} className={"ux u233" + (busy ? " is-run" : "") + (variant === "dock" ? " is-dock" : "")}>
      <div className="u233-g">
        {variant === "hero" ? (
          <>
            <h3 className="u233-h">Bạn muốn hỏi gì trong tài liệu?</h3>
            <div className="u233-s">Agent tìm trong tài liệu toán và machine learning, rồi trả lời kèm nguồn đánh số</div>
          </>
        ) : null}
        <div className="u233-bx"><div className="u233-in">
          <textarea className="u233-tx" rows={2} maxLength={2000} aria-label="Câu hỏi cho agent"></textarea>
          <span className="u233-ph" aria-hidden="true"></span>
          <button type="button" className="u233-go" aria-label="Gửi câu hỏi" disabled>
            <svg viewBox="0 0 14 14" aria-hidden="true"><path d="M7 12V2M2.5 6.5 7 2l4.5 4.5" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" /></svg>
            <span className="u233-sp"></span>
          </button>
        </div></div>
        {variant === "hero" ? (
          <div className="u233-chs" role="group" aria-label="Câu hỏi gợi ý">
            {chips.map((c) => <button key={c.label} type="button" className="u233-ch" data-q={c.question}>{c.label}</button>)}
          </div>
        ) : null}
        {meta ? <div className="u233-meta">{meta}</div> : null}
      </div>
    </div>
  );
}
