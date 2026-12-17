// Lucian UX/UI Prompt #219 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#219
// Circular-reveal dark mode: the sun/moon button in the header spins, and the new theme spreads over
// the page in a circle from the button (View Transitions API; browsers without it just switch).
import { flushSync } from "react-dom";
import "./lucian-219.css";

export function ThemeButton({ dark, onToggle }: { dark: boolean; onToggle: () => void }) {
  const click = (e: React.MouseEvent<HTMLButtonElement>) => {
    const b = e.currentTarget.getBoundingClientRect();
    const x = b.left + b.width / 2, y = b.top + b.height / 2;
    const r = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const html = document.documentElement;
    html.style.setProperty("--u219-cx", `${x}px`);
    html.style.setProperty("--u219-cy", `${y}px`);
    html.style.setProperty("--u219-r", `${r}px`);
    const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
    if (!doc.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) { onToggle(); return; }
    doc.startViewTransition(() => flushSync(onToggle));
  };
  return (
    <button type="button" className={"ux u219-tg" + (dark ? " is-dark" : "")} onClick={click}
      aria-label={dark ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối"} aria-pressed={dark}>
      <svg className="u219-sun" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="3" fill="currentColor" /><g stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"><path d="M8 1.5v1.4M8 13.1v1.4M1.5 8h1.4M13.1 8h1.4M3.4 3.4l1 1M11.6 11.6l1 1M3.4 12.6l1-1M11.6 4.4l1-1" /></g></svg>
      <svg className="u219-moon" viewBox="0 0 16 16" aria-hidden="true"><path d="M13.5 9.8A5.6 5.6 0 0 1 6.2 2.5a5.6 5.6 0 1 0 7.3 7.3z" fill="currentColor" /></svg>
    </button>
  );
}
