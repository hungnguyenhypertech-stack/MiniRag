// Lucian UX/UI Prompt #417 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#417
// Collapsible sidebar, ported to React: items are router links, the active item follows the URL,
// the rail state is remembered, and a narrow screen starts as a rail.
import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import "./lucian-417.css";

export type NavItem = { to: string; label: string; icon: ReactNode; badge?: number | string };
export type NavGroup = { title: string; items: NavItem[] };

const RAIL_KEY = "minirag-rail";

export function Sidebar({ groups, footer }: { groups: NavGroup[]; footer?: ReactNode }) {
  const root = useRef<HTMLDivElement>(null);
  const pill = useRef<HTMLLIElement>(null);
  const location = useLocation();
  const [rail, setRail] = useState(() => localStorage.getItem(RAIL_KEY) === "1" || window.innerWidth < 760);

  // Move the highlight to the active item (the element's slide()).
  const slide = (instant = false) => {
    const el = root.current?.querySelector<HTMLAnchorElement>('.u417-it[aria-current="page"]');
    const pl = pill.current;
    if (!pl) return;
    pl.style.opacity = el ? "1" : "0";
    if (!el) return;
    if (instant) pl.style.transition = "none";
    pl.style.setProperty("--py", (el.parentElement as HTMLElement).offsetTop + "px");
    if (instant) {
      void pl.offsetWidth;
      pl.style.transition = "";
    }
  };
  useLayoutEffect(() => slide(true), []);
  useEffect(() => slide(), [location.pathname]);
  useEffect(() => localStorage.setItem(RAIL_KEY, rail ? "1" : "0"), [rail]);

  // Arrow keys move between items, as in the element.
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const items = Array.from(root.current?.querySelectorAll<HTMLAnchorElement>(".u417-it") ?? []);
    const i = items.indexOf(document.activeElement as HTMLAnchorElement);
    const next = items[i + (e.key === "ArrowDown" ? 1 : -1)];
    if (i >= 0 && next) {
      e.preventDefault();
      next.focus();
    }
  };

  return (
    <div ref={root} className={"ux u417" + (rail ? " is-rail" : "")}>
      <aside className="u417-sb" id="app-sidebar" aria-label="Điều hướng">
        <div className="u417-hd">
          <span className="u417-mk" aria-hidden="true">
            <svg viewBox="0 0 17 17"><path d="M3.7 10.8a4.8 4.8 0 0 1 9.6 0" /><path d="M2.2 13.8h12.6" /></svg>
          </span>
          <b className="u417-lb">MiniRag<small>RAG có agent, chạy local</small></b>
        </div>
        <ul className="u417-nav" onKeyDown={onKeyDown}>
          <li className="u417-pl" aria-hidden="true" ref={pill}></li>
          {groups.map((g) => [
            <li key={g.title} className="u417-gh" aria-hidden="true">{g.title}</li>,
            ...g.items.map((item) => (
              <li key={item.to}>
                <NavLink className="u417-it" to={item.to} title={item.label}
                  end={item.to === "/learn"}>
                  {item.icon}
                  <span className="u417-lb">{item.label}</span>
                  {item.badge ? <span className="u417-bd" aria-hidden="true">{item.badge}</span> : null}
                </NavLink>
              </li>
            )),
          ])}
        </ul>
        {footer ? <div className="u417-ft">{footer}</div> : null}
        <button className="u417-tg" type="button" aria-controls="app-sidebar" aria-expanded={!rail}
          aria-label={rail ? "Mở rộng thanh bên" : "Thu gọn thanh bên"} onClick={() => setRail((r) => !r)}>
          <svg viewBox="0 0 12 12" aria-hidden="true"><path d="M7.5 2.5 4 6l3.5 3.5" /></svg>
        </button>
      </aside>
    </div>
  );
}

// Icons in the element's style (18x18, 1.6 stroke).
const I = (d: ReactNode) => <svg viewBox="0 0 18 18" aria-hidden="true">{d}</svg>;
export const icons = {
  chat: I(<><path d="M3 4.5h12v7.5H8.5L5 14.8V12H3z" /><path d="M6 7.5h6M6 9.5h3.5" /></>),
  runs: I(<><path d="M3 4h12M3 9h12M3 14h7" /><circle cx="14" cy="14" r="1.6" /></>),
  eval: I(<><path d="M3 15V9M7.5 15V5M12 15v-4M15.5 15V3" /></>),
  agents: I(<><circle cx="5" cy="5" r="2" /><circle cx="13" cy="5" r="2" /><circle cx="9" cy="13.5" r="2" /><path d="M6.6 6.2 8 11.7M11.4 6.2 10 11.7M7 5h4" /></>),
  docs: I(<><path d="M5 2.8h5.5L14 6.3V15a.4.4 0 0 1-.4.4H5a.4.4 0 0 1-.4-.4V3.2a.4.4 0 0 1 .4-.4z" /><path d="M10.5 2.8v3.5H14" /></>),
  health: I(<><path d="M2.5 9.5h3l1.8-4 3 8 1.8-4h3.4" /></>),
  learn: I(<><path d="M2 6.5 9 3l7 3.5L9 10z" /><path d="M5 8v4c1.2 1 2.6 1.5 4 1.5s2.8-.5 4-1.5V8" /></>),
};
