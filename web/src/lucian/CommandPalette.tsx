// Lucian UX/UI Prompt #046 · MIT License (c) 2026 Seokwoooo · https://lucianlabs.dev/uxui-prompt/#046
// Command palette. The element's script runs in useEffect with the app's commands instead of the
// sample files; running a command calls its handler. Ctrl/⌘+K works from anywhere in the app.
import { useEffect, useRef } from "react";
import "./lucian-046.css";

export type Command = { group: string; name: string; icon: keyof typeof ICONS; color?: string; keys?: string; run: () => void };

const ICONS = {
  doc: '<path d="M7 3.5h7l4 4V20a.5.5 0 0 1-.5.5h-10A.5.5 0 0 1 7 20z"/><path d="M14 3.5v4h4"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  moon: '<path d="M19 14.5A7.5 7.5 0 0 1 9.5 5a7.5 7.5 0 1 0 9.5 9.5z"/>',
  play: '<path d="M8 5.5v13l10-6.5z"/>',
  chart: '<path d="M5 19V12M10 19V6M15 19v-5M20 19V4"/>',
  list: '<path d="M5 7h14M5 12h14M5 17h9"/>',
  heart: '<path d="M3.5 12h4l2-5 4 10 2-5h5"/>',
};

export function CommandPalette({ commands }: { commands: Command[] }) {
  const ref = useRef<HTMLDivElement>(null);
  const data = useRef(commands);
  data.current = commands;

  useEffect(() => {
    const root = ref.current!;
    const input = root.querySelector<HTMLInputElement>(".u046-in")!, list = root.querySelector<HTMLUListElement>(".u046-list")!;
    const hl = root.querySelector<HTMLElement>(".u046-hl")!, key = root.querySelector<HTMLElement>(".u046-key")!;
    const done = root.querySelector<HTMLElement>(".u046-done")!, field = root.querySelector<HTMLElement>(".u046-field")!;
    const body = root.querySelector<HTMLElement>(".u046-body")!;
    const uid = "u046-" + Math.random().toString(36).slice(2, 7);
    const mac = /Mac|iPhone|iPad/.test(navigator.platform || "");
    let opts: HTMLElement[] = [], act = 0, closed = true, doneT = 0, closeT = 0;
    let found: Command[] = [];
    // Every listener is added with this signal, so the cleanup removes them all (React StrictMode
    // mounts twice in development; without this, Enter would run a command twice).
    const ac = new AbortController();
    const on = { signal: ac.signal };
    const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
    const fold = (s: string) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").replace(/đ/g, "d").replace(/Đ/g, "D").toLowerCase();
    function hit(name: string, q: string) {
      if (!q) return esc(name);
      const i = fold(name).indexOf(q);  // Vietnamese: "danh gia" also finds "Đánh giá"
      if (i < 0) return esc(name);
      return esc(name.slice(0, i)) + "<mark>" + esc(name.slice(i, i + q.length)) + "</mark>" + esc(name.slice(i + q.length));
    }
    function render() {
      const q = fold(input.value.trim());
      found = data.current.filter((d) => !q || fold(d.name).includes(q) || fold(d.group).includes(q));
      let html = "", g = "", n = 0;
      found.forEach((d) => {
        if (d.group !== g) { g = d.group; html += '<li class="u046-g" role="presentation">' + esc(g) + "</li>"; }
        html += '<li class="u046-op" role="option" id="' + uid + "-" + n + '" style="--i:' + n + '" aria-selected="false"><span class="u046-ic' + (d.color ? "" : " plain") + '"' + (d.color ? ' style="--c:' + d.color + '"' : "") + ' aria-hidden="true"><svg viewBox="0 0 24 24">' + ICONS[d.icon] + "</svg></span><span>" + hit(d.name, q) + "</span>" + (d.keys ? '<kbd class="u046-kbd">' + d.keys + "</kbd>" : "") + "</li>";
        n++;
      });
      if (!n) html = '<li class="u046-empty" role="presentation"><b>Không có kết quả cho ‘' + esc(input.value.trim()) + "’</b>Thử một từ khác</li>";
      list.innerHTML = html;
      opts = Array.from(list.querySelectorAll<HTMLElement>(".u046-op"));
      opts.forEach((o, i) => {
        o.addEventListener("pointermove", () => { if (act !== i) mark(i); }, on);
        o.addEventListener("click", () => { mark(i); run(); }, on);
      });
      hl.style.opacity = n ? "1" : "0";
      mark(0, true);
    }
    function mark(i: number, instant = false) {
      if (!opts.length) { input.removeAttribute("aria-activedescendant"); return; }
      act = (i + opts.length) % opts.length;
      opts.forEach((o, k) => o.setAttribute("aria-selected", String(k === act)));
      input.setAttribute("aria-activedescendant", opts[act].id);
      if (instant) hl.style.transition = "none";
      const o = opts[act], top = o.offsetTop + 6;
      hl.style.setProperty("--y", top + "px");
      if (instant) { void hl.offsetWidth; hl.style.transition = ""; }
      if (top + o.offsetHeight > body.scrollTop + body.clientHeight) body.scrollTo({ top: top + o.offsetHeight - body.clientHeight + 6, behavior: instant ? "auto" : "smooth" });
      else if (top < body.scrollTop + 30) body.scrollTo({ top: act === 0 ? 0 : top - 30, behavior: instant ? "auto" : "smooth" });
    }
    function run() {
      const cmd = found[act];
      if (!cmd) return;
      opts[act].animate([{ transform: "scale(.97)" }, { transform: "none" }], { duration: 260, easing: "ease-out" });
      done.textContent = "Đã chạy ‘" + cmd.name + "’";
      done.classList.add("show");
      clearTimeout(doneT);
      doneT = window.setTimeout(() => { setClosed(true); cmd.run(); }, 650);
    }
    function setClosed(v: boolean) {
      closed = v;
      root.classList.toggle("is-closed", v);
      input.setAttribute("aria-expanded", String(!v));
      key.textContent = v ? (mac ? "⌘K" : "Ctrl K") : "esc";
      if (v) { input.value = ""; input.blur(); clearTimeout(closeT); closeT = window.setTimeout(() => { if (closed) { done.classList.remove("show"); render(); } }, 500); }
      else { done.classList.remove("show"); render(); input.focus(); }
    }
    input.addEventListener("input", () => { if (closed) setClosed(false); render(); }, on);
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (closed) setClosed(false); else mark(act + (e.key === "ArrowDown" ? 1 : -1)); }
      else if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); if (closed) setClosed(false); else run(); }
      else if (e.key === "Escape" && !closed) { e.preventDefault(); e.stopPropagation(); setClosed(true); }
    }, on);
    field.addEventListener("pointerdown", () => { if (closed) { clearTimeout(doneT); setClosed(false); } }, on);
    // Click outside the open palette folds it (the ::before overlay catches the click).
    const onRootDown = (e: PointerEvent) => { if (!closed && e.target === root) setClosed(true); };
    root.addEventListener("pointerdown", onRootDown, on);
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && (e.key === "k" || e.key === "K")) { e.preventDefault(); setClosed(!closed); }
    };
    document.addEventListener("keydown", onKey, on);
    root.classList.add("is-closed");
    key.textContent = mac ? "⌘K" : "Ctrl K";
    input.setAttribute("aria-expanded", "false");
    render();
    return () => {
      ac.abort();
      clearTimeout(doneT); clearTimeout(closeT);
    };
  }, []);

  return (
    <div ref={ref} className="ux u046 is-closed">
      <div className="u046-pal">
        <label className="u046-field">
          <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="11" cy="11" r="6.5" /><path d="M16 16l4.5 4.5" /></svg>
          <input className="u046-in" type="text" role="combobox" aria-expanded="false" aria-autocomplete="list" autoComplete="off" spellCheck={false} placeholder="Tìm trang hoặc lệnh" aria-label="Tìm lệnh" />
          <kbd className="u046-kbd u046-key">esc</kbd>
        </label>
        <div className="u046-body"><span className="u046-hl" aria-hidden="true"></span><ul className="u046-list" role="listbox" aria-label="Lệnh"></ul></div>
        <div className="u046-foot" aria-hidden="true"><span><kbd className="u046-kbd">↑↓</kbd>Di chuyển</span><span><kbd className="u046-kbd">↵</kbd>Chạy</span><span className="u046-done"></span></div>
      </div>
    </div>
  );
}
