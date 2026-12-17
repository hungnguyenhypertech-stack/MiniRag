// Light/dark theme: the Lucian tokens switch on <html data-theme="light|dark">.
import { useEffect, useState } from "react";

const KEY = "minirag-theme";

function initial(): "light" | "dark" {
  const saved = localStorage.getItem(KEY);
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function useTheme() {
  const [theme, setTheme] = useState<"light" | "dark">(initial);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem(KEY, theme);
  }, [theme]);
  useEffect(() => {
    const onToggle = () => setTheme((t) => (t === "dark" ? "light" : "dark"));
    window.addEventListener("minirag:toggle-theme", onToggle);
    return () => window.removeEventListener("minirag:toggle-theme", onToggle);
  }, []);
  return [theme, setTheme] as const;
}

export const toggleTheme = () => window.dispatchEvent(new Event("minirag:toggle-theme"));
