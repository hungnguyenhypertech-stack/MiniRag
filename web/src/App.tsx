import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { LESSONS, Learn } from "./learn/Learn";
import { CommandPalette, type Command } from "./lucian/CommandPalette";
import { Sidebar, icons, type NavGroup } from "./lucian/Sidebar";
import { ThemeButton } from "./lucian/ThemeButton";
import { Toasts } from "./lucian/Toasts";
import { useTheme } from "./lib/theme";
import { Chat } from "./studio/Chat";
import { Eval } from "./studio/Eval";
import { Agents, HealthPage, Knowledge } from "./studio/Info";
import { Placeholder } from "./studio/Placeholder";
import { RunDetail } from "./studio/RunDetail";
import { Runs } from "./studio/Runs";

const GROUPS: NavGroup[] = [
  {
    title: "Studio",
    items: [
      { to: "/studio/chat", label: "Hỏi đáp", icon: icons.chat },
      { to: "/studio/runs", label: "Nhật ký chạy", icon: icons.runs },
      { to: "/studio/eval", label: "Đánh giá", icon: icons.eval },
      { to: "/studio/agents", label: "Agent", icon: icons.agents },
      { to: "/studio/knowledge", label: "Tài liệu", icon: icons.docs },
      { to: "/studio/health", label: "Tình trạng", icon: icons.health },
    ],
  },
  { title: "Học", items: [{ to: "/learn", label: "Bài học 01–10", icon: icons.learn }] },
];

const TITLES: [RegExp, string, string][] = [
  [/^\/studio\/chat/, "Hỏi đáp với agent", "Studio"],
  [/^\/studio\/runs\/./, "Chi tiết một lần chạy", "Studio · Nhật ký chạy"],
  [/^\/studio\/runs/, "Nhật ký chạy", "Studio"],
  [/^\/studio\/eval/, "Đánh giá", "Studio"],
  [/^\/studio\/agents/, "Các bước của agent", "Studio"],
  [/^\/studio\/knowledge/, "Tài liệu", "Studio"],
  [/^\/studio\/health/, "Tình trạng hệ thống", "Studio"],
  [/^\/learn/, "Bài học", "Học"],
];

export default function App() {
  const [theme, setTheme] = useTheme();
  const location = useLocation();
  const navigate = useNavigate();
  const [, title, crumb] = TITLES.find(([re]) => re.test(location.pathname)) ?? [/./, "MiniRag", ""];
  const toggle = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

  const commands: Command[] = [
    ...GROUPS.flatMap((g) => g.items.map((i) => ({ group: "Đi tới", name: i.label, icon: "doc" as const, color: "linear-gradient(140deg,#8B6CFF,#5B8CFF)", run: () => navigate(i.to) }))),
    ...LESSONS.map((l) => ({ group: "Bài học", name: `Bài ${l.n}. ${l.title}`, icon: "doc" as const, run: () => navigate(`/learn/${l.n}`) })),
    { group: "Lệnh", name: "Hỏi câu mới", icon: "plus", run: () => navigate("/studio/chat") },
    { group: "Lệnh", name: "Đổi sáng / tối", icon: "moon", run: toggle },
    { group: "Lệnh", name: "Chạy eval retrieval", icon: "chart", run: () => navigate("/studio/eval?start=retrieval") },
  ];

  return (
    <div className="app">
      <Sidebar groups={GROUPS} />
      <main className="app-main">
        <header className="app-top">
          <div>
            <div className="crumb">{crumb}</div>
            <h1>{title}</h1>
          </div>
          <span className="grow" />
          <div className="app-theme"><ThemeButton dark={theme === "dark"} onToggle={toggle} /></div>
          <CommandPalette commands={commands} />
        </header>
        <div className="app-body">
          <Routes>
            <Route path="/" element={<Navigate to="/studio/chat" replace />} />
            <Route path="/studio/chat" element={<Chat />} />
            <Route path="/studio/runs" element={<Runs />} />
            <Route path="/studio/runs/:id" element={<RunDetail />} />
            <Route path="/studio/eval" element={<Eval />} />
            <Route path="/studio/agents" element={<Agents />} />
            <Route path="/studio/knowledge" element={<Knowledge />} />
            <Route path="/studio/health" element={<HealthPage />} />
            <Route path="/studio/*" element={<Placeholder />} />
            <Route path="/learn" element={<Learn theme={theme} />} />
            <Route path="/learn/:lesson" element={<Learn theme={theme} />} />
            <Route path="*" element={<Navigate to="/studio/chat" replace />} />
          </Routes>
        </div>
      </main>
      <Toasts />
    </div>
  );
}
