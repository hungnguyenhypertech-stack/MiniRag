import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { ErrorBoundary } from "./ErrorBoundary";
import { CommandPalette, type Command } from "./lucian/CommandPalette";
import { Sidebar, icons, type NavGroup } from "./lucian/Sidebar";
import { ThemeButton } from "./lucian/ThemeButton";
import { Toasts } from "./lucian/Toasts";
import { useTheme } from "./lib/theme";
import { Chat } from "./screens/Chat";
import { newConversation } from "./screens/chatStore";
import { startJob } from "./screens/evalJobs";
import { Eval } from "./screens/Eval";
import { Agents, HealthPage, Knowledge } from "./screens/Info";
import { RunDetail } from "./screens/RunDetail";
import { Runs } from "./screens/Runs";

const GROUPS: NavGroup[] = [
  {
    title: "Agent RAG",
    items: [
      { to: "/chat", label: "Hỏi đáp", icon: icons.chat },
      { to: "/runs", label: "Nhật ký chạy", icon: icons.runs },
      { to: "/eval", label: "Đánh giá", icon: icons.eval },
      { to: "/agents", label: "Agent", icon: icons.agents },
      { to: "/knowledge", label: "Tài liệu", icon: icons.docs },
      { to: "/health", label: "Tình trạng", icon: icons.health },
    ],
  },
];

const TITLES: [RegExp, string, string][] = [
  [/^\/chat/, "Hỏi đáp với agent", "MiniRag"],
  [/^\/runs\/./, "Chi tiết một lần chạy", "Nhật ký chạy"],
  [/^\/runs/, "Nhật ký chạy", "MiniRag"],
  [/^\/eval/, "Đánh giá", "MiniRag"],
  [/^\/agents/, "Các bước của agent", "MiniRag"],
  [/^\/knowledge/, "Tài liệu", "MiniRag"],
  [/^\/health/, "Tình trạng hệ thống", "MiniRag"],
];

export default function App() {
  const [theme, setTheme] = useTheme();
  const location = useLocation();
  const navigate = useNavigate();
  const [, title, crumb] = TITLES.find(([re]) => re.test(location.pathname)) ?? [/./, "MiniRag", ""];
  const toggle = () => setTheme((t) => (t === "dark" ? "light" : "dark"));

  const commands: Command[] = [
    ...GROUPS.flatMap((g) => g.items.map((i) => ({ group: "Đi tới", name: i.label, icon: "doc" as const, color: "linear-gradient(140deg,#8B6CFF,#5B8CFF)", run: () => navigate(i.to) }))),
    { group: "Lệnh", name: "Hỏi câu mới", icon: "plus", run: () => { newConversation(); navigate("/chat"); } },
    { group: "Lệnh", name: "Đổi sáng / tối", icon: "moon", run: toggle },
    { group: "Lệnh", name: "Chạy eval retrieval", icon: "chart", run: () => { startJob("retrieval"); navigate("/eval"); } },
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
          <ErrorBoundary key={location.pathname}>
          <Routes>
            <Route path="/" element={<Navigate to="/chat" replace />} />
            <Route path="/chat" element={<Chat />} />
            <Route path="/runs" element={<Runs />} />
            <Route path="/runs/:id" element={<RunDetail />} />
            <Route path="/eval" element={<Eval />} />
            <Route path="/agents" element={<Agents />} />
            <Route path="/knowledge" element={<Knowledge />} />
            <Route path="/health" element={<HealthPage />} />
            {/* Links from before the screens moved out of /studio/ */}
            <Route path="/studio/*" element={<StudioRedirect />} />
            <Route path="*" element={<Navigate to="/chat" replace />} />
          </Routes>
          </ErrorBoundary>
        </div>
      </main>
      <Toasts />
    </div>
  );
}

function StudioRedirect() {
  const { pathname, search } = useLocation();
  return <Navigate to={pathname.replace(/^\/studio/, "") + search} replace />;
}
