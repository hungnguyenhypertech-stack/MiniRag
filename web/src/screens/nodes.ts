// How the Studio names the nodes of the level-6 graph (the graph itself is unchanged).
export const NODE_LABELS: Record<string, string> = {
  condense: "Viết lại theo lịch sử chat",
  route: "Router chọn đường",
  answer_direct: "Trả lời thẳng",
  hyde: "HyDE: viết đoạn văn giả định",
  step_back: "Step-back: hỏi rộng hơn",
  decompose: "Tách thành câu hỏi con",
  rewrite_query: "Viết lại câu hỏi để tìm",
  retrieve: "Tìm hybrid và rerank",
  grade_documents: "Grader xét nguồn đã đủ chưa",
  generate: "Viết câu trả lời có trích dẫn",
  check_grounding: "Kiểm tra câu trả lời bám nguồn",
  web_search: "Tìm trên web",
  web_answer: "Trả lời từ trang web",
};

export const nodeLabel = (node: string) => NODE_LABELS[node] ?? node;

/** The node a step's decision points to: "→ rewrite_query: ..." -> "rewrite_query". */
export function nextNode(decision: string): string | null {
  const m = /→\s*([a-z_]+)/.exec(decision || "");
  return m && m[1] !== "end" && m[1] !== "__end__" ? m[1] : null;
}

/** Plain text from the small markdown the nodes write (**bold**, `code`, _italic_). */
export const plain = (s: string) => (s || "").replace(/\*\*|`/g, "").replace(/(^|\s)_([^_]+)_(?=\s|$)/g, "$1$2").replace(/\s+/g, " ").trim();

const nf = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 });
export const secs = (s: number) => `${nf.format(s)} s`;
export const ms = (v: number | null | undefined) => (v == null ? "–" : v >= 1000 ? `${nf.format(v / 1000)} s` : `${Math.round(v)} ms`);
export const pct = (v: number | null | undefined) => (v == null ? "–" : `${nf.format(v * 100)}%`);
export const num = (v: number | null | undefined, digits = 3) =>
  v == null ? "–" : new Intl.NumberFormat("vi-VN", { maximumFractionDigits: digits }).format(v);
