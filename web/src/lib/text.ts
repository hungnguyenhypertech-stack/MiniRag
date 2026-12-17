// Text helpers for answers: escape, **bold**, `code`, $math$ (KaTeX), and sentence/citation parsing.
import katex from "katex";
import "katex/dist/katex.min.css";

export const escapeHtml = (s: string) =>
  s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

function math(tex: string, display: boolean) {
  try {
    return katex.renderToString(tex, { displayMode: display, throwOnError: false, output: "html" });
  } catch {
    return escapeHtml(tex);
  }
}

/** Markdown-lite to HTML: $$..$$, $..$, **bold**, *italic*, `code`. Everything else is escaped. */
export function richText(text: string): string {
  const parts = text.split(/(\$\$[\s\S]+?\$\$|\$[^$\n]+?\$)/g);
  return parts
    .map((p) => {
      if (p.startsWith("$$") && p.endsWith("$$") && p.length > 4) return math(p.slice(2, -2), true);
      if (p.startsWith("$") && p.endsWith("$") && p.length > 2) return math(p.slice(1, -1), false);
      return escapeHtml(p)
        .replace(/^[ \t]*[*-][ \t]+/gm, "• ")
        .replace(/\n/g, "<br>")
        .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
        .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<i>$2</i>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
    })
    .join("");
}

export type Sentence = { text: string; cites: number[] };

/** Split an answer into sentences that end with their [n] markers ("... [1]. Next ... [2][3]."). */
export function citedSentences(answer: string): Sentence[] {
  const out: Sentence[] = [];
  const re = /((?:\s*\[\d+(?:\s*,\s*\d+)*\])+)([.!?…:;]?)/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(answer))) {
    const cites = Array.from(m[1].matchAll(/\d+/g), (x) => Number(x[0]));
    out.push({ text: answer.slice(last, m.index) + m[2], cites });
    last = m.index + m[0].length;
  }
  if (last < answer.length && answer.slice(last).trim()) out.push({ text: answer.slice(last), cites: [] });
  return out;
}

const words = (s: string) =>
  s.toLowerCase().normalize("NFC").split(/[^\p{L}\p{N}]+/u).filter((w) => w.length > 2);

/** The part of a source that best matches a sentence: ~28 words around the most shared words,
 *  with the shared words marked (the element's yellow <mark>). */
export function excerpt(sentence: string, source: string): string {
  const want = new Set(words(sentence));
  const tokens = source.replace(/\s+/g, " ").split(" ");
  const W = 28;
  let best = 0, bestScore = -1;
  for (let i = 0; i < Math.max(1, tokens.length - W + 1); i++) {
    let score = 0;
    for (let k = i; k < Math.min(tokens.length, i + W); k++) if (want.has(words(tokens[k])[0] ?? "")) score++;
    if (score > bestScore) { bestScore = score; best = i; }
  }
  const slice = tokens.slice(best, best + W);
  const html = slice
    .map((t) => (want.has(words(t)[0] ?? "") ? `<mark>${escapeHtml(t)}</mark>` : escapeHtml(t)))
    .join(" ")
    .replace(/<\/mark> <mark>/g, " ");
  return (best > 0 ? "… " : "") + html + (best + W < tokens.length ? " …" : "");
}
