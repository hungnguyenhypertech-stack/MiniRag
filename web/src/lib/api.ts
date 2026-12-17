// Small typed helpers for the FastAPI backend (api/). In development Vite proxies /api to :8000.

export async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${await res.text()}`);
  return res.json() as Promise<T>;
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${await res.text()}`);
  return res.json() as Promise<T>;
}

export type LlmCall = { name: string; seconds: number; tokens_in: number | string | null; tokens_out: number | string | null; prompt_tokens: number | null };

export type StepEvent = {
  seq: number;
  node: string;
  seconds: number;
  summary: string;
  decision: string;
  llm: LlmCall[];
  table: unknown;
};

export type Source = { n: number; label: string; file: string; path: string; section: string; text: string; web?: boolean };

export type FinalEvent = {
  run_id: string;
  conversation_id: string;
  answer: string;
  route: string | null;
  grounded: string | null;
  sufficient: boolean | null;
  retries: number;
  sources: Source[];
  total_ms: number;
  first_token_ms: number | null;
  steps: number;
  web?: boolean; // the answer comes from web pages (web search fallback)
};

export type Profile = { name: string; label: string; settings: Record<string, unknown> };

export type GoldenItem = { id: string; question: string; category: string; tags: string[]; split: string; lang: string };
