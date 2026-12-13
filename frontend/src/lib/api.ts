import type { GraphEdge, GraphNode, Health, PatternInfo, Stats } from "./types";

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json() as Promise<T>;
}

export const fetchPatterns = () => getJson<PatternInfo[]>("/api/patterns");
export const fetchHealth = () => getJson<Health>("/api/health");
export const fetchStats = () => getJson<Stats>("/api/stats");
export const fetchNeighbors = (id: string) =>
  getJson<{ nodes: GraphNode[]; edges: GraphEdge[] }>(`/api/graph/neighbors?id=${encodeURIComponent(id)}&limit=25`);

export type StreamEvent = { event: string; [key: string]: unknown };

/** POST a question and read the server-sent events as they arrive. */
export async function streamChat(
  patternId: string,
  question: string,
  settings: Record<string, unknown>,
  onEvent: (event: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`/api/chat/${patternId}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, settings }),
    signal,
  });
  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => "");
    throw new Error(`Request failed (${response.status}). ${text}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary: number;
    while ((boundary = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data: "))
        .map((line) => line.slice(6))
        .join("\n");
      if (data) onEvent(JSON.parse(data) as StreamEvent);
    }
  }
}
