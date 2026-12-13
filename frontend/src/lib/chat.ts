import type { ChatMessage, GraphEdge, GraphNode, Step, Totals } from "./types";
import type { StreamEvent } from "./api";

/** Fold one server event into a chat message (pure function). */
export function applyEvent(message: ChatMessage, event: StreamEvent): ChatMessage {
  switch (event.event) {
    case "step": {
      const step = event as unknown as Step;
      const index = message.steps.findIndex((s) => s.id === step.id);
      const steps = [...message.steps];
      if (index >= 0) steps[index] = step;
      else steps.push(step);
      return { ...message, steps };
    }
    case "answer_delta":
      return { ...message, answer: message.answer + String(event.text ?? "") };
    case "answer_reset":
      return { ...message, answer: "" };
    case "graph": {
      const nodes = { ...message.nodes };
      for (const node of event.nodes as GraphNode[]) nodes[node.id] = { ...nodes[node.id], ...node };
      const edges = { ...message.edges };
      for (const edge of event.edges as GraphEdge[]) edges[edge.id] = edge;
      const focus = Array.from(new Set([...message.focus, ...((event.focus as string[]) ?? [])]));
      return { ...message, nodes, edges, focus };
    }
    case "done":
      return { ...message, status: "done", totals: event.totals as Totals };
    case "error":
      return {
        ...message,
        status: "error",
        error: String(event.message ?? "Unknown error"),
        totals: event.totals as Totals | undefined,
      };
    default:
      return message;
  }
}

export function newMessage(patternId: string, question: string, settings: Record<string, unknown>): ChatMessage {
  return {
    id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
    question,
    patternId,
    settings,
    answer: "",
    steps: [],
    nodes: {},
    edges: {},
    focus: [],
    status: "streaming",
  };
}

export function formatMs(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

export function formatTokens(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);
}
