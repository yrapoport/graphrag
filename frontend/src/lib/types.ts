export type StageKind = "input" | "llm" | "graph" | "vector" | "logic" | "output" | "spacer";

export interface Stage {
  id: string;
  label: string;
  kind: StageKind;
  desc: string;
}

export interface Knob {
  key: string;
  label: string;
  type: "bool" | "int" | "select";
  default: boolean | number | string;
  help: string;
  min: number | null;
  max: number | null;
  options: { value: string; label: string }[] | null;
}

export interface Sample {
  question: string;
  kind: "strength" | "weakness";
  why: string;
}

export interface TitledText {
  title: string;
  text: string;
}

export interface PatternInfo {
  id: string;
  number: number | null;
  name: string;
  tagline: string;
  summary: string;
  columns: Stage[][];
  how_it_works: TitledText[];
  pros: TitledText[];
  cons: TitledText[];
  when_to_use: string;
  samples: Sample[];
  knobs: Knob[];
  note: string;
}

export interface StepDetail {
  kind: "text" | "json" | "cypher" | "chunks" | "triples" | "route" | "error" | "scratchpad" | "prompt";
  title: string | null;
  data: unknown;
}

export interface Step {
  id: string;
  stage: string;
  title: string;
  status: "running" | "done" | "error";
  summary: string;
  duration_ms: number;
  tokens_in: number;
  tokens_out: number;
  llm_calls: number;
  details: StepDetail[];
}

export interface GraphNode {
  id: string;
  name: string;
  label: string;
  description?: string | null;
  origin?: string | null;
  year?: number | null;
  source_document_ids?: string[] | null;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  type: string;
  origin?: string | null;
  year?: number | null;
}

export interface Totals {
  duration_ms: number;
  tokens_in: number;
  tokens_out: number;
  llm_calls: number;
  steps: number;
}

export interface ChatMessage {
  id: string;
  question: string;
  patternId: string;
  settings: Record<string, unknown>;
  answer: string;
  steps: Step[];
  nodes: Record<string, GraphNode>;
  edges: Record<string, GraphEdge>;
  focus: string[];
  status: "streaming" | "done" | "error";
  error?: string;
  totals?: Totals;
}

export interface Health {
  neo4j: boolean;
  graph_loaded: boolean;
  api_key: boolean;
  main_model: string;
  fast_model: string;
}

export interface Stats {
  nodes: Record<string, number>;
  relationships_by_origin: Record<string, number>;
}
