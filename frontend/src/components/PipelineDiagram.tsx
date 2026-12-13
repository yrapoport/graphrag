import { Fragment } from "react";
import { formatMs } from "../lib/chat";
import type { ChatMessage, PatternInfo, Stage } from "../lib/types";

const KIND_LABEL: Record<string, string> = {
  input: "input",
  llm: "LLM",
  graph: "graph DB",
  vector: "vector",
  logic: "logic",
  output: "output",
};

type StageState = "idle" | "running" | "done" | "error" | "skipped";

function stageState(stage: Stage, message: ChatMessage | null): { state: StageState; ms: number; count: number } {
  if (!message) return { state: "idle", ms: 0, count: 0 };
  if (stage.kind === "input") return { state: "done", ms: 0, count: 0 };
  if (stage.kind === "output") {
    const state = message.status === "streaming" ? (message.answer ? "running" : "idle") : message.status === "error" ? "error" : "done";
    return { state, ms: 0, count: 0 };
  }
  const steps = message.steps.filter((s) => s.stage === stage.id);
  if (!steps.length) return { state: message.status === "streaming" ? "idle" : "skipped", ms: 0, count: 0 };
  const ms = steps.reduce((a, s) => a + s.duration_ms, 0);
  if (steps.some((s) => s.status === "running")) return { state: "running", ms, count: steps.length };
  if (steps.some((s) => s.status === "error")) return { state: "error", ms, count: steps.length };
  return { state: "done", ms, count: steps.length };
}

interface Props {
  pattern: PatternInfo;
  message: ChatMessage | null;
  activeStage: string | null;
  onStageClick: (stageId: string | null) => void;
}

export default function PipelineDiagram({ pattern, message, activeStage, onStageClick }: Props) {
  return (
    <div className="diagram-wrap">
      <div className="diagram">
        {pattern.columns.map((column, ci) => (
          <Fragment key={ci}>
            {ci > 0 && <div className="arrow" aria-hidden>→</div>}
            <div className={`diagram-col ${column.length > 1 ? "parallel" : ""}`}>
              {column.map((stage, si) => {
                if (stage.kind === "spacer") return <div key={si} className="stage spacer" />;
                const { state, ms, count } = stageState(stage, message);
                const clickable = !["input", "output"].includes(stage.kind);
                return (
                  <button
                    key={stage.id}
                    className={`stage kind-${stage.kind} state-${state} ${activeStage === stage.id ? "selected" : ""}`}
                    onClick={() => clickable && onStageClick(activeStage === stage.id ? null : stage.id)}
                    disabled={!clickable}
                  >
                    <span className="stage-kind">{KIND_LABEL[stage.kind]}</span>
                    <span className="stage-label">{stage.label}</span>
                    {(state === "done" || state === "running" || state === "error") && ms > 0 && (
                      <span className="stage-meta">
                        {formatMs(ms)}
                        {count > 1 ? ` · ×${count}` : ""}
                      </span>
                    )}
                    {stage.desc && <span className="tooltip">{stage.desc}</span>}
                  </button>
                );
              })}
            </div>
          </Fragment>
        ))}
      </div>
      <div className="diagram-legend">
        {pattern.id === "agentic" && <span className="loop-note">↺ Reason → Act → Observe repeats until the agent can answer</span>}
        {pattern.id === "router" && <span className="loop-note">Only the chosen route runs; the others stay dim</span>}
        <span className="hint">Hover a stage to see what it does · click it to filter the trace</span>
      </div>
    </div>
  );
}
