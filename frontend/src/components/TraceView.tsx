import { useState } from "react";
import { formatMs, formatTokens } from "../lib/chat";
import type { PatternInfo, Step, StepDetail } from "../lib/types";

interface Chunk {
  title: string;
  url: string;
  source: string;
  score: number;
  text: string;
  document_id: string;
}

function Detail({ detail }: { detail: StepDetail }) {
  const [expanded, setExpanded] = useState(false);
  const title = detail.title && <div className="detail-title">{detail.title}</div>;
  switch (detail.kind) {
    case "cypher":
      return (
        <div className="detail">
          {title ?? <div className="detail-title">Cypher</div>}
          <pre className="code cypher">{String(detail.data)}</pre>
        </div>
      );
    case "chunks": {
      const chunks = detail.data as Chunk[];
      return (
        <div className="detail">
          {title ?? <div className="detail-title">Retrieved chunks</div>}
          {chunks.length === 0 && <div className="muted">No chunks.</div>}
          {chunks.map((c, i) => (
            <div key={i} className="chunk">
              <div className="chunk-head">
                <span className="chunk-n">[{i + 1}]</span>
                <a href={c.url} target="_blank" rel="noreferrer">{c.title}</a>
                <span className={`badge src-${c.source}`}>{c.source}</span>
                <span className="score" title="cosine similarity">{c.score.toFixed(3)}</span>
              </div>
              <div className="chunk-text">{expanded ? c.text : c.text.slice(0, 260) + (c.text.length > 260 ? "…" : "")}</div>
            </div>
          ))}
          {chunks.some((c) => c.text.length > 260) && (
            <button className="link-btn" onClick={() => setExpanded(!expanded)}>{expanded ? "Show less" : "Show full text"}</button>
          )}
        </div>
      );
    }
    case "triples": {
      const lines = detail.data as string[];
      const shown = expanded ? lines : lines.slice(0, 12);
      return (
        <div className="detail">
          {title ?? <div className="detail-title">Graph relationships ({lines.length})</div>}
          <ul className="triples">
            {shown.map((t, i) => <li key={i}>{t}</li>)}
          </ul>
          {lines.length > 12 && (
            <button className="link-btn" onClick={() => setExpanded(!expanded)}>{expanded ? "Show less" : `Show all ${lines.length}`}</button>
          )}
        </div>
      );
    }
    case "route": {
      const d = detail.data as { route: string; reasoning: string; confidence: number };
      return (
        <div className="detail">
          {title}
          <div className="route-box">
            <span className="route-badge">{d.route}</span>
            <span className="muted">confidence {(d.confidence * 100).toFixed(0)}%</span>
            <div>{d.reasoning}</div>
          </div>
          <pre className="code">{JSON.stringify(d, null, 2)}</pre>
        </div>
      );
    }
    case "scratchpad": {
      const facts = detail.data as { fact: string; source: string }[];
      return (
        <div className="detail">
          <div className="detail-title">Scratchpad memory</div>
          <ol className="scratchpad">
            {facts.map((f, i) => (
              <li key={i}>{f.fact}{f.source && <span className="muted"> ({f.source})</span>}</li>
            ))}
          </ol>
        </div>
      );
    }
    case "error":
      return (
        <div className="detail">
          {title}
          <pre className="code error-text">{String(detail.data)}</pre>
        </div>
      );
    case "json": {
      const text = JSON.stringify(detail.data, null, 2);
      const long = text.length > 1200;
      return (
        <div className="detail">
          {title}
          <pre className="code">{expanded || !long ? text : text.slice(0, 1200) + "\n…"}</pre>
          {long && <button className="link-btn" onClick={() => setExpanded(!expanded)}>{expanded ? "Show less" : "Show all"}</button>}
        </div>
      );
    }
    default: {
      const text = String(detail.data);
      const long = text.length > 900;
      return (
        <div className="detail">
          {title}
          <pre className="code prose">{expanded || !long ? text : text.slice(0, 900) + "…"}</pre>
          {long && <button className="link-btn" onClick={() => setExpanded(!expanded)}>{expanded ? "Show less" : "Show all"}</button>}
        </div>
      );
    }
  }
}

function stageKind(pattern: PatternInfo, stageId: string): string {
  for (const column of pattern.columns) for (const s of column) if (s.id === stageId) return s.kind;
  return "logic";
}

export function StepRow({ step, pattern, defaultOpen }: { step: Step; pattern: PatternInfo; defaultOpen: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={`step kind-${stageKind(pattern, step.stage)} status-${step.status}`}>
      <button className="step-head" onClick={() => setOpen(!open)}>
        <span className="step-caret">{open ? "▾" : "▸"}</span>
        <span className="step-title">{step.title}</span>
        {step.summary && <span className="step-summary">{step.summary}</span>}
        <span className="step-metrics">
          {step.status === "running" ? <span className="spinner" /> : formatMs(step.duration_ms)}
          {step.llm_calls > 0 && (
            <span title="LLM tokens in / out"> · {formatTokens(step.tokens_in)}↑ {formatTokens(step.tokens_out)}↓</span>
          )}
        </span>
      </button>
      {open && step.details.length > 0 && (
        <div className="step-body">
          {step.details.map((d, i) => <Detail key={i} detail={d} />)}
        </div>
      )}
    </div>
  );
}

export default function TraceView({ steps, pattern, filter }: { steps: Step[]; pattern: PatternInfo; filter: string | null }) {
  const shown = filter ? steps.filter((s) => s.stage === filter) : steps;
  if (!steps.length) return <div className="muted small">Waiting for the first step…</div>;
  return (
    <div className="trace">
      {filter && <div className="muted small">Showing only steps of the selected stage ({shown.length}).</div>}
      {shown.map((s) => <StepRow key={s.id} step={s} pattern={pattern} defaultOpen={false} />)}
    </div>
  );
}
