import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { formatMs, formatTokens } from "../lib/chat";
import type { ChatMessage, Knob, PatternInfo } from "../lib/types";
import PipelineDiagram from "./PipelineDiagram";
import TraceView from "./TraceView";

interface Props {
  pattern: PatternInfo;
  messages: ChatMessage[];
  selected: ChatMessage | null;
  onSelect: (id: string) => void;
  settings: Record<string, unknown>;
  onSettings: (next: Record<string, unknown>) => void;
  onSend: (question: string) => void;
  onStop: (id: string) => void;
  onClear: () => void;
  onNavigate: (page: string) => void;
}

type LearnTab = "how" | "tradeoffs" | "when";

function LearnPanel({ pattern }: { pattern: PatternInfo }) {
  const [tab, setTab] = useState<LearnTab>("how");
  const [open, setOpen] = useState(true);
  const pick = (t: LearnTab) => { setTab(t); setOpen(true); };
  return (
    <section className={`learn card ${open ? "" : "collapsed"}`}>
      <div className="tabs">
        <button className={open && tab === "how" ? "active" : ""} onClick={() => pick("how")}>How it works</button>
        <button className={open && tab === "tradeoffs" ? "active" : ""} onClick={() => pick("tradeoffs")}>Pros &amp; cons</button>
        <button className={open && tab === "when" ? "active" : ""} onClick={() => pick("when")}>When to use it</button>
        <button className="link-btn collapse-btn" onClick={() => setOpen(!open)}>{open ? "Collapse" : "Expand"}</button>
      </div>
      {!open ? null : tab === "how" && (
        <ol className="how">
          {pattern.how_it_works.map((item) => (
            <li key={item.title}><strong>{item.title}.</strong> {item.text}</li>
          ))}
        </ol>
      )}
      {open && tab === "tradeoffs" && (
        <div className="tradeoffs">
          <div>
            <h4 className="pro">Pros</h4>
            {pattern.pros.map((p) => <p key={p.title}><strong>{p.title}:</strong> {p.text}</p>)}
          </div>
          <div>
            <h4 className="con">Cons</h4>
            {pattern.cons.map((p) => <p key={p.title}><strong>{p.title}:</strong> {p.text}</p>)}
          </div>
        </div>
      )}
      {open && tab === "when" && <p className="when">{pattern.when_to_use}</p>}
    </section>
  );
}

function KnobControl({ knob, value, onChange }: { knob: Knob; value: unknown; onChange: (v: unknown) => void }) {
  if (knob.type === "bool") {
    return (
      <label className="knob knob-bool" title={knob.help}>
        <input type="checkbox" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} />
        <span>{knob.label}</span>
      </label>
    );
  }
  if (knob.type === "select") {
    return (
      <label className="knob" title={knob.help}>
        <span>{knob.label}</span>
        <select value={String(value)} onChange={(e) => onChange(e.target.value)}>
          {knob.options?.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      </label>
    );
  }
  return (
    <label className="knob" title={knob.help}>
      <span>{knob.label}: <strong>{String(value)}</strong></span>
      <input type="range" min={knob.min ?? 1} max={knob.max ?? 10} value={Number(value)}
        onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

function MessageView({ message, pattern, selected, onSelect, onStop }: {
  message: ChatMessage; pattern: PatternInfo; selected: boolean; onSelect: () => void; onStop: () => void;
}) {
  const [showTrace, setShowTrace] = useState(true);
  const settingsText = Object.entries(message.settings).map(([k, v]) => `${k}=${String(v)}`).join(", ");
  return (
    <div className={`message ${selected ? "selected" : ""}`} onClick={onSelect}>
      <div className="question">
        <span className="q-mark">Q</span>
        <div>
          <div>{message.question}</div>
          {settingsText && <div className="muted small">{settingsText}</div>}
        </div>
      </div>
      <div className="answer">
        {message.answer ? (
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.answer}</ReactMarkdown>
        ) : message.status === "streaming" ? (
          <div className="muted"><span className="spinner" /> Retrieving…</div>
        ) : null}
        {message.status === "error" && <div className="error-box">{message.error}</div>}
      </div>
      <div className="metrics">
        {message.status === "streaming" && (
          <button className="link-btn" onClick={(e) => { e.stopPropagation(); onStop(); }}>■ Stop</button>
        )}
        {message.totals && (
          <>
            <span title="Total time">⏱ {formatMs(message.totals.duration_ms)}</span>
            <span title="LLM calls">🤖 {message.totals.llm_calls} LLM calls</span>
            <span title="Input tokens (prompt + context)">↑ {formatTokens(message.totals.tokens_in)} tokens in</span>
            <span title="Output tokens">↓ {formatTokens(message.totals.tokens_out)} out</span>
            <span title="Pipeline steps">{message.totals.steps} steps</span>
          </>
        )}
        <button className="link-btn right" onClick={(e) => { e.stopPropagation(); setShowTrace(!showTrace); }}>
          {showTrace ? "Hide" : "Show"} pipeline trace ({message.steps.length})
        </button>
      </div>
      {showTrace && selected && <TraceView steps={message.steps} pattern={pattern} filter={null} />}
      {showTrace && !selected && <div className="muted small">Select this message to see its trace and graph.</div>}
    </div>
  );
}

export default function PatternPage(props: Props) {
  const { pattern, messages, selected, onSelect, settings, onSettings, onSend, onStop, onClear } = props;
  const [input, setInput] = useState("");
  const [stageFilter, setStageFilter] = useState<string | null>(null);
  const [showKnobs, setShowKnobs] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);
  const busy = messages.some((m) => m.status === "streaming");

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length]);

  const submit = (text: string) => {
    const q = text.trim();
    if (!q || busy) return;
    onSend(q);
    setInput("");
    setStageFilter(null);
  };

  return (
    <div className="pattern-page">
      <header className="pattern-header">
        <div className="pattern-number">{pattern.number ?? "B"}</div>
        <div>
          <h1>{pattern.name}</h1>
          <p className="tagline">{pattern.tagline}</p>
        </div>
      </header>
      <p className="summary">{pattern.summary}</p>

      <PipelineDiagram pattern={pattern} message={selected} activeStage={stageFilter} onStageClick={setStageFilter} />
      {stageFilter && selected && (
        <section className="card stage-filter">
          <div className="card-title">
            Steps for stage “{pattern.columns.flat().find((s) => s.id === stageFilter)?.label}”
            <button className="link-btn right" onClick={() => setStageFilter(null)}>✕ Clear</button>
          </div>
          <TraceView steps={selected.steps} pattern={pattern} filter={stageFilter} />
        </section>
      )}

      <LearnPanel pattern={pattern} />

      <section className="chat">
        <div className="chat-head">
          <h3>Try it</h3>
          {messages.length > 0 && <button className="link-btn" onClick={onClear}>Clear chat</button>}
        </div>
        {messages.length === 0 && (
          <div className="empty-chat">
            Ask a question about Turing Award laureates, their work and institutions, or pick a sample below. Green samples
            play to this pattern’s strengths; amber ones expose its weaknesses. Each answer comes with the full pipeline
            trace, and the retrieved subgraph appears on the right.
          </div>
        )}
        {messages.map((m) => (
          <MessageView key={m.id} message={m} pattern={pattern} selected={selected?.id === m.id}
            onSelect={() => onSelect(m.id)} onStop={() => onStop(m.id)} />
        ))}
        <div ref={bottomRef} />

        <div className={`composer card ${messages.length > 0 ? "compact" : ""}`}>
          <div className="samples">
            {pattern.samples.map((s) => (
              <button key={s.question} className={`sample ${s.kind}`} title={s.why} disabled={busy} onClick={() => submit(s.question)}>
                {s.kind === "strength" ? "✓" : "⚠"} {s.question}
              </button>
            ))}
          </div>
          <form className="input-row" onSubmit={(e) => { e.preventDefault(); submit(input); }}>
            <textarea
              value={input}
              placeholder={`Ask with ${pattern.name.split(" (")[0]}…`}
              rows={2}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(input); } }}
            />
            <button type="submit" className="send" disabled={busy || !input.trim()}>{busy ? "Running…" : "Ask"}</button>
          </form>
          {pattern.knobs.length > 0 && (
            <div className="knobs-wrap">
              <button className="link-btn" onClick={() => setShowKnobs(!showKnobs)}>
                ⚙ {showKnobs ? "Hide" : "Show"} pattern settings ({pattern.knobs.length})
              </button>
              {showKnobs && (
                <div className="knobs">
                  {pattern.knobs.map((k) => (
                    <div key={k.key} className="knob-cell">
                      <KnobControl knob={k} value={settings[k.key] ?? k.default}
                        onChange={(v) => onSettings({ ...settings, [k.key]: v })} />
                      <div className="knob-help">{k.help}</div>
                    </div>
                  ))}
                  <button className="link-btn" onClick={() => onSettings(Object.fromEntries(pattern.knobs.map((k) => [k.key, k.default])))}>
                    Reset to defaults
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
