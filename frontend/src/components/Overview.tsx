import { formatMs, formatTokens } from "../lib/chat";
import type { ChatMessage, PatternInfo, Stats } from "../lib/types";

interface Props {
  patterns: PatternInfo[];
  chats: Record<string, ChatMessage[]>;
  stats: Stats | null;
  onNavigate: (page: string) => void;
}

const COMPARISON: Record<string, { flow: string; latency: string; tokens: string; aggregations: string; best: string }> = {
  text2cypher: { flow: "LLM → Cypher → graph DB → formatter", latency: "Low", tokens: "Low", aggregations: "Yes, natively", best: "Exact facts, counts, shortest paths" },
  parallel_hybrid: { flow: "Vector ∥ graph → merged context", latency: "Medium (the slower of the two)", tokens: "High", aggregations: "Partially", best: "Unpredictable mix of questions" },
  graph_first: { flow: "Graph → document-id filter → vector", latency: "Medium (sequential)", tokens: "Low", aggregations: "No", best: "Entity-centric document search" },
  vector_first: { flow: "Vector → entities → graph expansion", latency: "Medium–high (sequential)", tokens: "Medium–high", aggregations: "No", best: "Fuzzy, exploratory questions" },
  router: { flow: "Classifier → one of the pipelines", latency: "Chosen pipeline + small overhead", tokens: "Varies by route", aggregations: "Via the Cypher route", best: "User-facing chatbots" },
  agentic: { flow: "Reason → act (graph / vector) → observe, repeated", latency: "High (many LLM calls)", tokens: "High, unbounded", aggregations: "Yes, via Cypher tool", best: "Offline deep research" },
};

const PILLARS = [
  { title: "Information extraction", text: "An LLM performs named-entity recognition and relationship extraction against a fixed ontology. Here: Claude Haiku with structured outputs over Wikipedia text, plus metadata from Wikidata and arXiv." },
  { title: "Graph storage", text: "Nodes and edges live in Neo4j and are queried with Cypher. Node embeddings enable similarity search when exact matching fails." },
  { title: "Retrieval", text: "How a question interacts with the graph. This is where the six patterns differ." },
  { title: "Generation", text: "The retrieved graph data and text are injected into Claude's context to produce a grounded answer." },
];

export default function Overview({ patterns, chats, stats, onNavigate }: Props) {
  const measured = patterns
    .map((p) => {
      const done = (chats[p.id] ?? []).filter((m) => m.status === "done" && m.totals);
      if (!done.length) return null;
      const avg = (f: (m: ChatMessage) => number) => done.reduce((a, m) => a + f(m), 0) / done.length;
      return {
        pattern: p,
        runs: done.length,
        ms: avg((m) => m.totals!.duration_ms),
        tin: avg((m) => m.totals!.tokens_in),
        tout: avg((m) => m.totals!.tokens_out),
        calls: avg((m) => m.totals!.llm_calls),
      };
    })
    .filter(Boolean) as { pattern: PatternInfo; runs: number; ms: number; tin: number; tout: number; calls: number }[];

  return (
    <div className="overview">
      <h1>GraphRAG: six architectural patterns, hands-on</h1>
      <p className="lead">
        Standard vector RAG sees a flat world of text chunks. It answers explicit, local questions well, but it struggles
        with questions that need <em>global context</em>, <em>multi-hop reasoning</em> or <em>aggregation across documents</em>.
        GraphRAG adds a knowledge graph (entities as nodes, relationships as edges) to the retrieval pipeline. This app
        implements the six patterns from{" "}
        <a href="https://towardsdatascience.com/graphrag-a-practitioners-guide-to-6-advanced-architectural-patterns/" target="_blank" rel="noreferrer">
          “GraphRAG: A Practitioner’s Guide to 6 Advanced Architectural Patterns”
        </a>{" "}
        (Partha Sarkar, Towards Data Science) on one shared dataset, so you can compare them side by side.
      </p>

      <h2>The four pillars of every GraphRAG pipeline</h2>
      <div className="pillars">
        {PILLARS.map((p, i) => (
          <div key={p.title} className="card pillar">
            <div className="pillar-n">{i + 1}</div>
            <h4>{p.title}</h4>
            <p>{p.text}</p>
          </div>
        ))}
      </div>

      <h2>The patterns at a glance</h2>
      <div className="table-wrap">
        <table className="compare">
          <thead>
            <tr><th>#</th><th>Pattern</th><th>Retrieval flow</th><th>Latency</th><th>Token cost</th><th>Aggregations</th><th>Best for</th></tr>
          </thead>
          <tbody>
            {patterns.filter((p) => p.number !== null).map((p) => {
              const c = COMPARISON[p.id];
              return (
                <tr key={p.id} onClick={() => onNavigate(p.id)} className="clickable">
                  <td className="num">{p.number}</td>
                  <td><strong>{p.name}</strong><div className="muted small">{p.tagline}</div></td>
                  <td>{c?.flow}</td><td>{c?.latency}</td><td>{c?.tokens}</td><td>{c?.aggregations}</td><td>{c?.best}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {measured.length > 0 && (
        <>
          <h2>Measured in this session</h2>
          <p className="muted">Averages over your completed questions. Ask the same question in several patterns to compare.</p>
          <div className="table-wrap">
            <table className="compare">
              <thead><tr><th>Pattern</th><th>Runs</th><th>Avg. time</th><th>Avg. LLM calls</th><th>Avg. tokens in</th><th>Avg. tokens out</th></tr></thead>
              <tbody>
                {measured.map((m) => (
                  <tr key={m.pattern.id} onClick={() => onNavigate(m.pattern.id)} className="clickable">
                    <td>{m.pattern.name}</td><td className="num">{m.runs}</td><td className="num">{formatMs(m.ms)}</td>
                    <td className="num">{m.calls.toFixed(1)}</td><td className="num">{formatTokens(Math.round(m.tin))}</td>
                    <td className="num">{formatTokens(Math.round(m.tout))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}

      <h2>The dataset</h2>
      <p>
        One domain, three public sources, each picked for the patterns it shows best: <strong>Turing Award laureates and the
        history of computing</strong>.
      </p>
      <div className="sources">
        <div className="card">
          <h4>Wikidata (SPARQL)</h4>
          <p>Laureates, award years, employers, universities, citizenship, fields, and doctoral advisor chains. Clean,
            structured facts with no LLM involved: the backbone for Text-to-Cypher.</p>
        </div>
        <div className="card">
          <h4>Wikipedia (MediaWiki API)</h4>
          <p>Laureate biographies and pages on key concepts and institutions. Chunked and embedded for vector search, and
            run through Claude for dense entity and relationship extraction (dashed edges in the graph).</p>
        </div>
        <div className="card">
          <h4>arXiv (API)</h4>
          <p>Paper abstracts by laureates who publish there. Authors, papers and subject categories form a sparse,
            metadata-only graph: ideal for Graph-First filtering.</p>
        </div>
      </div>
      {stats && (
        <p className="muted small">
          Loaded: {Object.entries(stats.nodes).map(([k, v]) => `${v.toLocaleString()} ${k}`).join(" · ")}. Relationships by
          origin: {Object.entries(stats.relationships_by_origin).map(([k, v]) => `${k} ${v.toLocaleString()}`).join(" · ")}.
        </p>
      )}

      <h2>How to use this app</h2>
      <ol className="how">
        <li>Pick a pattern on the left. Read the pipeline diagram and the “How it works” tab.</li>
        <li>Click a sample question. <span className="sample strength inline">✓ green</span> ones play to the pattern’s strengths,{" "}
          <span className="sample weakness inline">⚠ amber</span> ones expose its weaknesses.</li>
        <li>Watch the diagram light up stage by stage, expand the pipeline trace to see the Cypher, chunks, prompts and
          token counts, and explore the retrieved subgraph on the right (click a node to expand it).</li>
        <li>Open “pattern settings” to change the knobs (few-shot on/off, hops, sparse vs dense graph, forced routes…) and
          ask again.</li>
      </ol>
      <button className="cta" onClick={() => onNavigate(patterns[0]?.id ?? "overview")}>Start with Pattern 1 →</button>
    </div>
  );
}
