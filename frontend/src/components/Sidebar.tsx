import type { ChatMessage, Health, PatternInfo, Stats } from "../lib/types";

interface Props {
  patterns: PatternInfo[];
  page: string;
  onNavigate: (page: string) => void;
  health: Health | null;
  stats: Stats | null;
  chats: Record<string, ChatMessage[]>;
}

function Status({ ok, label }: { ok: boolean | undefined; label: string }) {
  return (
    <div className="status-row">
      <span className={`dot ${ok ? "ok" : ok === false ? "bad" : ""}`} />
      {label}
    </div>
  );
}

export default function Sidebar({ patterns, page, onNavigate, health, stats, chats }: Props) {
  const numbered = patterns.filter((p) => p.number !== null);
  const extras = patterns.filter((p) => p.number === null);
  const nodeTotal = stats ? Object.entries(stats.nodes).filter(([k]) => !["Chunk", "Document"].includes(k)).reduce((a, [, v]) => a + v, 0) : 0;
  const edgeTotal = stats ? Object.values(stats.relationships_by_origin).reduce((a, b) => a + b, 0) : 0;

  return (
    <aside className="sidebar">
      <button className="brand" onClick={() => onNavigate("overview")}>
        <span className="brand-mark">◆</span>
        <span>
          GraphRAG
          <small>Patterns Explorer</small>
        </span>
      </button>

      <nav>
        <button className={`nav-item ${page === "overview" ? "active" : ""}`} onClick={() => onNavigate("overview")}>
          <span className="nav-num">★</span>
          <span className="nav-label">Overview</span>
        </button>
        <div className="nav-section">The 6 patterns</div>
        {numbered.map((p) => (
          <button key={p.id} className={`nav-item ${page === p.id ? "active" : ""}`} onClick={() => onNavigate(p.id)}>
            <span className="nav-num">{p.number}</span>
            <span className="nav-label">{p.name}</span>
            {(chats[p.id]?.length ?? 0) > 0 && <span className="nav-count">{chats[p.id].length}</span>}
          </button>
        ))}
        <div className="nav-section">For comparison</div>
        {extras.map((p) => (
          <button key={p.id} className={`nav-item ${page === p.id ? "active" : ""}`} onClick={() => onNavigate(p.id)}>
            <span className="nav-num">◦</span>
            <span className="nav-label">{p.name.replace("Baseline: ", "")}</span>
            {(chats[p.id]?.length ?? 0) > 0 && <span className="nav-count">{chats[p.id].length}</span>}
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <Status ok={health?.neo4j} label="Neo4j" />
        <Status ok={health ? health.graph_loaded : undefined} label="Knowledge graph" />
        <Status ok={health?.api_key} label="Claude API key" />
        {stats && (
          <div className="stats">
            {nodeTotal.toLocaleString()} nodes · {edgeTotal.toLocaleString()} edges
            <br />
            {(stats.nodes.Chunk ?? 0).toLocaleString()} chunks · {(stats.nodes.Document ?? 0).toLocaleString()} docs
          </div>
        )}
        {health && (
          <div className="models">
            main: {health.main_model}
            <br />
            fast: {health.fast_model}
          </div>
        )}
      </div>
    </aside>
  );
}
