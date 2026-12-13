import { useEffect, useMemo, useRef, useState } from "react";
import { DataSet, Network } from "vis-network/standalone";
import { fetchNeighbors } from "../lib/api";
import type { ChatMessage, GraphEdge, GraphNode } from "../lib/types";

export const LABEL_COLORS: Record<string, string> = {
  Person: "#3b82f6",
  Organization: "#f97316",
  Award: "#eab308",
  Concept: "#8b5cf6",
  Country: "#10b981",
  Paper: "#64748b",
};

const ORIGIN_DASH: Record<string, boolean> = { llm: true };

function visNode(node: GraphNode, focus: boolean) {
  const color = LABEL_COLORS[node.label] ?? "#94a3b8";
  const name = node.name.length > 34 ? node.name.slice(0, 32) + "…" : node.name;
  return {
    id: node.id,
    label: name,
    title: `${node.name} (${node.label})${node.description ? "\n" + node.description : ""}`,
    color: { background: color, border: focus ? "#0f172a" : color, highlight: { background: color, border: "#0f172a" } },
    borderWidth: focus ? 4 : 1,
    size: focus ? 20 : node.label === "Paper" ? 8 : 12,
    font: { size: focus ? 15 : 12, color: "#0f172a", strokeWidth: 3, strokeColor: "#ffffff" },
    shape: node.label === "Paper" ? "square" : "dot",
  };
}

function visEdge(edge: GraphEdge) {
  return {
    id: edge.id,
    from: edge.source,
    to: edge.target,
    label: edge.year ? `${edge.type} ${edge.year}` : edge.type,
    arrows: "to",
    dashes: ORIGIN_DASH[edge.origin ?? ""] ?? false,
    color: { color: edge.origin === "llm" ? "#a78bfa" : "#94a3b8", highlight: "#0f172a" },
    font: { size: 9, color: "#475569", strokeWidth: 2, strokeColor: "#ffffff", align: "middle" as const },
    smooth: { enabled: true, type: "continuous", roundness: 0.3 },
  };
}

export default function GraphPanel({ message }: { message: ChatMessage | null }) {
  const container = useRef<HTMLDivElement>(null);
  const network = useRef<Network | null>(null);
  const fitPending = useRef(false);
  const nodesDs = useRef(new DataSet<ReturnType<typeof visNode>>());
  const edgesDs = useRef(new DataSet<ReturnType<typeof visEdge>>());
  const [extra, setExtra] = useState<{ messageId: string | null; nodes: Record<string, GraphNode>; edges: Record<string, GraphEdge> }>(
    { messageId: null, nodes: {}, edges: {} },
  );
  const [picked, setPicked] = useState<GraphNode | null>(null);
  const [expanding, setExpanding] = useState(false);

  const extraForMessage = extra.messageId === message?.id ? extra : { nodes: {}, edges: {} };
  const allNodes = useMemo(() => ({ ...(message?.nodes ?? {}), ...extraForMessage.nodes }), [message?.nodes, extraForMessage.nodes]);
  const allEdges = useMemo(() => ({ ...(message?.edges ?? {}), ...extraForMessage.edges }), [message?.edges, extraForMessage.edges]);

  useEffect(() => {
    if (!container.current) return;
    network.current = new Network(
      container.current,
      { nodes: nodesDs.current, edges: edgesDs.current },
      {
        physics: { solver: "forceAtlas2Based", forceAtlas2Based: { gravitationalConstant: -60, springLength: 110 }, stabilization: { iterations: 150 } },
        interaction: { hover: true, tooltipDelay: 150 },
        layout: { improvedLayout: true },
      },
    );
    // Zoom to fit once the layout settles after new data arrives (not after the user drags or zooms).
    network.current.on("stabilized", () => {
      if (fitPending.current) {
        fitPending.current = false;
        network.current?.fit({ animation: { duration: 300, easingFunction: "easeInOutQuad" } });
      }
    });
    return () => network.current?.destroy();
  }, []);

  useEffect(() => {
    setPicked(null);
  }, [message?.id]);

  useEffect(() => {
    const net = network.current;
    if (!net) return;
    const handler = (params: { nodes: string[] }) => {
      const id = params.nodes[0];
      setPicked(id ? allNodes[id] ?? null : null);
    };
    net.on("click", handler);
    return () => net.off("click", handler);
  }, [allNodes]);

  useEffect(() => {
    const focus = new Set(message?.focus ?? []);
    const nodes = Object.values(allNodes);
    const edges = Object.values(allEdges).filter((e) => allNodes[e.source] && allNodes[e.target]);
    nodesDs.current.update(nodes.map((n) => visNode(n, focus.has(n.id))));
    const keepNodes = new Set(nodes.map((n) => n.id));
    nodesDs.current.remove(nodesDs.current.getIds().filter((id) => !keepNodes.has(String(id))));
    edgesDs.current.update(edges.map(visEdge));
    const keepEdges = new Set(edges.map((e) => e.id));
    edgesDs.current.remove(edgesDs.current.getIds().filter((id) => !keepEdges.has(String(id))));
    fitPending.current = true;
  }, [allNodes, allEdges, message?.focus]);

  const expand = async (node: GraphNode) => {
    if (!message) return;
    setExpanding(true);
    try {
      const data = await fetchNeighbors(node.id);
      setExtra((prev) => {
        const base = prev.messageId === message.id ? prev : { messageId: message.id, nodes: {}, edges: {} };
        return {
          messageId: message.id,
          nodes: { ...base.nodes, ...Object.fromEntries(data.nodes.map((n) => [n.id, n])) },
          edges: { ...base.edges, ...Object.fromEntries(data.edges.map((e) => [e.id, e])) },
        };
      });
    } finally {
      setExpanding(false);
    }
  };

  const nodeCount = Object.keys(allNodes).length;
  const edgeCount = Object.keys(allEdges).length;

  return (
    <aside className="graph-panel">
      <div className="graph-head">
        <h3>Retrieved subgraph</h3>
        <span className="muted small">{nodeCount} nodes · {edgeCount} edges</span>
      </div>
      <div className="graph-canvas">
        {/* vis-network owns this element and clears its children, so React must not render inside it. */}
        <div className="graph-network" ref={container} />
        {nodeCount === 0 && (
          <div className="graph-empty">
            {message
              ? message.status === "streaming"
                ? "Waiting for graph retrieval…"
                : "This answer did not touch the graph (vector search only), or the graph returned nothing."
              : "Ask a question: the nodes and relationships the pipeline retrieves will appear here."}
          </div>
        )}
      </div>
      {picked && (
        <div className="node-card">
          <div className="node-card-head">
            <span className="node-dot" style={{ background: LABEL_COLORS[picked.label] ?? "#94a3b8" }} />
            <strong>{picked.name}</strong>
            <span className="badge">{picked.label}</span>
          </div>
          {picked.description && <div className="small">{picked.description}</div>}
          <div className="muted small">
            id: {picked.id} · origin: {picked.origin ?? "?"} · {picked.source_document_ids?.length ?? 0} source documents
          </div>
          <button className="small-btn" disabled={expanding} onClick={() => expand(picked)}>
            {expanding ? "Expanding…" : "Expand neighbours"}
          </button>
        </div>
      )}
      <div className="legend">
        {Object.entries(LABEL_COLORS).map(([label, color]) => (
          <span key={label}><span className="node-dot" style={{ background: color }} />{label}</span>
        ))}
        <span><span className="edge-sample solid" />metadata edge</span>
        <span><span className="edge-sample dashed" />LLM-extracted edge</span>
        <span><span className="node-dot ring" />entry / focus node</span>
      </div>
    </aside>
  );
}
