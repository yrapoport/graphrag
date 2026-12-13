import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchHealth, fetchPatterns, fetchStats, streamChat } from "./lib/api";
import { applyEvent, newMessage } from "./lib/chat";
import type { ChatMessage, Health, PatternInfo, Stats } from "./lib/types";
import Sidebar from "./components/Sidebar";
import Overview from "./components/Overview";
import PatternPage from "./components/PatternPage";
import GraphPanel from "./components/GraphPanel";

function pageFromHash(): string {
  const match = window.location.hash.match(/^#\/(.+)$/);
  return match ? decodeURIComponent(match[1]) : "overview";
}

export default function App() {
  const [patterns, setPatterns] = useState<PatternInfo[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [page, setPage] = useState<string>(pageFromHash);
  const [chats, setChats] = useState<Record<string, ChatMessage[]>>({});
  const [settings, setSettings] = useState<Record<string, Record<string, unknown>>>({});
  const [selected, setSelected] = useState<Record<string, string | null>>({});
  const controllers = useRef<Record<string, AbortController>>({});

  useEffect(() => {
    fetchPatterns()
      .then((list) => {
        setPatterns(list);
        setSettings(Object.fromEntries(list.map((p) => [p.id, Object.fromEntries(p.knobs.map((k) => [k.key, k.default]))])));
      })
      .catch((err) => setLoadError(`Cannot reach the API server: ${err.message}`));
    const refresh = () => {
      fetchHealth().then(setHealth).catch(() => setHealth(null));
      fetchStats().then(setStats).catch(() => setStats(null));
    };
    refresh();
    const timer = window.setInterval(refresh, 30000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const navigate = useCallback((target: string) => {
    window.location.hash = `#/${target}`;
  }, []);

  const pattern = patterns.find((p) => p.id === page) ?? null;
  const messages = pattern ? chats[pattern.id] ?? [] : [];
  const selectedId = pattern ? selected[pattern.id] ?? messages[messages.length - 1]?.id ?? null : null;
  const selectedMessage = useMemo(() => messages.find((m) => m.id === selectedId) ?? null, [messages, selectedId]);

  const updateMessage = useCallback((patternId: string, id: string, fn: (m: ChatMessage) => ChatMessage) => {
    setChats((prev) => ({
      ...prev,
      [patternId]: (prev[patternId] ?? []).map((m) => (m.id === id ? fn(m) : m)),
    }));
  }, []);

  const send = useCallback(
    async (patternId: string, question: string) => {
      const patternSettings = settings[patternId] ?? {};
      const message = newMessage(patternId, question, patternSettings);
      setChats((prev) => ({ ...prev, [patternId]: [...(prev[patternId] ?? []), message] }));
      setSelected((prev) => ({ ...prev, [patternId]: message.id }));
      const controller = new AbortController();
      controllers.current[message.id] = controller;
      try {
        await streamChat(patternId, question, patternSettings,
          (event) => updateMessage(patternId, message.id, (m) => applyEvent(m, event)), controller.signal);
      } catch (err) {
        const text = controller.signal.aborted ? "Stopped." : (err as Error).message;
        updateMessage(patternId, message.id, (m) => ({ ...m, status: "error", error: text }));
      } finally {
        delete controllers.current[message.id];
        updateMessage(patternId, message.id, (m) => (m.status === "streaming" ? { ...m, status: "done" } : m));
      }
    },
    [settings, updateMessage],
  );

  const stop = useCallback((id: string) => controllers.current[id]?.abort(), []);

  const clear = useCallback((patternId: string) => {
    setChats((prev) => ({ ...prev, [patternId]: [] }));
    setSelected((prev) => ({ ...prev, [patternId]: null }));
  }, []);

  return (
    <div className={`app ${pattern ? "with-graph" : ""}`}>
      <Sidebar patterns={patterns} page={page} onNavigate={navigate} health={health} stats={stats} chats={chats} />
      <main className="main">
        {loadError && <div className="banner error">{loadError}</div>}
        {health && !health.api_key && (
          <div className="banner warn">
            No Claude API key configured. Copy <code>config.example.yaml</code> to <code>config.yaml</code>, add your key and
            restart the server. Vector search still works; LLM steps will report an error.
          </div>
        )}
        {health && !health.graph_loaded && (
          <div className="banner warn">
            The knowledge graph is empty. Run <code>python -m graphrag_demo.ingest load</code> (prebuilt snapshot) or{" "}
            <code>python -m graphrag_demo.ingest all</code>.
          </div>
        )}
        {pattern ? (
          <PatternPage
            key={pattern.id}
            pattern={pattern}
            messages={messages}
            selected={selectedMessage}
            onSelect={(id) => setSelected((prev) => ({ ...prev, [pattern.id]: id }))}
            settings={settings[pattern.id] ?? {}}
            onSettings={(next) => setSettings((prev) => ({ ...prev, [pattern.id]: next }))}
            onSend={(q) => send(pattern.id, q)}
            onStop={stop}
            onClear={() => clear(pattern.id)}
            onNavigate={navigate}
          />
        ) : (
          <Overview patterns={patterns} chats={chats} stats={stats} onNavigate={navigate} />
        )}
      </main>
      {pattern && <GraphPanel message={selectedMessage} />}
    </div>
  );
}
