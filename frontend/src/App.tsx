import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  getDocument,
  listDocuments,
  pdfUrl,
  streamQuery,
  type CitationItem,
  type DocumentOut,
  type QueryResponse,
} from "./api";
import "./App.css";

type ChatTurn = {
  role: "user" | "assistant";
  content: string;
  meta?: QueryResponse;
  streaming?: boolean;
};

export default function App() {
  const [docs, setDocs] = useState<DocumentOut[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [question, setQuestion] = useState("");
  const [chat, setChat] = useState<ChatTurn[]>([]);
  const [busy, setBusy] = useState(false);
  const [streamStatus, setStreamStatus] = useState<string>("");
  const [lastMeta, setLastMeta] = useState<QueryResponse | null>(null);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const refreshDocs = useCallback(async () => {
    const d = await listDocuments();
    setDocs(d);
  }, []);

  useEffect(() => {
    refreshDocs().catch((e) => setError(String(e)));
  }, [refreshDocs]);

  const toggleDoc = (id: string) => {
    setSelectedDocIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  const filterLabel = useMemo(() => {
    if (!selectedDocIds.length) return "Searching all ready documents";
    return `Limiting search to ${selectedDocIds.length} document(s)`;
  }, [selectedDocIds]);

  const pollUntilReady = async (id: string) => {
    for (let i = 0; i < 120; i++) {
      const d = await getDocument(id);
      if (d.status === "ready" || d.status === "failed") return d;
      await new Promise((r) => setTimeout(r, 1000));
    }
    return getDocument(id);
  };

  const onUpload = async (f: File | null) => {
    if (!f) return;
    setUploadBusy(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("file", f);
      const r = await fetch("/documents", { method: "POST", body: fd });
      if (!r.ok) throw new Error(await r.text());
      const { id } = await r.json() as { id: string; status: string };
      await pollUntilReady(id);
      await refreshDocs();
    } catch (e) {
      setError(String(e));
    } finally {
      setUploadBusy(false);
    }
  };

  const onAsk = async () => {
    const q = question.trim();
    if (!q || busy) return;

    // Cancel any in-flight stream
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setBusy(true);
    setError(null);
    setStreamStatus("");
    setQuestion("");

    setChat((c) => [
      ...c,
      { role: "user", content: q },
      { role: "assistant", content: "", streaming: true },
    ]);

    try {
      await streamQuery(
        q,
        selectedDocIds.length ? selectedDocIds : null,
        (event) => {
          if (event.type === "status") {
            setStreamStatus(event.message);
          } else if (event.type === "delta") {
            setStreamStatus("");
            setChat((c) => {
              const updated = [...c];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = { ...last, content: last.content + event.content };
              }
              return updated;
            });
          } else if (event.type === "done") {
            const meta: QueryResponse = {
              answer_markdown: "",
              citations: event.citations,
              retrieved_chunks: event.retrieved_chunks,
              citation_warnings: event.citation_warnings,
            };
            setLastMeta(meta);
            setStreamStatus("");
            setChat((c) => {
              const updated = [...c];
              const last = updated[updated.length - 1];
              if (last?.role === "assistant") {
                updated[updated.length - 1] = { ...last, meta, streaming: false };
              }
              return updated;
            });
          } else if (event.type === "error") {
            setError(event.message);
          }
        },
        controller.signal,
      );
    } catch (e) {
      if ((e as Error).name !== "AbortError") {
        const msg = String(e);
        setError(msg);
        setChat((c) => {
          const updated = [...c];
          const last = updated[updated.length - 1];
          if (last?.role === "assistant") {
            updated[updated.length - 1] = {
              ...last,
              content: last.content || `**Error:** ${msg}`,
              streaming: false,
            };
          }
          return updated;
        });
      }
    } finally {
      setBusy(false);
      setStreamStatus("");
      setChat((c) => {
        const updated = [...c];
        const last = updated[updated.length - 1];
        if (last?.role === "assistant" && last.streaming) {
          updated[updated.length - 1] = { ...last, streaming: false };
        }
        return updated;
      });
    }
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      void onAsk();
    }
  };

  return (
    <div className="layout">
      <header className="header">
        <div>
          <h1>Legal Research RAG</h1>
          <p className="muted">Research assistant — not legal advice.</p>
        </div>
        <label className="upload">
          <input
            type="file"
            accept="application/pdf"
            disabled={uploadBusy}
            onChange={(e) => void onUpload(e.target.files?.[0] ?? null)}
          />
          {uploadBusy ? "Uploading…" : "Upload PDF"}
        </label>
      </header>

      {error && <div className="banner error">{error}</div>}

      <div className="grid">
        <section className="panel">
          <h2>Documents</h2>
          <p className="muted small">{filterLabel}</p>
          <ul className="doclist">
            {docs.map((d) => (
              <li key={d.id} className="docrow">
                <label className="check">
                  <input
                    type="checkbox"
                    checked={selectedDocIds.includes(d.id)}
                    onChange={() => toggleDoc(d.id)}
                    disabled={d.status !== "ready"}
                  />
                  <span className={`status ${d.status}`}>{d.status}</span>
                  <span className="title">{d.title}</span>
                  {d.page_count != null && <span className="muted small">{d.page_count} pp.</span>}
                </label>
                <div className="actions">
                  <a href={pdfUrl(d.id)} target="_blank" rel="noreferrer">
                    PDF
                  </a>
                </div>
                {d.error_message && <div className="err small">{d.error_message}</div>}
              </li>
            ))}
          </ul>

          <h2>Question</h2>
          <textarea
            className="q"
            rows={4}
            value={question}
            disabled={busy}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="Ask a question grounded in your uploaded materials… (⌘↵ to send)"
          />
          <button className="primary" disabled={busy} onClick={() => void onAsk()}>
            {busy ? "Thinking…" : "Ask"}
          </button>
        </section>

        <section className="panel main">
          <h2>Answer</h2>
          <div className="chat">
            {chat.map((m, i) => (
              <div key={i} className={`msg ${m.role}`}>
                {m.role === "user" ? (
                  <p>{m.content}</p>
                ) : (
                  <>
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                    {m.streaming && !m.content && streamStatus && (
                      <p className="stream-status muted small">{streamStatus}</p>
                    )}
                    {m.streaming && <span className="cursor" aria-hidden />}
                    {m.meta && <CitationBar citations={m.meta.citations} />}
                    {m.meta?.citation_warnings?.length ? (
                      <div className="warn small">{m.meta.citation_warnings.join(" ")}</div>
                    ) : null}
                  </>
                )}
              </div>
            ))}
          </div>
        </section>

        <aside className="panel side">
          <h2>Retrieved excerpts</h2>
          <p className="muted small">Chunks used for retrieval (may be broader than the model context).</p>
          <div className="chunks">
            {(lastMeta?.retrieved_chunks ?? []).map((c) => (
              <article key={c.id} className="chunk">
                <div className="chunkhdr">
                  <span>
                    p.{c.page_start}
                    {c.page_end !== c.page_start ? `–${c.page_end}` : ""}
                  </span>
                  <a href={pdfUrl(c.document_id, c.page_start)} target="_blank" rel="noreferrer">
                    open PDF
                  </a>
                </div>
                <pre>{c.text}</pre>
              </article>
            ))}
            {!lastMeta?.retrieved_chunks?.length && <p className="muted small">No retrieval yet.</p>}
          </div>
        </aside>
      </div>
    </div>
  );
}

function CitationBar({ citations }: { citations: CitationItem[] }) {
  if (!citations.length) return null;
  return (
    <div className="cites">
      <span className="muted small">Citations:</span>
      <div className="chips">
        {citations.map((c, idx) => {
          const page = parsePageStart(c.pages);
          const href = c.document_id ? pdfUrl(c.document_id, page) : "#";
          return (
            <a key={`${c.chunk_id}-${idx}`} className="chip" href={href} target="_blank" rel="noreferrer" title={c.quote ?? ""}>
              {c.document_id ? "Doc" : "Chunk"} · p.{c.pages || "?"}
            </a>
          );
        })}
      </div>
    </div>
  );
}

function parsePageStart(pages: string): number | undefined {
  const m = /^(\d+)/.exec(pages.trim());
  if (!m) return undefined;
  const n = Number(m[1]);
  return Number.isFinite(n) && n > 0 ? n : undefined;
}
