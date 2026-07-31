export type DocumentOut = {
  id: string;
  title: string;
  filename: string;
  status: string;
  page_count: number | null;
  error_message: string | null;
};

export type ChunkPreview = {
  id: string;
  document_id: string;
  chunk_index: number;
  page_start: number;
  page_end: number;
  text: string;
};

export type CitationItem = {
  chunk_id: string;
  document_id: string;
  pages: string;
  quote: string | null;
  /** null = nothing to verify; false = quote is not a verbatim span of the cited excerpt. */
  quote_verified: boolean | null;
};

export type QueryResponse = {
  answer_markdown: string;
  citations: CitationItem[];
  retrieved_chunks: ChunkPreview[];
  citation_warnings: string[];
};

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/$/, "") ?? "";

const jsonHeaders = { Accept: "application/json" };

function api(path: string): string {
  return `${API_BASE}${path}`;
}

export async function listDocuments(): Promise<DocumentOut[]> {
  const r = await fetch(api("/documents"), { headers: jsonHeaders });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function uploadDocument(file: File): Promise<{ id: string; status: string }> {
  const fd = new FormData();
  fd.append("file", file);
  const r = await fetch(api("/documents"), { method: "POST", body: fd });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export async function getDocument(id: string): Promise<DocumentOut> {
  const r = await fetch(api(`/documents/${id}`), { headers: jsonHeaders });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

export function pdfUrl(documentId: string, page?: number): string {
  const base = api(`/documents/${documentId}/pdf`);
  if (page && page > 0) return `${base}#page=${page}`;
  return base;
}

export async function runQuery(question: string, documentIds: string[] | null): Promise<QueryResponse> {
  const r = await fetch(api("/query"), {
    method: "POST",
    headers: { "Content-Type": "application/json", ...jsonHeaders },
    body: JSON.stringify({ question, document_ids: documentIds && documentIds.length ? documentIds : null }),
  });
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

// ── Streaming ─────────────────────────────────────────────────────────────────

export type StreamEvent =
  | { type: "status"; message: string }
  | { type: "delta"; content: string }
  | { type: "done"; retrieved_chunks: ChunkPreview[]; citations: CitationItem[]; citation_warnings: string[] }
  | { type: "error"; message: string };

export async function streamQuery(
  question: string,
  documentIds: string[] | null,
  onEvent: (event: StreamEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const r = await fetch(api("/query/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, document_ids: documentIds && documentIds.length ? documentIds : null }),
    signal,
  });
  if (!r.ok) throw new Error(await r.text());

  const reader = r.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const line of lines) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6).trim();
      if (!payload) continue;
      try {
        onEvent(JSON.parse(payload) as StreamEvent);
      } catch {
        // ignore malformed lines
      }
    }
  }
}
