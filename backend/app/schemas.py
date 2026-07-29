from pydantic import BaseModel, Field


class DocumentCreateResponse(BaseModel):
    id: str
    status: str


class DocumentOut(BaseModel):
    id: str
    title: str
    filename: str
    status: str
    page_count: int | None = None
    error_message: str | None = None


class ChunkPreview(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    page_start: int
    page_end: int
    text: str = Field(..., description="Excerpt for UI; may be truncated server-side")


class CitationItem(BaseModel):
    chunk_id: str
    document_id: str
    pages: str
    quote: str | None = None
    # None = no quote to check; True/False = quote verified as verbatim span
    # of the cited excerpt. Independent of the reference itself being valid.
    quote_verified: bool | None = None


class QueryRequest(BaseModel):
    question: str
    document_ids: list[str] | None = None


class QueryResponse(BaseModel):
    answer_markdown: str
    citations: list[CitationItem]
    retrieved_chunks: list[ChunkPreview]
    citation_warnings: list[str] = Field(default_factory=list)
