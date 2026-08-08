import logging
import uuid
from datetime import timedelta
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, RedirectResponse
from google.cloud import storage as gcs_storage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.deps import get_db
from app.models import Document, DocumentStatus
from app.schemas import DocumentCreateResponse, DocumentOut
from app.services.ingest import ingest_document
from app.services.storage import get_storage

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])

# Uploads are read fully into memory before they touch storage, so this bound is
# what stands between one request and the container's RSS.
# ponytail: whole-file read; stream to storage in chunks if PDFs outgrow this.
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@router.post("", response_model=DocumentCreateResponse)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_db),
) -> DocumentCreateResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")
    settings = get_settings()
    storage = get_storage(settings)
    # Read one byte past the limit rather than the whole file: checking the size
    # after an unbounded read would only report the OOM it was meant to prevent.
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"PDF exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    # The .pdf extension is caller-supplied; the header is what pypdf will act on.
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="File is not a PDF.")

    logger.info("upload received: filename='%s', size=%.1f KB", file.filename, len(data) / 1024)
    doc_id, storage_uri = await storage.save_pdf(data, file.filename)

    doc = Document(
        id=doc_id,
        title=file.filename.rsplit(".", 1)[0],
        filename=file.filename,
        status=DocumentStatus.pending.value,
        storage_uri=storage_uri,
    )
    session.add(doc)
    await session.commit()
    logger.info("document created: id=%s — dispatching background ingest", doc_id)

    from app.db import SessionLocal

    async def run() -> None:
        async with SessionLocal() as bg_session:
            st = get_storage(get_settings())
            await ingest_document(bg_session, st, doc_id, get_settings())

    background_tasks.add_task(run)
    return DocumentCreateResponse(id=str(doc_id), status=DocumentStatus.pending.value)


@router.get("", response_model=list[DocumentOut])
async def list_documents(session: AsyncSession = Depends(get_db)) -> list[DocumentOut]:
    result = await session.execute(select(Document).order_by(Document.created_at.desc()))
    docs = result.scalars().all()
    return [
        DocumentOut(
            id=str(d.id),
            title=d.title,
            filename=d.filename,
            status=d.status,
            page_count=d.page_count,
            error_message=d.error_message,
        )
        for d in docs
    ]


@router.get("/{document_id}", response_model=DocumentOut)
async def get_document(document_id: str, session: AsyncSession = Depends(get_db)) -> DocumentOut:
    try:
        uid = uuid.UUID(document_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="Invalid document id") from e
    doc = await session.get(Document, uid)
    if not doc:
        logger.warning("get_document: not found id=%s", document_id)
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentOut(
        id=str(doc.id),
        title=doc.title,
        filename=doc.filename,
        status=doc.status,
        page_count=doc.page_count,
        error_message=doc.error_message,
    )


@router.get("/{document_id}/pdf")
async def download_pdf(document_id: str, session: AsyncSession = Depends(get_db)):
    try:
        uid = uuid.UUID(document_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="Invalid document id") from e
    doc = await session.get(Document, uid)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    settings = get_settings()
    if doc.storage_uri.startswith("local://"):
        path = Path(doc.storage_uri.removeprefix("local://"))
        if not path.exists():
            raise HTTPException(status_code=404, detail="PDF file missing on disk")
        return FileResponse(path, media_type="application/pdf", filename=doc.filename)

    if doc.storage_uri.startswith("gcs://"):
        rest = doc.storage_uri.removeprefix("gcs://")
        bucket_name, _, blob_path = rest.partition("/")
        client = gcs_storage.Client(project=settings.google_cloud_project)
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        url = blob.generate_signed_url(expiration=timedelta(minutes=30), method="GET")
        return RedirectResponse(url)

    raise HTTPException(status_code=500, detail="Unknown storage URI scheme")
