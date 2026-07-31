#!/usr/bin/env python3
"""Scan a local folder for PDFs and run the full chunk + embed pipeline.

Usage (run from the backend/ directory):

    python -m scripts.ingest_local
    python -m scripts.ingest_local --folder /path/to/pdfs
    python -m scripts.ingest_local --force          # re-ingest already-ready docs
    python -m scripts.ingest_local --list           # show DB state without ingesting
    python -m scripts.ingest_local --reset          # wipe DB + uploads, then ingest fresh

The default folder is  <project_root>/data/documents/
Processed files are stored in  <project_root>/data/uploads/<uuid>/original.pdf
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

# ── path & env setup must happen BEFORE any app.* imports ────────────────────
_BACKEND_DIR = Path(__file__).resolve().parent.parent      # backend/
_PROJECT_ROOT = _BACKEND_DIR.parent                        # project root
_DEFAULT_DOCS_DIR = _PROJECT_ROOT / "data" / "documents"
_DEFAULT_UPLOADS_DIR = _PROJECT_ROOT / "data" / "uploads"

os.environ.setdefault("LOCAL_STORAGE_DIR", str(_DEFAULT_UPLOADS_DIR))

# Make `app` importable when running as a script from any cwd
sys.path.insert(0, str(_BACKEND_DIR))
# ─────────────────────────────────────────────────────────────────────────────

import shutil  # noqa: E402

import mlflow  # noqa: E402
from sqlalchemy import delete, select  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal, init_models  # noqa: E402
from app.models import Chunk, Document, DocumentStatus  # noqa: E402
from app.services.ingest import ingest_document  # noqa: E402
from app.services.storage import get_storage  # noqa: E402
from app.services.tracing import init_tracing  # noqa: E402


# ── helpers ───────────────────────────────────────────────────────────────────

def _title_from_stem(stem: str) -> str:
    return stem.replace("_", " ").replace("-", " ").title()


async def _list_db(session) -> None:
    result = await session.execute(select(Document).order_by(Document.created_at))
    docs = result.scalars().all()
    if not docs:
        print("  (no documents in database)")
        return
    print(f"  {'ID':<36}  {'Status':<12}  {'Pages':<6}  Filename")
    print("  " + "-" * 80)
    for d in docs:
        pages = str(d.page_count) if d.page_count is not None else "-"
        print(f"  {str(d.id):<36}  {d.status:<12}  {pages:<6}  {d.filename}")


async def _reset_db(session) -> None:
    """Wipe all chunks + documents and delete the uploads directory contents."""
    n_chunks = (await session.execute(select(Chunk))).scalars().all()
    n_docs = (await session.execute(select(Document))).scalars().all()
    print(f"  Deleting {len(n_chunks)} chunk(s) and {len(n_docs)} document row(s)...")
    await session.execute(delete(Chunk))
    await session.execute(delete(Document))
    await session.commit()

    if _DEFAULT_UPLOADS_DIR.exists():
        for child in _DEFAULT_UPLOADS_DIR.iterdir():
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        print(f"  Cleared upload directory: {_DEFAULT_UPLOADS_DIR}")
    print("  Reset complete.\n")


async def _ingest_folder(folder: Path, force: bool, list_only: bool, reset: bool) -> None:
    settings = get_settings()
    init_tracing(settings)
    storage = get_storage(settings)

    await init_models()

    async with SessionLocal() as session:
        if list_only:
            print("\nDocuments in database:")
            await _list_db(session)
            return

        if reset:
            print("\n[reset] wiping database and uploads...")
            await _reset_db(session)

        pdf_files = sorted(folder.glob("*.pdf"))
        if not pdf_files:
            print(f"\nNo PDF files found in: {folder}")
            print("Drop PDF files into that folder and re-run.")
            return

        print(f"\nScanning {folder}")
        print(f"Found {len(pdf_files)} PDF(s)\n")

        processed = skipped = failed = 0

        for pdf_path in pdf_files:
            result = await session.execute(
                select(Document).where(Document.filename == pdf_path.name)
            )
            existing = result.scalars().all()
            ready_docs = [d for d in existing if d.status == DocumentStatus.ready.value]

            if ready_docs and not force:
                doc = ready_docs[0]
                print(f"  [skip]    {pdf_path.name}  (ready, id={doc.id})")
                skipped += 1
                continue

            print(f"  [ingest]  {pdf_path.name} ...", end="", flush=True)

            try:
                pdf_bytes = pdf_path.read_bytes()
                doc_id, storage_uri = await storage.save_pdf(pdf_bytes, pdf_path.name)

                doc = Document(
                    id=doc_id,
                    title=_title_from_stem(pdf_path.stem),
                    filename=pdf_path.name,
                    status=DocumentStatus.pending.value,
                    storage_uri=storage_uri,
                )
                session.add(doc)
                await session.commit()

                await ingest_document(session, storage, doc_id, settings)

                await session.refresh(doc)
                pages = doc.page_count or "?"
                chunks = sum(1 for _ in await session.execute(
                    select(Document).where(Document.id == doc_id)
                ))
                print(f" done  ({pages} pages)")
                processed += 1

            except Exception as exc:
                print(f" FAILED: {exc}")
                failed += 1

        print(f"\nSummary: {processed} ingested, {skipped} skipped, {failed} failed")

        if processed or skipped:
            print("\nDocuments in database:")
            await _list_db(session)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest PDFs from a local folder into the vector database.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=_DEFAULT_DOCS_DIR,
        metavar="PATH",
        help=f"Directory to scan for PDFs (default: {_DEFAULT_DOCS_DIR})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-ingest documents that are already in 'ready' state",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_only",
        help="List documents currently in the database and exit",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Wipe all chunks + documents + uploaded files, then ingest from scratch. "
             "Use after changing EMBEDDING_BACKEND (mock→openai) or chunker settings.",
    )
    args = parser.parse_args()

    folder: Path = args.folder.resolve()

    if not args.list_only:
        if not folder.exists():
            print(f"Creating documents folder: {folder}")
            folder.mkdir(parents=True, exist_ok=True)
            print("Drop PDF files into that folder and re-run.")
            return

    asyncio.run(_ingest_folder(folder, force=args.force, list_only=args.list_only, reset=args.reset))
    # Traces export on a background queue — without this the process can exit first.
    mlflow.flush_trace_async_logging()


if __name__ == "__main__":
    main()
