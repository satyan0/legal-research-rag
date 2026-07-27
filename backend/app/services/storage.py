import uuid
from abc import ABC, abstractmethod
from pathlib import Path

from google.cloud import storage as gcs_storage

from app.config import Settings


class BlobStorage(ABC):
    @abstractmethod
    async def save_pdf(self, data: bytes, filename: str) -> tuple[uuid.UUID, str]:
        """Returns (document_id, storage_uri)."""
        ...

    @abstractmethod
    async def read_pdf(self, storage_uri: str) -> bytes:
        ...

    @abstractmethod
    def public_or_download_path(self, document_id: uuid.UUID) -> str:
        """URI/path for logging or internal use."""
        ...


class LocalBlobStorage(BlobStorage):
    def __init__(self, settings: Settings) -> None:
        self.root = Path(settings.local_storage_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    async def save_pdf(self, data: bytes, filename: str) -> tuple[uuid.UUID, str]:
        doc_id = uuid.uuid4()
        dest_dir = self.root / str(doc_id)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "original.pdf"
        dest.write_bytes(data)
        uri = f"local://{dest}"
        return doc_id, uri

    async def read_pdf(self, storage_uri: str) -> bytes:
        path = Path(storage_uri.removeprefix("local://"))
        return path.read_bytes()

    def public_or_download_path(self, document_id: uuid.UUID) -> str:
        return f"local://{self.root / str(document_id) / 'original.pdf'}"


class GcsBlobStorage(BlobStorage):
    def __init__(self, settings: Settings) -> None:
        if not settings.gcs_bucket:
            raise ValueError("GCS_BUCKET is required for gcs storage backend")
        self.bucket_name = settings.gcs_bucket
        self.client = gcs_storage.Client(project=settings.google_cloud_project)
        self.bucket = self.client.bucket(self.bucket_name)

    async def save_pdf(self, data: bytes, filename: str) -> tuple[uuid.UUID, str]:
        doc_id = uuid.uuid4()
        blob_name = f"documents/{doc_id}/original.pdf"
        blob = self.bucket.blob(blob_name)
        blob.upload_from_string(data, content_type="application/pdf")
        uri = f"gcs://{self.bucket_name}/{blob_name}"
        return doc_id, uri

    async def read_pdf(self, storage_uri: str) -> bytes:
        # gcs://bucket/path
        rest = storage_uri.removeprefix("gcs://")
        bucket_name, _, blob_path = rest.partition("/")
        bucket = self.client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        return blob.download_as_bytes()

    def public_or_download_path(self, document_id: uuid.UUID) -> str:
        return f"gcs://{self.bucket_name}/documents/{document_id}/original.pdf"


def get_storage(settings: Settings) -> BlobStorage:
    if settings.storage_backend == "gcs":
        return GcsBlobStorage(settings)
    return LocalBlobStorage(settings)
