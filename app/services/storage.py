"""
Storage service.

Handles persisting uploaded image bytes to disk under a per-user
directory structure. Abstracted behind a small interface so the
backing store can later be swapped for S3 / GCS / Azure Blob without
touching API or pipeline code.
"""
import uuid
from pathlib import Path

from app.core.config import get_settings

settings = get_settings()


class LocalImageStorage:
    """Local filesystem-backed storage for uploaded images."""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = Path(base_dir or settings.upload_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save(self, user_id: uuid.UUID, image_id: uuid.UUID, filename: str, content: bytes) -> str:
        """
        Save image bytes under uploads/<user_id>/<image_id>_<filename>
        and return the relative storage path.
        """
        user_dir = self.base_dir / str(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)

        safe_filename = filename.replace("/", "_").replace("\\", "_")
        stored_name = f"{image_id}_{safe_filename}"
        path = user_dir / stored_name

        with open(path, "wb") as f:
            f.write(content)

        return str(path)

    def resolve(self, storage_path: str) -> Path:
        return Path(storage_path)


image_storage = LocalImageStorage()
