"""A small JSON file that remembers which documents were uploaded.

ChromaDB stores the chunks; this registry stores the document-level facts
(name, upload date, status, content hash) that the UI needs. It is written
atomically so a crash cannot leave a half-written file.
"""

import json
import os
import threading
from pathlib import Path

from pydantic import ValidationError

from config import settings
from schemas.documents import DocumentInfo
from services.json_backup import set_aside_damaged


SHARED = "shared"  # the owner of documents that the admin shares with everyone


class DocumentRecord(DocumentInfo):
    """A DocumentInfo plus internal fields that are never sent to the browser."""

    owner_id: str = "local"  # the account it belongs to ("local": from before accounts)
    content_hash: str
    stored_filename: str
    # The chunk settings used when this document was last indexed (None = unknown).
    indexed_chunk_size: int | None = None
    indexed_chunk_overlap: int | None = None
    # The embedding model and vector size used then (None = unknown).
    indexed_embedding_model: str | None = None
    indexed_embedding_dimensions: int | None = None
    # How the text was read and split then (see INDEX_VERSION in text_splitter.py).
    index_version: int = 1

    @property
    def searchable_now(self) -> bool:
        """False if it was indexed with another embedding model than the one in use: the
        question's vector cannot be compared with its vectors until it is re-indexed."""
        return self.indexed_embedding_model is None or (
            self.indexed_embedding_model,
            self.indexed_embedding_dimensions,
        ) == (settings.active_embedding_model, settings.active_embedding_dimensions)


class DocumentRegistry:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._records: dict[str, DocumentRecord] | None = None

    # --- persistence -------------------------------------------------------

    def _load(self) -> dict[str, DocumentRecord]:
        if self._records is None:
            records: dict[str, DocumentRecord] = {}
            if self._path.exists():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    for item in raw:
                        records[item["id"]] = DocumentRecord.model_validate(item)
                except (ValueError, KeyError, TypeError, ValidationError):
                    # A damaged registry should not stop the app from starting,
                    # but keep the file so it can be recovered.
                    set_aside_damaged(self._path)
                    records = {}
            self._records = records
        return self._records

    def _save(self) -> None:
        records = self._load()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._path.with_suffix(".tmp")
        temp.write_text(
            json.dumps([r.model_dump() for r in records.values()], indent=2),
            encoding="utf-8",
        )
        os.replace(temp, self._path)

    # --- queries -----------------------------------------------------------

    # With `owner_id`, only that user's documents are seen. Routes must always pass it.

    def list(self, owner_id: str | None = None) -> list[DocumentRecord]:
        with self._lock:
            records = [r for r in self._load().values() if owner_id in (None, r.owner_id)]
            return sorted(records, key=lambda r: r.uploaded_at, reverse=True)

    def get(self, document_id: str, owner_id: str | None = None) -> DocumentRecord | None:
        with self._lock:
            record = self._load().get(document_id)
            return record if record and owner_id in (None, record.owner_id) else None

    # Shared documents can be read by everyone, but only changed in routes/admin.py.

    def readable(self, user_id: str) -> list[DocumentRecord]:
        """The user's own documents, then the shared ones."""
        return [*self.list(user_id), *self.list(SHARED)]

    def get_readable(self, document_id: str, user_id: str) -> DocumentRecord | None:
        return self.get(document_id, user_id) or self.get(document_id, SHARED)

    def find_by_hash(self, content_hash: str, owner_id: str | None = None) -> DocumentRecord | None:
        return next((r for r in self.list(owner_id) if r.content_hash == content_hash), None)

    def find_by_filename(self, filename: str, owner_id: str | None = None) -> DocumentRecord | None:
        lowered = filename.lower()
        return next((r for r in self.list(owner_id) if r.filename.lower() == lowered), None)

    # --- changes -----------------------------------------------------------

    def add(self, record: DocumentRecord) -> None:
        with self._lock:
            self._load()[record.id] = record
            self._save()

    def update(self, document_id: str, **fields: object) -> DocumentRecord | None:
        """Change fields on a record. Returns None if it no longer exists."""
        with self._lock:
            record = self._load().get(document_id)
            if record is None:
                return None
            updated = record.model_copy(update=fields)
            self._load()[document_id] = updated
            self._save()
            return updated

    def remove(self, document_id: str) -> None:
        with self._lock:
            if self._load().pop(document_id, None) is not None:
                self._save()

    def folder_name(self, name: str | None, owner_id: str) -> str | None:
        """The folder name to save: an existing folder with the same name in other
        capitals is reused, so "Contracts" and "contracts" do not become two folders."""
        if not name:
            return None
        wanted = name.casefold()
        for record in self.list(owner_id):
            if record.folder and record.folder.casefold() == wanted:
                return record.folder
        return name

    def rename_folder(self, old: str, new: str | None, owner_id: str) -> int:
        """Move every document of `owner_id` from folder `old` to `new` (None: out of any
        folder). Returns how many documents moved."""
        with self._lock:
            moved = [r.id for r in self.list(owner_id) if r.folder == old]
            for document_id in moved:
                self._load()[document_id] = self._load()[document_id].model_copy(update={"folder": new})
            if moved:
                self._save()
            return len(moved)

    def change_owner(self, old: str, new: str) -> None:
        with self._lock:
            for record in self.list(old):
                self.update(record.id, owner_id=new)

    def fail_stale_processing(self) -> int:
        """Mark documents left in 'processing' by a crash or restart as failed."""
        with self._lock:
            stale = [r.id for r in self._load().values() if r.status == "processing"]
            for document_id in stale:
                self.update(
                    document_id,
                    status="failed",
                    progress=0,
                    chunk_count=0,  # its chunks were removed, so there is no index to keep
                    error="Processing was interrupted by a restart. Delete and upload again.",
                )
            return len(stale)


registry = DocumentRegistry(settings.registry_file)
