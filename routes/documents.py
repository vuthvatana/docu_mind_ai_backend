"""Document management endpoints: upload, list, delete."""

import hashlib
import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from config import settings
from schemas.documents import (
    FOLDER_MAX_CHARS,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    FolderChange,
    FolderRemove,
    FolderRename,
    FolderResponse,
    ReindexResponse,
)
from routes.auth import CurrentUser
from services import document_text, usage, vector_store
from services.auth_service import User
from services.document_loader import FILE_TYPES, check_contents
from services.document_registry import SHARED, DocumentRecord, registry
from services.errors import DocumentProcessingError, VectorStoreError
from services.indexing_queue import queue

router = APIRouter(tags=["documents"])

SUPPORTED = "PDF, Word (.docx), PowerPoint (.pptx), TXT, Markdown and CSV"
READ_CHUNK_BYTES = 1024 * 1024


def _to_info(record: DocumentRecord) -> DocumentInfo:
    fields = record.model_dump(include=set(DocumentInfo.model_fields) - {"shared"})
    return DocumentInfo(**fields, shared=record.owner_id == SHARED)


def _clean_folder(raw: str | None) -> str | None:
    """A folder name on one line, without control characters; None if nothing is left."""
    name = re.sub(r"[\x00-\x1f\x7f]", "", raw or "")
    name = re.sub(r"\s+", " ", name).strip()
    if len(name) > FOLDER_MAX_CHARS:
        raise HTTPException(
            status_code=422, detail=f"A folder name can have at most {FOLDER_MAX_CHARS} characters."
        )
    return name or None


def _clean_filename(raw: str | None) -> str:
    """Keep only the file's own name, without folders or control characters."""
    name = Path((raw or "").replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:200]


async def _read_limited(file: UploadFile) -> bytes:
    """Read the upload, refusing files over the size limit without loading them whole."""
    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = bytearray()
    while chunk := await file.read(READ_CHUNK_BYTES):
        data.extend(chunk)
        if len(data) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File is too large. The limit is {settings.max_upload_mb} MB.",
            )
    return bytes(data)


@router.get("/documents", response_model=DocumentListResponse)
def list_documents(user: CurrentUser) -> DocumentListResponse:
    return DocumentListResponse(
        documents=[_to_info(record) for record in registry.readable(user.id)],
        max_upload_mb=settings.max_upload_mb,
        allowed_extensions=sorted(FILE_TYPES),
    )


@router.post("/documents/upload", response_model=DocumentInfo, status_code=202)
async def upload_document(user: CurrentUser, file: UploadFile = File(...)) -> DocumentInfo:
    """Validate and save a file, then index it in the background.

    Returns 202 immediately; poll GET /api/documents to follow the status.
    """
    return await save_upload(file, user.id, user)


def _check_room(user: User, size: int) -> None:
    """Refuse a file that would take the account over its number of documents or its storage."""
    if not usage.is_limited(user):
        return
    records = registry.list(user.id)
    most = settings.max_documents_per_user
    if most and len(records) >= most:
        raise HTTPException(
            status_code=409,
            detail=f"You can have at most {most} documents. Delete one you no longer need first.",
        )
    most_mb = settings.max_storage_mb_per_user
    if most_mb and sum(r.size_bytes for r in records) + size > most_mb * 1024 * 1024:
        raise HTTPException(
            status_code=409,
            detail=f"Your documents can take up to {most_mb} MB together. Delete some first.",
        )


@contextmanager
def _one_upload(user: User | None) -> Iterator[None]:
    """Counts towards the daily uploads. None: files the admin shares are not counted."""
    if user is None:
        yield
        return
    try:
        with usage.upload_counted(user):
            yield
    except usage.DailyLimitError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


async def save_upload(file: UploadFile, owner_id: str, user: User | None = None) -> DocumentInfo:
    """Save a file and index it later. With `user`, the limits of that account apply."""
    if not settings.llm_configured:
        raise HTTPException(
            status_code=503,
            detail="The Gemini API key is not configured. Add GEMINI_API_KEY to "
            "backend/.env and restart the backend.",
        )

    filename = _clean_filename(file.filename)
    extension = Path(filename).suffix.lower()
    if extension not in FILE_TYPES:
        raise HTTPException(status_code=400, detail=f"Only {SUPPORTED} files are supported.")
    file_type = FILE_TYPES[extension]

    data = await _read_limited(file)
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty.")
    try:
        check_contents(data, file_type)
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Duplicate handling. A failed earlier attempt is replaced; a good one is kept.
    content_hash = hashlib.sha256(data).hexdigest()
    for existing, message in (
        (
            registry.find_by_hash(content_hash, owner_id),
            "This exact file is already uploaded as '{name}'.",
        ),
        (
            registry.find_by_filename(filename, owner_id),
            "A different file named '{name}' is already uploaded. "
            "Delete it first or rename this file.",
        ),
    ):
        if existing is None:
            continue
        if existing.status == "failed":
            _remove_document(existing)
        else:
            raise HTTPException(status_code=409, detail=message.format(name=existing.filename))

    if user:
        _check_room(user, len(data))
    document_id = uuid.uuid4().hex
    stored_filename = f"{document_id}{extension}"

    record = DocumentRecord(
        id=document_id,
        owner_id=owner_id,
        filename=filename,
        file_type=file_type,
        size_bytes=len(data),
        status="processing",
        progress=0,
        uploaded_at=datetime.now(timezone.utc).isoformat(),
        content_hash=content_hash,
        stored_filename=stored_filename,
    )
    with _one_upload(user):
        settings.ensure_directories()
        (settings.upload_dir / stored_filename).write_bytes(data)
        registry.add(record)
    queue.add(owner_id, [document_id])
    return _to_info(record)


@router.post("/documents/reindex", response_model=ReindexResponse, status_code=202)
def reindex_all(user: CurrentUser) -> ReindexResponse:
    """Re-read and re-embed every document with the current chunk settings.

    This uses Gemini embedding quota again. Documents still processing are skipped.
    """
    return start_reindex(user.id, user)


def start_reindex(owner_id: str, user: User | None = None) -> ReindexResponse:
    if not settings.llm_configured:
        raise HTTPException(
            status_code=503,
            detail="The Gemini API key is not configured. Add GEMINI_API_KEY to "
            "backend/.env and restart the backend.",
        )
    ids = [record.id for record in registry.list(owner_id) if record.status != "processing"]
    if not ids:
        raise HTTPException(status_code=409, detail="There are no documents to re-index.")
    with _one_upload(user):
        for document_id in ids:
            registry.update(document_id, status="processing", progress=0, error=None)
    queue.add(owner_id, ids)
    return ReindexResponse(started=len(ids))


def _remove_document(record: DocumentRecord) -> None:
    """Delete chunks, the saved file and the registry entry for one document."""
    vector_store.delete_document(record.id)
    (settings.upload_dir / record.stored_filename).unlink(missing_ok=True)
    document_text.delete(record.id)
    registry.remove(record.id)


@router.post("/documents/folders/rename", response_model=FolderResponse)
def rename_folder(change: FolderRename, user: CurrentUser) -> FolderResponse:
    """Rename a folder. With the name of another folder, the two are merged."""
    name = change.name
    new = _clean_folder(change.new_name)
    if new is None:
        raise HTTPException(status_code=422, detail="Give the folder a name.")
    if not any(r.folder == name for r in registry.list(user.id)):
        raise HTTPException(status_code=404, detail="Folder not found.")
    # Only another folder's own spelling is reused; a new capital in this one's name is kept.
    if new.casefold() != name.casefold():
        new = registry.folder_name(new, user.id)
    return FolderResponse(folder=new, documents=registry.rename_folder(name, new, user.id))


@router.post("/documents/folders/remove", response_model=FolderResponse)
def remove_folder(change: FolderRemove, user: CurrentUser) -> FolderResponse:
    """Remove a folder. Its documents are kept, outside any folder."""
    moved = registry.rename_folder(change.name, None, user.id)
    if not moved:
        raise HTTPException(status_code=404, detail="Folder not found.")
    return FolderResponse(folder=None, documents=moved)


@router.patch("/documents/{document_id}", response_model=DocumentInfo)
def move_document(document_id: str, change: FolderChange, user: CurrentUser) -> DocumentInfo:
    """Put a document in a folder (a new name makes a new folder), or take it out."""
    if registry.get(document_id, user.id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    folder = registry.folder_name(_clean_folder(change.folder), user.id)
    record = registry.update(document_id, folder=folder)
    if record is None:  # deleted in the meantime
        raise HTTPException(status_code=404, detail="Document not found.")
    return _to_info(record)


@router.delete("/documents/{document_id}", response_model=DeleteResponse)
def delete_document(document_id: str, user: CurrentUser) -> DeleteResponse:
    record = registry.get(document_id, user.id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        _remove_document(record)
    except VectorStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return DeleteResponse(
        id=document_id, deleted=True, message=f"Deleted '{record.filename}' and its indexed chunks."
    )
