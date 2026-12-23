from typing import Literal

from pydantic import BaseModel, Field

IndexingStatus = Literal["processing", "indexed", "failed"]
FileType = Literal["pdf", "txt", "docx", "pptx", "md", "csv"]


class DocumentInfo(BaseModel):
    """What the API tells the frontend about one uploaded document."""

    id: str
    filename: str
    file_type: FileType
    size_bytes: int
    page_count: int | None = None  # None for files without pages
    chunk_count: int = 0
    status: IndexingStatus
    progress: int = 0  # 0-100 while processing
    uploaded_at: str  # ISO 8601, UTC
    error: str | None = None
    folder: str | None = None  # the folder it is in; None: not in a folder
    shared: bool = False  # from the admin, for everyone


FOLDER_MAX_CHARS = 60


class FolderChange(BaseModel):
    """PATCH /documents/{id}: move a document. A null or empty folder takes it out."""

    folder: str | None = Field(default=None, max_length=200)


class FolderRename(BaseModel):
    """POST /documents/folders/rename. Names travel in the body, so "2024/25" works."""

    name: str = Field(max_length=200)
    new_name: str = Field(max_length=200)


class FolderRemove(BaseModel):
    """POST /documents/folders/remove."""

    name: str = Field(max_length=200)


class FolderResponse(BaseModel):
    """How many documents a folder change touched."""

    folder: str | None
    documents: int


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]
    max_upload_mb: int
    allowed_extensions: list[str]


class ReindexResponse(BaseModel):
    started: int  # number of documents queued for re-indexing


class DeleteResponse(BaseModel):
    id: str
    deleted: bool
    message: str
