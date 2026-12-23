"""Document tools: summary, quiz and comparison."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from routes.auth import CurrentUser
from services import backup, document_tools
from services.auth_service import User
from services.document_registry import DocumentRecord, registry
from services.document_tools import Language, QuizQuestion
from services.errors import DocumentProcessingError, GeminiServiceError

router = APIRouter(prefix="/tools", tags=["document tools"])


class SummaryRequest(BaseModel):
    document_id: str
    length: Literal["short", "detailed"] = "short"
    language: Language = "auto"


class QuizRequest(BaseModel):
    document_id: str
    count: int = Field(default=5, ge=3, le=15)
    language: Language = "auto"


class CompareRequest(BaseModel):
    document_ids: list[str] = Field(min_length=2, max_length=2)
    language: Language = "auto"


class TextResult(BaseModel):
    content: str  # Markdown
    truncated: bool  # True when the document was too long to read completely


class QuizResult(BaseModel):
    questions: list[QuizQuestion]
    truncated: bool


def _document(document_id: str, user: User) -> DocumentRecord:
    record = registry.get(document_id, user.id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if record.status == "failed" or record.chunk_count == 0:
        raise HTTPException(status_code=409, detail=f"'{record.filename}' is not indexed yet.")
    return record


@contextmanager
def _readable_errors() -> Iterator[None]:
    try:
        with backup.when_needed():
            yield
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/summary", response_model=TextResult)
def summary(request: SummaryRequest, user: CurrentUser) -> TextResult:
    record = _document(request.document_id, user)
    with _readable_errors():
        content, cut = document_tools.summarize(record, request.length, request.language)
    return TextResult(content=content, truncated=cut)


@router.post("/quiz", response_model=QuizResult)
def quiz(request: QuizRequest, user: CurrentUser) -> QuizResult:
    record = _document(request.document_id, user)
    with _readable_errors():
        questions, cut = document_tools.make_quiz(record, request.count, request.language)
    return QuizResult(questions=questions, truncated=cut)


@router.post("/compare", response_model=TextResult)
def compare(request: CompareRequest, user: CurrentUser) -> TextResult:
    first, second = (_document(document_id, user) for document_id in request.document_ids)
    if first.id == second.id:
        raise HTTPException(status_code=400, detail="Choose two different documents.")
    with _readable_errors():
        content, cut = document_tools.compare(first, second, request.language)
    return TextResult(content=content, truncated=cut)
