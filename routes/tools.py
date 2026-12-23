"""Document tools: summary, quiz and comparison."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from routes.auth import CurrentUser
from services import backup, document_tools, usage
from services.auth_service import User
from services.document_registry import DocumentRecord, registry
from services.document_tools import Flashcard, Language, QuizQuestion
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


class FlashcardsRequest(BaseModel):
    document_id: str
    count: int = Field(default=10, ge=5, le=20)
    language: Language = "auto"


class NotesRequest(BaseModel):
    document_id: str
    language: Language = "auto"


class TextResult(BaseModel):
    content: str  # Markdown
    truncated: bool  # True when the document was too long to read completely


class QuizResult(BaseModel):
    questions: list[QuizQuestion]
    truncated: bool


class FlashcardsResult(BaseModel):
    cards: list[Flashcard]
    truncated: bool


def _document(document_id: str, user: User) -> DocumentRecord:
    record = registry.get_readable(document_id, user.id)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    if record.status == "failed" or record.chunk_count == 0:
        raise HTTPException(status_code=409, detail=f"'{record.filename}' is not indexed yet.")
    return record


@contextmanager
def _one_request(user: User) -> Iterator[None]:
    """Counts towards the daily limit, uses the backup if needed, and explains errors."""
    try:
        with usage.counted(user), backup.when_needed():
            yield
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/summary", response_model=TextResult)
def summary(request: SummaryRequest, user: CurrentUser) -> TextResult:
    record = _document(request.document_id, user)
    with _one_request(user):
        content, cut = document_tools.summarize(record, request.length, request.language)
    return TextResult(content=content, truncated=cut)


@router.post("/quiz", response_model=QuizResult)
def quiz(request: QuizRequest, user: CurrentUser) -> QuizResult:
    record = _document(request.document_id, user)
    with _one_request(user):
        questions, cut = document_tools.make_quiz(record, request.count, request.language)
    return QuizResult(questions=questions, truncated=cut)


@router.post("/flashcards", response_model=FlashcardsResult)
def flashcards(request: FlashcardsRequest, user: CurrentUser) -> FlashcardsResult:
    record = _document(request.document_id, user)
    with _one_request(user):
        cards, cut = document_tools.make_flashcards(record, request.count, request.language)
    return FlashcardsResult(cards=cards, truncated=cut)


@router.post("/notes", response_model=TextResult)
def notes(request: NotesRequest, user: CurrentUser) -> TextResult:
    record = _document(request.document_id, user)
    with _one_request(user):
        content, cut = document_tools.make_notes(record, request.language)
    return TextResult(content=content, truncated=cut)


@router.post("/compare", response_model=TextResult)
def compare(request: CompareRequest, user: CurrentUser) -> TextResult:
    first, second = (_document(document_id, user) for document_id in request.document_ids)
    if first.id == second.id:
        raise HTTPException(status_code=400, detail="Choose two different documents.")
    with _one_request(user):
        content, cut = document_tools.compare(first, second, request.language)
    return TextResult(content=content, truncated=cut)
