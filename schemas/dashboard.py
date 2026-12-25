from typing import Literal

from pydantic import BaseModel

Outcome = Literal["documents", "web", "general", "not_found"]


class CountItem(BaseModel):
    name: str
    count: int


class DayCount(BaseModel):
    date: str  # YYYY-MM-DD, in the browser's time zone
    count: int


class DocumentStats(BaseModel):
    total: int
    indexed: int
    processing: int
    failed: int
    passages: int
    size_bytes: int
    folders: int
    by_type: list[CountItem]  # most first


class CitedDocument(BaseModel):
    id: str
    filename: str
    count: int  # answers that cited it


class LowRatedAnswer(BaseModel):
    conversation_id: str
    question: str
    created_at: str


class DashboardResponse(BaseModel):
    """GET /api/dashboard: the user's own documents and chats, counted."""

    days: int
    documents: DocumentStats
    questions: int  # questions answered in the period, stopped answers included
    questions_before: int  # the same number of days just before the period, to compare with
    questions_per_day: list[DayCount]  # one entry per day, oldest first, zeros included
    outcomes: dict[Outcome, int]
    ratings_up: int
    ratings_down: int
    low_rated: list[LowRatedAnswer]  # the latest answers rated down, newest first
    most_cited: list[CitedDocument]  # most first
    never_cited: list[str]  # names of indexed documents no answer cited in the period
