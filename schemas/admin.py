"""What the admin dashboard gets: totals only, never file names, questions or answers."""

from pydantic import BaseModel

from schemas.documents import DocumentListResponse

from schemas.dashboard import CountItem, DayCount, Outcome


class AdminInfo(BaseModel):
    username: str


class AdminOverview(BaseModel):
    days: int
    users: int
    users_disabled: int
    users_active: int  # asked a question or uploaded a document in the period
    documents: int
    documents_failed: int
    documents_by_type: list[CountItem]  # most first
    questions: int  # in the period
    questions_before: int  # in the same number of days just before it
    questions_per_day: list[DayCount]
    outcomes: dict[Outcome, int]
    ratings_up: int
    ratings_down: int
    storage_bytes: int  # everything the app has saved
    disk_free_bytes: int
    disk_total_bytes: int
    llm_provider: str
    answer_model: str
    signup_allowed: bool
    daily_limit: int  # requests per user in 24 hours; 0: no limit


class SharedDocuments(DocumentListResponse):
    needs_reindex: bool  # some were indexed with another model, so they cannot be searched


class Problem(BaseModel):
    at: str
    where: str
    message: str
    count: int  # how often in a row


class SystemStatus(BaseModel):
    llm_provider: str
    answer_model: str
    embedding_model: str
    ollama_reachable: bool | None = None  # None: Ollama is not used
    ollama_version: str = ""
    ollama_ms: int | None = None
    missing_models: list[str] = []
    gemini_configured: bool
    gemini_backup: bool
    started_at: str
    problems: list[Problem]  # since the start, the newest first


class AdminUser(BaseModel):
    id: str
    username: str
    is_admin: bool
    disabled: bool
    created_at: str
    last_active: str | None  # the last question or upload; None if there is none
    documents: int
    size_bytes: int
    chats: int
    questions: int
    recent_requests: int  # in the last 24 hours, for the daily limit


class AdminUserList(BaseModel):
    users: list[AdminUser]  # the newest account first
