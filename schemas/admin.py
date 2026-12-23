"""What the admin dashboard gets: totals only, never file names, questions or answers."""

from pydantic import BaseModel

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


class AdminUserList(BaseModel):
    users: list[AdminUser]  # the newest account first
