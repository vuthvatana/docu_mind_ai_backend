"""The admin dashboard: figures about all accounts, and managing them.

Only the account named in ADMIN_USERNAME gets in. The app for it is in the admin folder.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field, field_validator

from config import settings
from routes.auth import CurrentUser, NewAccount
from routes.dashboard import PERIODS
from routes.documents import _remove_document, _to_info, save_upload, start_reindex
from schemas.admin import AdminInfo, AdminOverview, AdminUserList, SharedDocuments, SystemStatus
from schemas.documents import DocumentInfo, ReindexResponse
from services import admin_stats, app_settings, auth_service, site_settings, user_profile
from services.auth_service import AuthError, User
from services.conversation_store import store
from services.document_loader import FILE_TYPES
from services.document_registry import SHARED, registry
from services.errors import VectorStoreError

logger = logging.getLogger(__name__)


def admin_user(user: CurrentUser) -> User:
    if not auth_service.is_admin(user):
        raise HTTPException(status_code=403, detail="This account is not an administrator.")
    return user


Admin = Annotated[User, Depends(admin_user)]
router = APIRouter(prefix="/admin", tags=["admin"])


class NewPassword(BaseModel):
    new_password: str = Field(max_length=128)

    _check = field_validator("new_password")(NewAccount._check_password.__func__)


class AccountChange(BaseModel):
    disabled: bool


class LimitChange(BaseModel):
    daily_limit: int = Field(ge=0, le=10_000)


class SignupChange(BaseModel):
    allowed: bool


def _other_account(user_id: str, admin: User) -> User:
    """The account to change. The admin's own is refused, so the admin cannot be locked out."""
    account = next((a for a in auth_service.list_accounts() if a.id == user_id), None)
    if account is None:
        raise HTTPException(status_code=404, detail="This account no longer exists.")
    if account.id == admin.id:
        raise HTTPException(status_code=409, detail="You cannot do this to your own account.")
    return User(account.id, account.username)


@router.get("/me", response_model=AdminInfo)
def who_am_i(admin: Admin) -> AdminInfo:
    return AdminInfo(username=admin.username)


@router.get("/overview", response_model=AdminOverview)
def get_overview(
    admin: Admin,
    days: int = 30,
    utc_offset: Annotated[int, Query(ge=-14 * 60, le=14 * 60)] = 0,  # see routes/dashboard.py
) -> AdminOverview:
    if days not in PERIODS:
        raise HTTPException(status_code=422, detail="days must be 7, 30 or 90.")
    return admin_stats.overview(days, utc_offset)


@router.get("/users", response_model=AdminUserList)
def list_users(admin: Admin) -> AdminUserList:
    return AdminUserList(users=admin_stats.users())


@router.get("/status", response_model=SystemStatus)
def get_status(admin: Admin) -> SystemStatus:
    return admin_stats.status()


@router.put("/signup", status_code=204)
def set_signup(change: SignupChange, admin: Admin) -> None:
    """Let anyone create an account, or nobody but the admin. Replaces ALLOW_SIGNUP."""
    site_settings.set_signup_allowed(change.allowed)
    logger.info("Admin: sign-up is %s", "open" if change.allowed else "closed")


@router.put("/limit", status_code=204)
def set_limit(change: LimitChange, admin: Admin) -> None:
    """How many requests each user has in 24 hours. 0: no limit."""
    site_settings.set_daily_limit(change.daily_limit)
    logger.info("Admin: the daily limit is %s", change.daily_limit)


@router.get("/documents", response_model=SharedDocuments)
def list_shared(admin: Admin) -> SharedDocuments:
    """The documents that everyone can ask about. Users' own documents are not listed."""
    records = registry.list(SHARED)
    return SharedDocuments(
        documents=[_to_info(record) for record in records],
        max_upload_mb=settings.max_upload_mb,
        allowed_extensions=sorted(FILE_TYPES),
        needs_reindex=any(r.status == "indexed" and not r.searchable_now for r in records),
    )


@router.post("/documents", response_model=DocumentInfo, status_code=202)
async def share_document(
    background_tasks: BackgroundTasks, admin: Admin, file: UploadFile = File(...)
) -> DocumentInfo:
    return await save_upload(file, SHARED, background_tasks)


@router.post("/documents/reindex", response_model=ReindexResponse, status_code=202)
def reindex_shared(background_tasks: BackgroundTasks, admin: Admin) -> ReindexResponse:
    return start_reindex(SHARED, background_tasks)


@router.delete("/documents/{document_id}", status_code=204)
def delete_shared(document_id: str, admin: Admin) -> None:
    record = registry.get(document_id, SHARED)
    if record is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    try:
        _remove_document(record)
    except VectorStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/users", status_code=204)
def create_account(account: NewAccount, admin: Admin) -> None:
    """Make an account for someone, also while sign-up is closed."""
    try:
        user, _ = auth_service.create_user(account.username, account.password)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    logger.info("Admin: created account %s", user.id)


@router.post("/users/{user_id}/password", status_code=204)
def reset_password(user_id: str, change: NewPassword, admin: Admin) -> None:
    """Set a new password. The user is signed out everywhere."""
    account = _other_account(user_id, admin)
    auth_service.set_password(account.id, change.new_password)
    logger.info("Admin: reset the password of account %s", account.id)


@router.patch("/users/{user_id}", status_code=204)
def change_account(user_id: str, change: AccountChange, admin: Admin) -> None:
    """Disable an account (its data is kept), or enable it again."""
    account = _other_account(user_id, admin)
    auth_service.set_disabled(account.id, change.disabled)
    logger.info("Admin: %s account %s", "disabled" if change.disabled else "enabled", account.id)


@router.delete("/users/{user_id}", status_code=204)
def delete_account(user_id: str, admin: Admin) -> None:
    """Delete an account with its documents, chats, settings and profile."""
    account = _other_account(user_id, admin)
    # Sign out first, so nothing new is added. The account goes last: if a step fails, it is
    # still listed and can be deleted again.
    auth_service.set_disabled(account.id, True)
    for record in registry.list(account.id):
        _remove_document(record)
    store.clear(account.id)
    app_settings.delete(account.id)
    user_profile.delete(account.id)
    auth_service.delete_user(account.id)
    logger.info("Admin: deleted account %s", account.id)
