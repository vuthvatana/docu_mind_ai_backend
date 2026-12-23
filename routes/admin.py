"""The admin dashboard: figures about all accounts, and managing them.

Only the account named in ADMIN_USERNAME gets in. The app for it is in the admin folder.
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from routes.auth import CurrentUser, NewAccount
from routes.dashboard import PERIODS
from routes.documents import _remove_document
from schemas.admin import AdminInfo, AdminOverview, AdminUserList, SystemStatus
from services import admin_stats, app_settings, auth_service, site_settings, user_profile
from services.auth_service import AuthError, User
from services.conversation_store import store
from services.document_registry import registry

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
