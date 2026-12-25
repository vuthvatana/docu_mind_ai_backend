"""Accounts: sign up, sign in, sign out, change password."""

import unicodedata
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator

from config import settings
from services import app_settings, auth_service, site_settings
from services.auth_service import LOCAL_USER, LOCAL_USER_ID, AuthError, User
from services.conversation_store import store
from services.document_registry import registry

router = APIRouter(prefix="/auth", tags=["accounts"])

COOKIE = "documind_session"
DEVICE_COOKIE = "documind_device"  # kept after signing out; see auth_service.remember_device


def current_user(request: Request) -> User:
    """The signed-in user. Every route with personal data depends on this."""
    if not settings.auth_enabled:
        return LOCAL_USER
    user = auth_service.session_user(request.cookies.get(COOKIE))
    if user is None:
        raise HTTPException(status_code=401, detail="Please sign in.")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


class Credentials(BaseModel):
    username: str = Field(max_length=100)
    password: str = Field(max_length=128)


class NewAccount(Credentials):
    @field_validator("username")
    @classmethod
    def _check_username(cls, value: str) -> str:
        value = unicodedata.normalize("NFKC", value).strip()
        if not 3 <= len(value) <= 32:
            raise ValueError("The username must have 3 to 32 characters.")
        if any(c.isspace() or unicodedata.category(c) == "Cc" for c in value):
            raise ValueError("The username cannot contain spaces.")
        return value

    @field_validator("password")
    @classmethod
    def _check_password(cls, value: str) -> str:
        if len(value) < 8:
            raise ValueError("The password must have at least 8 characters.")
        return value


class PasswordChange(BaseModel):
    current_password: str = Field(max_length=128)
    new_password: str = Field(max_length=128)

    _check = field_validator("new_password")(NewAccount._check_password.__func__)


class AuthStatus(BaseModel):
    auth_enabled: bool
    signup_allowed: bool
    username: str | None  # None when nobody is signed in


def _status(user: User | None) -> AuthStatus:
    return AuthStatus(
        auth_enabled=settings.auth_enabled,
        signup_allowed=site_settings.signup_allowed(),
        username=user.username if user else None,
    )


def _remember_device(request: Request, response: Response, user: User) -> None:
    token = auth_service.remember_device(user, request.cookies.get(DEVICE_COOKIE))
    if token:
        response.set_cookie(
            DEVICE_COOKIE,
            token,
            max_age=auth_service.DEVICE_SECONDS,
            httponly=True,
            samesite="lax",
            secure=settings.cookie_secure,
        )


def _start_session(request: Request, response: Response, user: User) -> AuthStatus:
    _remember_device(request, response, user)
    response.set_cookie(
        COOKIE,
        auth_service.start_session(user),
        max_age=auth_service.SESSION_SECONDS,
        httponly=True,  # page scripts cannot read it
        samesite="lax",  # other websites cannot use it to change anything
        secure=settings.cookie_secure,
    )
    return _status(user)


def _require_accounts() -> None:
    if not settings.auth_enabled:
        raise HTTPException(status_code=404, detail="Accounts are switched off.")


def _address(request: Request) -> str:
    return request.client.host if request.client else ""


@router.get("/me", response_model=AuthStatus)
def who_am_i(request: Request, response: Response) -> AuthStatus:
    if not settings.auth_enabled:
        return _status(LOCAL_USER)
    user = auth_service.session_user(request.cookies.get(COOKIE))
    if user:  # also those who signed in before devices were remembered
        _remember_device(request, response, user)
    return _status(user)


@router.post("/signup", response_model=AuthStatus, status_code=201)
def sign_up(account: NewAccount, request: Request, response: Response) -> AuthStatus:
    _require_accounts()
    if not site_settings.signup_allowed():
        raise HTTPException(status_code=403, detail="New accounts cannot be created here.")
    try:
        user, first = auth_service.sign_up(
            account.username, account.password, _address(request)
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    if first:
        # Documents and chats from before there were accounts go to the first one.
        registry.change_owner(LOCAL_USER_ID, user.id)
        store.change_owner(LOCAL_USER_ID, user.id)
        app_settings.copy(LOCAL_USER_ID, user.id)
    return _start_session(request, response, user)


@router.post("/login", response_model=AuthStatus)
def sign_in(credentials: Credentials, request: Request, response: Response) -> AuthStatus:
    _require_accounts()
    try:
        user = auth_service.sign_in(
            credentials.username.strip(),
            credentials.password,
            _address(request),
            request.cookies.get(DEVICE_COOKIE),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return _start_session(request, response, user)


@router.post("/logout", status_code=204)
def sign_out(request: Request, response: Response) -> None:
    auth_service.end_session(request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE)


@router.post("/password", response_model=AuthStatus)
def change_password(
    change: PasswordChange, user: CurrentUser, request: Request, response: Response
) -> AuthStatus:
    """Change the password. Other devices are signed out; this one stays signed in."""
    _require_accounts()
    try:
        auth_service.sign_in(
            user.username,
            change.current_password,
            _address(request),
            request.cookies.get(DEVICE_COOKIE),
        )
    except AuthError as exc:
        # 400, not 401: the user is still signed in.
        detail = "The current password is wrong." if exc.status_code == 401 else str(exc)
        code = 400 if exc.status_code == 401 else exc.status_code
        raise HTTPException(status_code=code, detail=detail) from exc
    auth_service.set_password(user.id, change.new_password)
    return _start_session(request, response, user)
