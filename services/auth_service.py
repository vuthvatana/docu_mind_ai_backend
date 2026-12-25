"""User accounts and sign-in sessions, kept in backend/data/users.db (SQLite).

Passwords are stored as salted scrypt hashes. A session is a random token in a cookie that
page scripts cannot read; only a hash of the token is stored.
"""

import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from config import settings

# The owner of everything when accounts are switched off, and of data from before accounts.
LOCAL_USER_ID = "local"

SESSION_SECONDS = 30 * 24 * 3600
DEVICE_SECONDS = 365 * 24 * 3600
MAX_FAILURES = 5  # wrong passwords in a row before a pause
PAUSE_SECONDS = 60
_SCRYPT = {"n": 2**15, "r": 8, "p": 1, "maxmem": 64 * 1024 * 1024}


class AuthError(Exception):
    """Signing in or up failed. The message is safe to show."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class User:
    id: str
    username: str


LOCAL_USER = User(LOCAL_USER_ID, "")


@dataclass(frozen=True)
class Account:
    """An account as the admin sees it."""

    id: str
    username: str
    created_at: float
    disabled: bool


@contextmanager
def database() -> Iterator[sqlite3.Connection]:
    """Open the database for one transaction. Closes it again, which `with connection` does not."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(settings.data_dir / "users.db", timeout=10)
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY, name_key TEXT UNIQUE NOT NULL, username TEXT NOT NULL,
                password TEXT NOT NULL, created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS disabled_users (user_id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS devices (
                token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, expires_at REAL NOT NULL
            );
            """
        )
        with connection:
            yield connection
    finally:
        connection.close()


# --- passwords -------------------------------------------------------------


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"{salt.hex()}:{hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT).hex()}"


def _matches(password: str, stored: str) -> bool:
    salt, _, expected = stored.partition(":")
    actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT).hex()
    return hmac.compare_digest(actual, expected)


# Checked when the name is unknown, so the response time does not reveal which names exist.
_UNKNOWN_USER_HASH = hash_password(secrets.token_hex(16))


def _name_key(username: str) -> str:
    """The form used to compare names, so "Dara" and "dara" are the same account."""
    return unicodedata.normalize("NFKC", username).casefold()


# --- limiting guesses ------------------------------------------------------

# Wrong passwords are counted per name and address. A browser that has signed in to the account
# before has a count of its own: otherwise a stranger could keep the owner out by guessing, as
# behind a proxy all visitors have the same address. (The headers in which a proxy passes on the
# real address are not used, because a visitor may be able to send them too.)
_failures: dict[tuple[str, str], tuple[int, float]] = {}  # (name, from where) -> (count, last time)
_failures_lock = threading.Lock()


def _check_allowed(key: tuple[str, str]) -> None:
    now = time.time()
    with _failures_lock:
        for old in [k for k, (_, last) in _failures.items() if now - last > PAUSE_SECONDS]:
            del _failures[old]
        if _failures.get(key, (0, 0.0))[0] >= MAX_FAILURES:
            raise AuthError("Too many wrong passwords. Wait a minute and try again.", 429)


def _record(key: tuple[str, str], success: bool) -> None:
    with _failures_lock:
        if success:
            _failures.pop(key, None)
        else:
            _failures[key] = (_failures.get(key, (0, 0.0))[0] + 1, time.time())


_signups: dict[str, list[float]] = {}  # address -> times of recent attempts


def _limit_signups(address: str) -> None:
    """Stop scripts from creating accounts without end."""
    now = time.time()
    with _failures_lock:
        for known, times in list(_signups.items()):
            _signups[known] = [t for t in times if now - t < 3600]
            if not _signups[known]:
                del _signups[known]
        if len(_signups.get(address, [])) >= settings.signups_per_hour:
            raise AuthError("Too many new accounts right now. Please try again later.", 429)
        _signups.setdefault(address, []).append(now)


# --- accounts --------------------------------------------------------------


def sign_up(username: str, password: str, address: str = "") -> tuple[User, bool]:
    """Create an account. The second value is True for the very first one."""
    _limit_signups(address)
    return create_user(username, password)


def create_user(username: str, password: str) -> tuple[User, bool]:
    """Like `sign_up`, without the limit: for accounts that the admin makes."""
    if _is_admin_name(username):
        # Otherwise a stranger could become the admin by taking the name first.
        raise AuthError("This username is already taken.", 409)
    user = User(uuid.uuid4().hex, username)
    hashed = hash_password(password)
    try:
        with database() as db:
            db.execute(
                "INSERT INTO users VALUES (?, ?, ?, ?, ?)",
                (user.id, _name_key(username), username, hashed, time.time()),
            )
            first = db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 1
    except sqlite3.IntegrityError as exc:
        raise AuthError("This username is already taken.", 409) from exc
    return user, first


def sign_in(username: str, password: str, address: str = "", device: str | None = None) -> User:
    """`device` is the token of a browser that has signed in before (see `remember_device`)."""
    name = _name_key(username)
    known = _device_owner(device) == name
    key = (name, f"device {_token_hash(device)}" if device and known else address)
    _check_allowed(key)
    with database() as db:
        row = db.execute(
            "SELECT id, username, password FROM users WHERE name_key = ?", (key[0],)
        ).fetchone()
    valid = _matches(password, row[2] if row else _UNKNOWN_USER_HASH) and row is not None
    _record(key, valid)
    if not valid:
        raise AuthError("The username or password is wrong.", 401)
    if is_disabled(row[0]):  # only said to someone who knows the password
        raise AuthError("This account is disabled. Ask the administrator.", 403)
    return User(row[0], row[1])


def set_password(user_id: str, password: str) -> None:
    """Change a password and sign out everywhere."""
    hashed = hash_password(password)
    with database() as db:
        db.execute("UPDATE users SET password = ? WHERE id = ?", (hashed, user_id))
        db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))


def list_users() -> list[User]:
    with database() as db:
        return [User(*row) for row in db.execute("SELECT id, username FROM users ORDER BY created_at")]


def find_user(username: str) -> User | None:
    key = _name_key(username)
    with database() as db:
        row = db.execute("SELECT id, username FROM users WHERE name_key = ?", (key,)).fetchone()
    return User(*row) if row else None


# --- the admin -------------------------------------------------------------


def _is_admin_name(username: str) -> bool:
    admin = settings.admin_username.strip()
    return bool(admin) and _name_key(username) == _name_key(admin)


def is_admin(user: User) -> bool:
    return settings.auth_enabled and user.id != LOCAL_USER_ID and _is_admin_name(user.username)


def list_accounts() -> list[Account]:
    with database() as db:
        rows = db.execute(
            "SELECT id, username, created_at, id IN (SELECT user_id FROM disabled_users) "
            "FROM users ORDER BY created_at"
        )
        return [Account(row[0], row[1], row[2], bool(row[3])) for row in rows]


def is_disabled(user_id: str) -> bool:
    with database() as db:
        row = db.execute("SELECT 1 FROM disabled_users WHERE user_id = ?", (user_id,)).fetchone()
    return row is not None


def set_disabled(user_id: str, disabled: bool) -> None:
    """A disabled account keeps its data, but is signed out everywhere and cannot sign in."""
    with database() as db:
        if disabled:
            db.execute("INSERT OR IGNORE INTO disabled_users VALUES (?)", (user_id,))
            db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        else:
            db.execute("DELETE FROM disabled_users WHERE user_id = ?", (user_id,))


def delete_user(user_id: str) -> None:
    """Remove the account itself. Its documents and chats are removed by routes/admin.py."""
    with database() as db:
        for table, column in (("sessions", "user_id"), ("disabled_users", "user_id"), ("requests", "user_id"), ("uploads", "user_id"), ("devices", "user_id"), ("users", "id")):
            db.execute(f"DELETE FROM {table} WHERE {column} = ?", (user_id,))


# --- sessions --------------------------------------------------------------


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(user: User) -> str:
    """Return the token to put in the cookie."""
    token = secrets.token_urlsafe(32)
    now = time.time()
    with database() as db:
        db.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
        db.execute(
            "INSERT INTO sessions VALUES (?, ?, ?)",
            (_token_hash(token), user.id, now + SESSION_SECONDS),
        )
    return token


def _device_owner(token: str | None) -> str | None:
    """The name key of the account that this browser signed in to before."""
    if not token:
        return None
    with database() as db:
        row = db.execute(
            "SELECT u.name_key FROM devices d JOIN users u ON u.id = d.user_id "
            "WHERE d.token_hash = ? AND d.expires_at > ?",
            (_token_hash(token), time.time()),
        ).fetchone()
    return row[0] if row else None


def remember_device(user: User, token: str | None) -> str | None:
    """A new token for a cookie, or None if the browser is already known for this account.

    It does not sign anybody in; it only gives the browser its own count of wrong passwords.
    """
    if _device_owner(token) == _name_key(user.username):
        return None
    new, now = secrets.token_urlsafe(32), time.time()
    with database() as db:
        db.execute("DELETE FROM devices WHERE expires_at < ?", (now,))
        db.execute(
            "INSERT INTO devices VALUES (?, ?, ?)", (_token_hash(new), user.id, now + DEVICE_SECONDS)
        )
    return new


def session_user(token: str | None) -> User | None:
    if not token:
        return None
    with database() as db:
        row = db.execute(
            "SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id "
            "WHERE s.token_hash = ? AND s.expires_at > ? "
            "AND s.user_id NOT IN (SELECT user_id FROM disabled_users)",
            (_token_hash(token), time.time()),
        ).fetchone()
    return User(*row) if row else None


def end_session(token: str | None) -> None:
    if token:
        with database() as db:
            db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))
