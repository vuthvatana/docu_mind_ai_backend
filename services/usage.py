"""The limits on how much each user can ask (set by the admin) and upload in 24 hours.

Every question and every use of a document tool counts as one request. Requests are counted
apart from the chats, so deleting a chat does not give any back. Uploads are counted apart, with
their own limit (DAILY_UPLOADS).
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager

from config import settings
from services import auth_service, site_settings
from services.auth_service import User
from services.errors import ChatStopped, GeminiServiceError

WINDOW = 24 * 3600


class DailyLimitError(GeminiServiceError):
    """The user has used all requests of the last 24 hours."""


def limit_for(user: User) -> int:
    """0: no limit. The admin has none, and neither has the app without accounts."""
    return site_settings.daily_limit() if is_limited(user) else 0


def is_limited(user: User) -> bool:
    return settings.auth_enabled and not auth_service.is_admin(user)


def used(user_id: str) -> int:
    return counts().get(user_id, 0)


def counts() -> dict[str, int]:
    """Requests of the last 24 hours per user."""
    with auth_service.database() as db:
        rows = db.execute(
            "SELECT user_id, COUNT(*) FROM requests WHERE at > ? GROUP BY user_id",
            (time.time() - WINDOW,),
        )
        return dict(rows.fetchall())


def _take(user: User, table: str, limit: int, what: str) -> int:
    now = time.time()
    with auth_service.database() as db:
        # Adding first locks the database, so requests at the same moment cannot pass together.
        # An error undoes it.
        entry = db.execute(f"INSERT INTO {table} (user_id, at) VALUES (?, ?)", (user.id, now)).lastrowid
        db.execute(f"DELETE FROM {table} WHERE at <= ?", (now - WINDOW,))
        times = [
            row[0]
            for row in db.execute(f"SELECT at FROM {table} WHERE user_id = ? ORDER BY at", (user.id,))
        ]
        if limit and len(times) > limit:
            # The next one is free when enough old ones are more than 24 hours ago.
            wait = times[len(times) - 1 - limit] + WINDOW - now
            hours = max(1, round(wait / 3600))
            raise DailyLimitError(
                f"You have used your {limit} {what} for 24 hours. "
                f"Try again in about {hours} hour{'s' if hours > 1 else ''}.",
                status_code=429,
            )
    return int(entry or 0)


def _give_back(entry: int, table: str) -> None:
    with auth_service.database() as db:
        db.execute(f"DELETE FROM {table} WHERE id = ?", (entry,))


@contextmanager
def counted(user: User) -> Iterator[None]:
    """Count the work in this block as one request, unless it fails."""
    with _counted(user, "requests", limit_for(user), "requests"):
        yield


@contextmanager
def upload_counted(user: User) -> Iterator[None]:
    """Count the work in this block as one upload, unless it fails."""
    limit = settings.daily_uploads if is_limited(user) else 0
    with _counted(user, "uploads", limit, "uploads"):
        yield


@contextmanager
def _counted(user: User, table: str, limit: int, what: str) -> Iterator[None]:
    entry = _take(user, table, limit, what)
    try:
        yield
    except ChatStopped:
        raise  # the model already worked on it
    except Exception:
        _give_back(entry, table)
        raise
