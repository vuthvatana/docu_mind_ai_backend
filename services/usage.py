"""The limit on how much each user can ask in 24 hours, which the admin sets.

Every question and every use of a document tool counts as one request. Requests are counted
apart from the chats, so deleting a chat does not give any back.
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
    if not settings.auth_enabled or auth_service.is_admin(user):
        return 0
    return site_settings.daily_limit()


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


def _take(user: User) -> int:
    limit, now = limit_for(user), time.time()
    with auth_service.database() as db:
        # Adding first locks the database, so requests at the same moment cannot pass together.
        # An error undoes it.
        entry = db.execute("INSERT INTO requests (user_id, at) VALUES (?, ?)", (user.id, now)).lastrowid
        db.execute("DELETE FROM requests WHERE at <= ?", (now - WINDOW,))
        times = [
            row[0]
            for row in db.execute("SELECT at FROM requests WHERE user_id = ? ORDER BY at", (user.id,))
        ]
        if limit and len(times) > limit:
            # The next one is free when enough old ones are more than 24 hours ago.
            wait = times[len(times) - 1 - limit] + WINDOW - now
            hours = max(1, round(wait / 3600))
            raise DailyLimitError(
                f"You have used your {limit} requests for 24 hours. "
                f"Try again in about {hours} hour{'s' if hours > 1 else ''}.",
                status_code=429,
            )
    return int(entry or 0)


def _give_back(entry: int) -> None:
    with auth_service.database() as db:
        db.execute("DELETE FROM requests WHERE id = ?", (entry,))


@contextmanager
def counted(user: User) -> Iterator[None]:
    """Count the work in this block as one request, unless it fails."""
    entry = _take(user)
    try:
        yield
    except ChatStopped:
        raise  # the model already worked on it
    except Exception:
        _give_back(entry)
        raise
