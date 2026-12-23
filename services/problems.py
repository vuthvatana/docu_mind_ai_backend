"""The latest problems, for the admin dashboard. Kept in memory, so a restart clears them.

Log messages can contain pieces of questions or answers. Only their fixed text is kept, never
the values filled in, so that the admin does not see what people ask.
"""

import logging
import re
import threading
from collections import deque
from datetime import datetime, timezone

MOST = 30

_lock = threading.Lock()
_recent: deque[dict] = deque(maxlen=MOST)
started_at = datetime.now(timezone.utc).isoformat()


def add(where: str, message: str) -> None:
    """Remember a problem. `message` must be safe to show. The same one in a row is counted."""
    now = datetime.now(timezone.utc).isoformat()
    with _lock:
        if _recent and (_recent[-1]["where"], _recent[-1]["message"]) == (where, message):
            _recent[-1].update(at=now, count=_recent[-1]["count"] + 1)
        else:
            _recent.append({"at": now, "where": where, "message": message, "count": 1})


def recent() -> list[dict]:
    """The newest first."""
    with _lock:
        return [dict(item) for item in reversed(_recent)]


class Handler(logging.Handler):
    """Collects the warnings and errors that the app logs."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        text = re.sub(r"%[-+ #0-9.]*[a-zA-Z]", "…", str(record.msg)) if record.args else "Details are in the log"
        if not record.args and isinstance(record.msg, str) and record.name.startswith(("services", "routes", "agents")):
            text = record.msg  # the app's own fixed text
        kind = f" ({record.exc_info[0].__name__})" if record.exc_info and record.exc_info[0] else ""
        add(record.name.rsplit(".", 1)[-1].replace("_", " ").capitalize(), text[:300] + kind)
