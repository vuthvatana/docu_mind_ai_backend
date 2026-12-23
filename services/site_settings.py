"""Settings of the whole site that the admin can change while it runs, in backend/data.

Until the admin changes one, the value from .env applies.
"""

import json
import os
import threading

from config import settings

_lock = threading.Lock()


def _path():
    return settings.data_dir / "site_settings.json"


def _load() -> dict:
    try:
        saved = json.loads(_path().read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            return saved
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        pass
    return {"allow_signup": False}  # unreadable: closed is the safe side; the admin can switch it


def _save(name: str, value: object) -> None:
    with _lock:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({**_load(), name: value}), encoding="utf-8")
        os.replace(temp, path)


def signup_allowed() -> bool:
    return _load().get("allow_signup", settings.allow_signup) is True


def set_signup_allowed(allowed: bool) -> None:
    _save("allow_signup", allowed)


def daily_limit() -> int:
    """Requests per user in 24 hours; 0 means no limit."""
    value = _load().get("daily_limit")
    return value if type(value) is int and value >= 0 else max(0, settings.daily_limit)


def set_daily_limit(limit: int) -> None:
    _save("daily_limit", limit)
