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


def signup_allowed() -> bool:
    with _lock:
        try:
            saved = json.loads(_path().read_text(encoding="utf-8"))["allow_signup"]
        except FileNotFoundError:
            return settings.allow_signup
        except (OSError, ValueError, KeyError, TypeError):
            return False  # unreadable: closed is the safe side, and the admin can switch it
    return saved is True


def set_signup_allowed(allowed: bool) -> None:
    with _lock:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"allow_signup": allowed}), encoding="utf-8")
        os.replace(temp, path)
