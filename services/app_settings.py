"""Settings each user can change at runtime, saved in backend/data.

Defaults come from .env. Once a user saves changes on the Settings page, the saved
values win for that user.
"""

import json
import os
import threading
from pathlib import Path

from config import settings as env
from schemas.settings import AppSettings

_lock = threading.RLock()
_cache: dict[str, AppSettings] = {}


def _path(user_id: str) -> Path:
    # "local" is the owner when accounts are switched off.
    if user_id == "local":
        return env.app_settings_file
    return env.data_dir / "settings" / f"{user_id}.json"


def _defaults() -> AppSettings:
    # model_construct skips validation, so unusual .env values cannot crash startup.
    return AppSettings.model_construct(
        top_k=env.top_k, chunk_size=env.chunk_size, chunk_overlap=env.chunk_overlap
    )


def get(user_id: str = "local") -> AppSettings:
    with _lock:
        if user_id not in _cache:
            value = _defaults()
            path = _path(user_id)
            if path.exists():
                try:
                    value = AppSettings.model_validate(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    pass  # a damaged file falls back to the defaults
            _cache[user_id] = value
        return _cache[user_id]


def update(new: AppSettings, user_id: str = "local") -> AppSettings:
    with _lock:
        path = _path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(new.model_dump(), indent=2), encoding="utf-8")
        os.replace(temp, path)
        _cache[user_id] = new
        return new


def delete(user_id: str) -> None:
    """Forget the settings of a deleted account."""
    with _lock:
        _path(user_id).unlink(missing_ok=True)
        _cache.pop(user_id, None)


def copy(source: str, target: str) -> None:
    """Give a user the settings someone else saved, if there are any."""
    with _lock:
        if _path(source).exists():
            update(get(source), target)
