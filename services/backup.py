"""Gemini as the backup for an Ollama that cannot be reached, such as a laptop that is off.

Only with GEMINI_BACKUP=true, because questions and passages then go to Google. The search
index stays Ollama's: Gemini's vectors cannot be compared with it, so documents are searched
by their words meanwhile (services/retrieval_service.py).
"""

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import httpx

from config import on_backup, settings
from services import ollama_client, problems

logger = logging.getLogger(__name__)

REMEMBER_SECONDS = 20  # so that not every question waits for a check

_lock = threading.Lock()
_last: tuple[float, bool] | None = None  # (when, whether Ollama replied)


def _ollama_replies() -> bool:
    global _last
    with _lock:  # questions asked at the same moment share one check
        if _last is None or time.monotonic() - _last[0] > REMEMBER_SECONDS:
            try:
                ollama_client.version()
                up = True
            except httpx.HTTPError:
                up = False
                problems.add("Ollama", "Ollama could not be reached. Gemini answers meanwhile.")
            _last = (time.monotonic(), up)
        return _last[1]


def forget() -> None:
    """Check again at the next question."""
    global _last
    with _lock:
        _last = None


@contextmanager
def when_needed() -> Iterator[None]:
    """Within this block, Gemini does the work if Ollama cannot be reached."""
    needed = (
        settings.llm_provider == "ollama"
        and settings.gemini_backup
        and settings.gemini_configured
        and not _ollama_replies()
    )
    token = on_backup.set(needed)
    try:
        yield
    finally:
        on_backup.reset(token)
