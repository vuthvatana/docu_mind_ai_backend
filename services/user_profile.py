"""The summary of each user that general chat reads, saved in backend/data.

Nothing gets in here by itself: the profile agent only writes drafts, and the user saves them.

Answers from documents do not get it: small models then answer from the summary instead of the
documents. The web agent does not get it either, because its search words leave this computer.
"""

import json
import os
import threading
from pathlib import Path

from config import settings
from schemas.profile import Profile

_lock = threading.RLock()

_INSTRUCTION = """About the user (they wrote or approved this summary):
<about_user>
{summary}
</about_user>
Use it only to fit the tone, level of detail and examples to this user, and only when it helps with the question. The question itself always comes first, also for the language of the answer. Do not mention the summary unless the user asks what you know about them."""


def _path(user_id: str) -> Path:
    # "local" is the owner when accounts are switched off.
    if user_id == "local":
        return settings.data_dir / "profile.json"
    return settings.data_dir / "profiles" / f"{user_id}.json"


def get(user_id: str = "local") -> Profile:
    with _lock:
        try:
            return Profile.model_validate(json.loads(_path(user_id).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return Profile()  # nothing saved yet, or a damaged file


def save(profile: Profile, user_id: str = "local") -> Profile:
    with _lock:
        path = _path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(profile.model_dump(), ensure_ascii=False), encoding="utf-8")
        os.replace(temp, path)
        return profile


def delete(user_id: str) -> None:
    """Forget the summary of a deleted account."""
    with _lock:
        _path(user_id).unlink(missing_ok=True)


def for_answers(user_id: str = "local") -> str:
    """The summary to use in answers, or "" if there is none or it is switched off."""
    profile = get(user_id)
    return profile.summary if profile.enabled else ""


def add_to(system: str, about_user: str) -> str:
    """A system instruction with the summary added, if there is one."""
    return f"{system}\n\n{_INSTRUCTION.format(summary=about_user)}" if about_user else system
