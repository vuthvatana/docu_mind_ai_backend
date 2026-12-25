"""Figures about all accounts, for the admin dashboard.

Counts and dates only. The admin does not get file names, chat titles, questions or answers.
"""

import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone

import httpx

from config import settings
from schemas.admin import AdminOverview, AdminUser, SystemStatus
from services import auth_service, dashboard, ollama_client, problems, site_settings, usage
from services.auth_service import User
from services.conversation_store import store
from services.document_registry import registry


def _saved_bytes() -> int:
    total = 0
    for path in settings.data_dir.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            pass  # removed while counting
    return total


def users() -> list[AdminUser]:
    documents, sizes, chats, questions = Counter(), Counter(), Counter(), Counter()
    active: defaultdict[str, str] = defaultdict(str)  # ISO times in UTC, so they sort as text
    for record in registry.list():
        documents[record.owner_id] += 1
        sizes[record.owner_id] += record.size_bytes
        active[record.owner_id] = max(active[record.owner_id], record.uploaded_at)
    for chat in store.list():
        chats[chat.owner_id] += 1
        questions[chat.owner_id] += sum(m.role == "user" for m in chat.messages)
        active[chat.owner_id] = max(active[chat.owner_id], chat.updated_at)
    recent = usage.counts()
    return [
        AdminUser(
            id=account.id,
            username=account.username,
            is_admin=auth_service.is_admin(User(account.id, account.username)),
            disabled=account.disabled,
            created_at=datetime.fromtimestamp(account.created_at, timezone.utc).isoformat(),
            last_active=active.get(account.id) or None,
            documents=documents[account.id],
            size_bytes=sizes[account.id],
            chats=chats[account.id],
            questions=questions[account.id],
            recent_requests=recent.get(account.id, 0),
        )
        for account in reversed(auth_service.list_accounts())
    ]


def status() -> SystemStatus:
    """Whether the AI can be reached right now, and the latest problems."""
    result = SystemStatus(
        llm_provider=settings.llm_provider,
        answer_model=settings.answer_model,
        embedding_model=settings.active_embedding_model,
        gemini_configured=settings.gemini_configured,
        gemini_backup=settings.gemini_backup,
        started_at=problems.started_at,
        problems=problems.recent(),
    )
    if settings.embeds_with_ollama:
        started = time.monotonic()
        try:
            result.ollama_version = ollama_client.version()
            result.ollama_ms = round((time.monotonic() - started) * 1000)
            result.ollama_reachable = True
            installed = ollama_client.installed_models()
            wanted = [settings.ollama_model, settings.ollama_embedding_model]
            # "bge-m3" and "bge-m3:latest" are the same model.
            result.missing_models = [m for m in wanted if not {m, f"{m}:latest"} & installed]
        except (httpx.HTTPError, ValueError):
            result.ollama_reachable = result.ollama_reachable or False
    return result


def overview(days: int, utc_offset_minutes: int) -> AdminOverview:
    everyone = users()
    figures = dashboard.build(None, days, utc_offset_minutes)
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    disk = shutil.disk_usage(settings.data_dir)
    return AdminOverview(
        days=days,
        users=len(everyone),
        users_disabled=sum(u.disabled for u in everyone),
        users_active=sum((u.last_active or "") >= since for u in everyone),
        documents=figures.documents.total,
        documents_failed=figures.documents.failed,
        documents_by_type=figures.documents.by_type,
        questions=figures.questions,
        questions_before=figures.questions_before,
        questions_per_day=figures.questions_per_day,
        outcomes=figures.outcomes,
        ratings_up=figures.ratings_up,
        ratings_down=figures.ratings_down,
        storage_bytes=_saved_bytes(),
        disk_free_bytes=disk.free,
        disk_total_bytes=disk.total,
        llm_provider=settings.llm_provider,
        answer_model=settings.answer_model,
        signup_allowed=site_settings.signup_allowed(),
        daily_limit=site_settings.daily_limit(),
    )
