"""The dashboard's figures, counted from data the app already keeps.

Nothing here calls a model or writes anything: it reads the document registry and the
saved chats of one user.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone

from schemas.chat import ChatMessageOut
from schemas.dashboard import (
    CitedDocument,
    CountItem,
    DashboardResponse,
    DayCount,
    DocumentStats,
    LowRatedAnswer,
)
from services.conversation_store import store
from services.document_registry import registry

MOST_CITED = 8
LOW_RATED = 5
NEVER_CITED = 10

TYPE_NAMES = {
    "pdf": "PDF",
    "docx": "Word",
    "pptx": "PowerPoint",
    "txt": "Text",
    "md": "Markdown",
    "csv": "CSV",
}


def _local_date(timestamp: str, offset: timedelta) -> str | None:
    """The day of an ISO timestamp in the browser's time zone; None if it is unreadable."""
    try:
        moment = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return (moment.astimezone(timezone.utc) + offset).date().isoformat()


def _outcome(message: ChatMessageOut) -> str:
    if not message.answered:
        return "not_found"
    return message.origin


def build(owner_id: str | None, days: int, utc_offset_minutes: int = 0, now: datetime | None = None) -> DashboardResponse:
    """The figures for one user (None: everyone together). `days` is the period for everything about chats,
    counted in whole local days with today as the last; documents are counted as they are now."""
    offset = timedelta(minutes=utc_offset_minutes)
    today = ((now or datetime.now(timezone.utc)) + offset).date()
    dates = [(today - timedelta(days=n)).isoformat() for n in range(days - 1, -1, -1)]
    in_period = set(dates)
    before_period = {(today - timedelta(days=n)).isoformat() for n in range(days, 2 * days)}

    records = registry.list(owner_id)
    documents = DocumentStats(
        total=len(records),
        indexed=sum(r.status == "indexed" for r in records),
        processing=sum(r.status == "processing" for r in records),
        failed=sum(r.status == "failed" for r in records),
        passages=sum(r.chunk_count for r in records if r.status != "failed"),
        size_bytes=sum(r.size_bytes for r in records),
        folders=len({r.folder for r in records if r.folder}),
        by_type=[
            CountItem(name=TYPE_NAMES.get(kind, kind), count=count)
            for kind, count in Counter(r.file_type for r in records).most_common()
        ],
    )
    names = {r.id: r.filename for r in records}

    per_day: Counter[str] = Counter()
    outcomes: Counter[str] = Counter({"documents": 0, "web": 0, "general": 0, "not_found": 0})
    cited: Counter[str] = Counter()
    up = down = before = 0
    low_rated: list[LowRatedAnswer] = []
    for conversation in store.list(owner_id):
        messages = conversation.messages
        for position, message in enumerate(messages):
            if message.role != "assistant":
                continue
            day = _local_date(message.created_at, offset)
            before += day in before_period
            if day not in in_period:
                continue
            per_day[day] += 1
            outcomes[_outcome(message)] += 1
            # A document counts once per answer, however many of its passages were cited.
            cited.update({source.document_id for source in message.sources if source.document_id in names})
            if message.feedback == "up":
                up += 1
            elif message.feedback == "down":
                down += 1
                asked = messages[position - 1] if position else None
                low_rated.append(
                    LowRatedAnswer(
                        conversation_id=conversation.id,
                        question=asked.content if asked and asked.role == "user" else "",
                        created_at=message.created_at,
                    )
                )

    low_rated.sort(key=lambda item: item.created_at, reverse=True)
    never = [r.filename for r in records if r.status == "indexed" and r.id not in cited]
    return DashboardResponse(
        days=days,
        documents=documents,
        questions=sum(per_day.values()),
        questions_before=before,
        questions_per_day=[DayCount(date=date, count=per_day[date]) for date in dates],
        outcomes=dict(outcomes),
        ratings_up=up,
        ratings_down=down,
        low_rated=low_rated[:LOW_RATED],
        most_cited=[
            CitedDocument(id=document_id, filename=names[document_id], count=count)
            for document_id, count in sorted(cited.items(), key=lambda item: (-item[1], names[item[0]].casefold()))[:MOST_CITED]
        ],
        never_cited=sorted(never, key=str.casefold)[:NEVER_CITED],
    )
