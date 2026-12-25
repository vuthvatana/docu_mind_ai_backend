"""The dashboard: figures counted from the user's own documents and saved chats."""
import os, sys, tempfile
from datetime import datetime, timezone

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from main import app
from schemas.chat import ChatMessageOut, SourceReference
from services import dashboard
from services.conversation_store import store
from services.document_registry import DocumentRecord, registry

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)


def add_doc(doc_id, kind="pdf", status="indexed", owner="local", folder=None, chunks=4):
    registry.add(DocumentRecord(
        id=doc_id, owner_id=owner, filename=f"{doc_id}.{kind}", file_type=kind, size_bytes=1000,
        status=status, chunk_count=chunks, uploaded_at="2026-12-01T00:00:00+00:00",
        content_hash=doc_id, stored_filename=f"{doc_id}.{kind}", folder=folder,
    ))


def source(doc_id, index=1):
    return SourceReference(index=index, document_id=doc_id, filename=f"{doc_id}.pdf", page=1, excerpt="x", score=0.5)


def answer(when, origin="documents", answered=True, sources=(), feedback=None):
    return ChatMessageOut(id=when, role="assistant", content="a", answered=answered, origin=origin,
                          sources=list(sources), feedback=feedback, created_at=when)


add_doc("lease", folder="Contracts")
add_doc("nda", folder="Contracts")
add_doc("notes", kind="txt")
add_doc("slides", kind="pptx", status="failed", chunks=0)
add_doc("new", kind="docx", status="processing", chunks=0)
add_doc("theirs", owner="someone-else")

chat = None
for question, reply in [
    ("What is the rent?", answer("2026-12-22T09:00:00+00:00", sources=[source("lease"), source("lease", 2)], feedback="up")),
    ("And the deposit?", answer("2026-12-21T20:00:00+00:00", sources=[source("lease"), source("nda")])),
    ("Who won the match?", answer("2026-12-20T08:00:00+00:00", origin="web", feedback="down")),
    ("Tell me a joke", answer("2026-12-15T08:00:00+00:00", origin="general")),
    ("What is the CEO's name?", answer("2026-12-10T08:00:00+00:00", answered=False, feedback="down")),
    ("Old question", answer("2026-10-01T08:00:00+00:00", sources=[source("notes")])),
]:
    chat = store.save_exchange(chat, question, reply).id
store.save_exchange(None, "Their question", answer("2026-12-22T08:00:00+00:00", sources=[source("theirs")], feedback="down"), owner_id="someone-else")

d = dashboard.build("local", 30, now=NOW)
docs = d.documents
ok("documents: totals by status", (docs.total, docs.indexed, docs.processing, docs.failed) == (5, 3, 1, 1))
ok("documents: passages of usable documents, size and folders", docs.passages == 12 and docs.size_bytes == 5000 and docs.folders == 1)
ok("documents: by type, most first, with readable names", [(t.name, t.count) for t in docs.by_type][:1] == [("PDF", 2)] and {t.name for t in docs.by_type} == {"PDF", "Text", "PowerPoint", "Word"})
ok("another account's documents are not counted", "theirs" not in str(d.model_dump()))

ok("questions in the last 30 days, the old one left out", d.questions == 5)
ok("one entry per day, oldest first, ending today", len(d.questions_per_day) == 30 and d.questions_per_day[-1].date == "2026-12-22" and d.questions_per_day[0].date == "2026-11-23")
per_day = {day.date: day.count for day in d.questions_per_day}
ok("days are counted in UTC by default", per_day["2026-12-22"] == 1 and per_day["2026-12-21"] == 1 and per_day["2026-12-19"] == 0)
ok("outcomes: documents, web, general, not found", d.outcomes == {"documents": 2, "web": 1, "general": 1, "not_found": 1})
ok("ratings are counted", (d.ratings_up, d.ratings_down) == (1, 2))
ok("low-rated answers: newest first, with their question and chat", [a.question for a in d.low_rated] == ["Who won the match?", "What is the CEO's name?"] and d.low_rated[0].conversation_id == chat)
ok("most cited: once per answer, most first", [(c.filename, c.count) for c in d.most_cited] == [("lease.pdf", 2), ("nda.pdf", 1)])
ok("never cited: indexed documents only, none failed or processing", d.never_cited == ["notes.txt"])

local = {day.date: day.count for day in dashboard.build("local", 30, 420, now=NOW).questions_per_day}
ok("in Cambodia (UTC+7) 20:00 UTC is already the next day", local["2026-12-22"] == 2 and local["2026-12-21"] == 0)
week = dashboard.build("local", 7, now=NOW)
ok("7 days: older answers drop out everywhere", week.questions == 3 and week.ratings_down == 1 and week.outcomes["general"] == 0 and len(week.questions_per_day) == 7)
ok("the period before is counted, to compare with", week.questions_before == 2 and d.questions_before == 0)
ok("90 days includes the old question and its document", dashboard.build("local", 90, now=NOW).questions == 6 and dashboard.build("local", 90, now=NOW).never_cited == [])

registry.remove("nda")
ok("a deleted document is no longer listed as cited", [c.filename for c in dashboard.build("local", 30, now=NOW).most_cited] == ["lease.pdf"])

empty = dashboard.build("nobody", 30, now=NOW)
ok("an account with nothing yet gets zeros, not errors", empty.documents.total == 0 and empty.questions == 0 and empty.most_cited == [] and sum(empty.outcomes.values()) == 0)

client = TestClient(app)
r = client.get("/api/dashboard", params={"days": 7, "utc_offset": 420})
ok("HTTP: the endpoint answers", r.status_code == 200 and r.json()["days"] == 7 and len(r.json()["questions_per_day"]) == 7)
ok("HTTP: only 7, 30 or 90 days", client.get("/api/dashboard", params={"days": 12}).status_code == 422)
ok("HTTP: an impossible time zone is refused", client.get("/api/dashboard", params={"utc_offset": 9999}).status_code == 422)

print("\nAll dashboard checks passed.")
