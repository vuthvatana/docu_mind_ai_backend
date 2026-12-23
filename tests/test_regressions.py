"""Regression tests for bugs that lost data or gave wrong answers."""
import os, sys, time, tempfile
from pathlib import Path

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", CHUNK_SIZE="300", CHUNK_OVERLAP="50", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import services.ingestion_service as ing, services.retrieval_service as rs, services.rag_service as rag
from services import vector_store
from services.conversation_store import ConversationStore
from services.document_registry import DocumentRegistry, registry
from services.errors import EmbeddingError, GenerationError, VectorStoreError

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
VECTOR = [1.0] + [0.0] * 767
state = {"embed_fails": False, "reply": "Answer [1]."}


def fake_embed(texts, on_progress=None):
    if state["embed_fails"]:
        raise EmbeddingError("The Gemini rate limit or quota was reached.", status_code=429)
    return [VECTOR for _ in texts]


def fake_generate(question, chunks):
    if state["reply"] is None:
        raise GenerationError("The Gemini rate limit or quota was reached.", status_code=429)
    return state["reply"]


ing.embed_documents, rs.embed_query, rag.generate_answer = fake_embed, lambda text: VECTOR, fake_generate
rag.rewrite_question = lambda question, history, memory="": question  # covered by test_followups.py

from main import app


def wait_all(c):
    for _ in range(200):
        docs = c.get("/api/documents").json()["documents"]
        if all(d["status"] != "processing" for d in docs):
            return {d["filename"]: d for d in docs}
        time.sleep(0.05)
    sys.exit("FAIL documents never finished processing")


def ask(c, question, reply, **extra):
    state["reply"] = reply
    return c.post("/api/chat", json={"message": question, **extra})


with TestClient(app) as c:
    c.post("/api/documents/upload", files={"file": ("a.txt", b"Hello regression world. " * 60, "text/plain")})
    doc = wait_all(c)["a.txt"]
    doc_id, chunks = doc["id"], doc["chunk_count"]
    ok("document indexed", doc["status"] == "indexed" and chunks > 1)

    # ---- 1. "Try again" after a failed question must keep the previous answer ----
    cid = ask(c, "Q1", "A1 [1].").json()["conversation_id"]
    ok("second question fails", ask(c, "Q2", None, conversation_id=cid).status_code == 429)
    ask(c, "Q2", "A2 [1].", conversation_id=cid, regenerate=True)
    texts = lambda: [m["content"] for m in c.get(f"/api/chat/history/{cid}").json()["messages"]]
    ok("retrying a failed question keeps the earlier answer", texts() == ["Q1", "A1 [1].", "Q2", "A2 [1]."])
    ask(c, "Q2", "A2 new [1].", conversation_id=cid, regenerate=True)
    ok("regenerate still replaces the answer to the same question", texts() == ["Q1", "A1 [1].", "Q2", "A2 new [1]."])

    # ---- 2. A failed re-index must keep the working index ----
    state["embed_fails"] = True
    c.post("/api/documents/reindex")
    d = wait_all(c)["a.txt"]
    ok("failed re-index keeps document and chunks", d["status"] == "indexed" and d["chunk_count"] == chunks and vector_store.count_chunks(doc_id) == chunks)
    ok("failed re-index explains why", "previous index is still in use" in d["error"] and "rate limit" in d["error"])
    ok("chat still works after a failed re-index", ask(c, "Q", "Yes [1].").status_code == 200)
    state["embed_fails"] = False
    c.post("/api/documents/reindex")
    d = wait_all(c)["a.txt"]
    ok("successful re-index clears the error", d["status"] == "indexed" and d["error"] is None)

    real_add = vector_store.add_chunks
    def broken_add(*args): raise VectorStoreError("The vector database rejected the data.")
    vector_store.add_chunks = broken_add
    c.post("/api/documents/reindex")
    d = wait_all(c)["a.txt"]
    ok("failure after the old chunks were removed is reported as failed", d["status"] == "failed" and d["chunk_count"] == 0)
    vector_store.add_chunks = real_add
    c.post("/api/documents/reindex")
    ok("...and can be re-indexed", wait_all(c)["a.txt"]["status"] == "indexed")

    # ---- 3. NOT_FOUND detection ----
    for reply in [
        "Not found in the 2023 report, but the 2024 report lists $5M [1].",
        "Not foundational, but helpful [1].",
        "The server replies with NOT_FOUND when the record is missing [1].",
        "NOT_FOUND is the status returned for missing records [1].",
        "Missing records return `NOT_FOUND`",
    ]:
        r = ask(c, "Q", reply).json()
        ok(f"kept as an answer: {reply[:45]!r}", r["answered"] and r["answer"] == reply)
    for reply in [
        "NOT_FOUND", "**NOT_FOUND**", "Not found.", "NOT_FOUND. The excerpts cover other things.",
        "NOT_FOUND\n\nThe excerpts discuss [1] only.", "The excerpts do not cover this. NOT_FOUND",
        "The excerpts do not cover this.\n\n**NOT_FOUND**",
        "NOT_FOUND The excerpts do not mention it.", "**NOT_FOUND** The excerpts do not mention it.",
    ]:
        r = ask(c, "Q", reply).json()
        ok(f"treated as a refusal: {reply[:45]!r}", not r["answered"] and r["sources"] == [])
    r = ask(c, "Q", "The budget is $5M [1]. The date is missing.\nNOT_FOUND").json()
    ok("cited partial answer is kept without the token", r["answered"] and r["answer"] == "The budget is $5M [1]. The date is missing.")

    # ---- 4. Failed documents must never be searched ----
    registry.update(doc_id, status="failed")
    ok("leftover chunks of a failed document are not searched", vector_store.count_chunks(doc_id) > 0 and ask(c, "Q", "Yes [1].").status_code == 409)
    ok("...not even when selected", ask(c, "Q", "Yes [1].", document_ids=[doc_id]).status_code == 409)
    registry.update(doc_id, status="processing", progress=40)

# Restart during a re-index, before the old chunks were replaced.
with TestClient(app) as c:
    d = wait_all(c)["a.txt"]
    ok("restart mid re-index restores the old index", d["status"] == "indexed" and "restart" in d["error"])
    ok("...and it can be searched", ask(c, "Q", "Yes [1].").status_code == 200)
    # Restart when only some of the chunks had been written.
    vector_store._get_collection().delete(ids=[f"{doc_id}:0"])
    registry.update(doc_id, status="processing")

with TestClient(app) as c:
    ok("restart with partial chunks -> failed and cleaned up", wait_all(c)["a.txt"]["status"] == "failed" and vector_store.count_chunks(doc_id) == 0)
    # With its chunks gone, a failing re-index must not claim the old index still works.
    ok("...and no longer counts as having passages", wait_all(c)["a.txt"]["chunk_count"] == 0)
    state["embed_fails"] = True
    c.post("/api/documents/reindex")
    ok("...so a failed re-index stays failed", wait_all(c)["a.txt"]["status"] == "failed")
    state["embed_fails"] = False

# ---- 5. Damaged data files are kept, not overwritten ----
for label, cls, stem in [("documents", DocumentRegistry, "reg"), ("conversations", ConversationStore, "conv")]:
    for number, damaged in enumerate([b'[{"id": "cut off', b"[1, 2]", b"\xff\xfe\x00bad"]):
        folder = Path(tempfile.mkdtemp())
        path = folder / f"{stem}.json"
        path.write_bytes(damaged)
        store = cls(path)
        empty = store.list() == []
        store._save()
        backups = list(folder.glob(f"{stem}.damaged-*.json"))
        ok(f"damaged {label} file #{number + 1} is backed up", empty and len(backups) == 1 and backups[0].read_bytes() == damaged and path.read_text() == "[]")

# ---- 6. Switching between Gemini and Ollama ----
from config import settings
with TestClient(app) as c:
    for d in c.get("/api/documents").json()["documents"]: c.delete(f"/api/documents/{d['id']}")
    doc = c.post("/api/documents/upload", files={"file": ("switch.txt", b"The code is 42. " * 10, "text/plain")}).json()["id"]
    wait_all(c)
    stale = lambda: c.get("/api/settings").json()["stale_documents"]
    ok("a fresh document is not stale", stale() == 0)
    settings.llm_provider = "ollama"
    ok("another embedding model makes it stale", stale() == 1)
    r = c.post("/api/chat", json={"message": "What is the code?"})
    ok("...and the chat says to re-index", r.status_code == 409 and "re-index" in r.json()["detail"])
    c.post("/api/documents/reindex"); wait_all(c)
    ok("re-indexing makes it searchable again", stale() == 0 and ask(c, "Q", "Yes [1].").status_code == 200)
    ok("...and leaves no chunks of the old model", vector_store.count_chunks(doc) == registry.get(doc).chunk_count)
    settings.llm_provider = "gemini"
    c.delete(f"/api/documents/{doc}")
    ok("deleting removes the chunks of every model", vector_store.count_chunks(doc) == 0)

print("ALL REGRESSION TESTS PASSED")
