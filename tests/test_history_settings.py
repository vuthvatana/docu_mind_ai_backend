import os, sys, time, tempfile, hashlib, re, math, json
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", CHUNK_SIZE="300", CHUNK_OVERLAP="50", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import services.ingestion_service as ing, services.retrieval_service as rs, services.rag_service as rag
from services.errors import GenerationError
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

def vec(text):
    v = [0.0] * 768
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) > 2: v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 768] += 1
    n = math.sqrt(sum(x*x for x in v)) or 1
    return [x / n for x in v]
ing.embed_documents = lambda texts, on_progress=None: [vec(t) for t in texts]
rs.embed_query = vec
sent, counter, fail = [], [0], [False]
def gen(question, chunks):
    sent.append((question, chunks)); counter[0] += 1
    if fail[0]: raise GenerationError("The Gemini rate limit or quota was reached. Wait a minute and try again.", status_code=429)
    return f"Answer number {counter[0]} [1]."
rag.generate_answer = gen
rag.rewrite_question = lambda question, history, memory="": question  # covered by test_followups.py

from main import app
def wait_all(c):
    for _ in range(300):
        docs = c.get("/api/documents").json()["documents"]
        if docs and all(d["status"] != "processing" for d in docs): return {d["filename"]: d for d in docs}
        time.sleep(0.1)
bio = "Photosynthesis is the process by which plants convert sunlight into chemical energy. Chlorophyll is the green pigment that absorbs sunlight. " * 12
fin = "The quarterly budget was approved on Friday. Marketing revenue increased while hiring costs were reduced across departments. " * 12

with TestClient(app) as c:
    # ---- settings ----
    r = c.get("/api/settings").json()
    ok("settings default from .env", (r["top_k"], r["chunk_size"], r["chunk_overlap"]) == (3, 300, 50) and r["stale_documents"] == 0 and r["limits"]["top_k_max"] == 10)
    for body, why in [({"top_k": 11, "chunk_size": 300, "chunk_overlap": 50}, "top_k too high"), ({"top_k": 0, "chunk_size": 300, "chunk_overlap": 50}, "top_k zero"),
                      ({"top_k": 3, "chunk_size": 100, "chunk_overlap": 0}, "chunk too small"), ({"top_k": 3, "chunk_size": 300, "chunk_overlap": 200}, "overlap over half"),
                      ({"top_k": 3, "chunk_size": 300, "chunk_overlap": -1}, "negative overlap"), ({"top_k": 3}, "missing fields")]:
        ok(f"reject settings: {why}", c.put("/api/settings", json=body).status_code == 422)
    r = c.put("/api/settings", json={"top_k": 3, "chunk_size": 300, "chunk_overlap": 400})
    ok("overlap error message is readable", "half of the chunk size" in r.json()["detail"][0]["msg"])

    for name, text in [("biology.txt", bio), ("finance.txt", fin)]:
        assert c.post("/api/documents/upload", files={"file": (name, text.encode(), "text/plain")}).status_code == 202
    docs = wait_all(c); n_bio_300 = docs["biology.txt"]["chunk_count"]
    ok(f"docs indexed with chunk 300 ({n_bio_300} chunks)", all(d["status"] == "indexed" for d in docs.values()) and n_bio_300 > 4)

    r = c.put("/api/settings", json={"top_k": 5, "chunk_size": 600, "chunk_overlap": 100}).json()
    ok("saved, existing docs now flagged stale", (r["top_k"], r["chunk_size"]) == (5, 600) and r["stale_documents"] == 2)
    ok("settings persisted to disk", json.load(open(os.path.join(tmp, "app_settings.json")))["top_k"] == 5)
    c.post("/api/chat", json={"message": "chlorophyll sunlight"}); ok("top_k from settings used by chat (5)", len(sent[-1][1]) == 5)
    c.post("/api/chat", json={"message": "chlorophyll sunlight", "top_k": 2}); ok("per-request top_k still overrides", len(sent[-1][1]) == 2)

    r = c.post("/api/documents/reindex"); ok("reindex accepted for 2 docs", r.status_code == 202 and r.json()["started"] == 2)
    docs = wait_all(c); n_bio_600 = docs["biology.txt"]["chunk_count"]
    ok(f"reindexed with bigger chunks ({n_bio_300} -> {n_bio_600})", all(d["status"] == "indexed" for d in docs.values()) and n_bio_600 < n_bio_300)
    ok("no stale documents after reindex", c.get("/api/settings").json()["stale_documents"] == 0)
    from services import vector_store
    ok("no leftover/duplicate chunks in Chroma", vector_store.count_chunks() == sum(d["chunk_count"] for d in docs.values()))
    c.put("/api/settings", json={"top_k": 3, "chunk_size": 600, "chunk_overlap": 100})

    # ---- document scope ----
    ids = {n: d["id"] for n, d in docs.items()}
    c.post("/api/chat", json={"message": "chlorophyll sunlight plants", "document_ids": [ids["finance.txt"]]})
    ok("scope: only the selected document is searched", {ch.filename for ch in sent[-1][1]} == {"finance.txt"})
    c.post("/api/chat", json={"message": "chlorophyll sunlight", "document_ids": [ids["finance.txt"], ids["biology.txt"]]})
    ok("scope with two documents works", {ch.filename for ch in sent[-1][1]} <= {"finance.txt", "biology.txt"})
    c.post("/api/chat", json={"message": "chlorophyll sunlight", "document_ids": []}); ok("empty scope = all documents", len(sent[-1][1]) == 3)
    before = len(sent); r = c.post("/api/chat", json={"message": "hello there", "document_ids": ["nope"]})
    ok("unknown document id -> 409, no Gemini call", r.status_code == 409 and "selected documents" in r.json()["detail"] and len(sent) == before)

    # ---- conversations ----
    ok("history starts with the earlier test chats", len(c.get("/api/chat/history").json()["conversations"]) >= 1)
    c.delete("/api/chat/history")
    ok("clear all history", c.get("/api/chat/history").json()["conversations"] == [])
    q1 = "  What does   chlorophyll absorb in photosynthesis?  "
    r1 = c.post("/api/chat", json={"message": q1}).json(); cid = r1["conversation_id"]
    ok("first question creates a conversation", len(cid) > 10 and r1["message_id"])
    h = c.get("/api/chat/history").json()["conversations"]
    ok("title is the whitespace-collapsed question", h[0]["title"] == "What does chlorophyll absorb in photosynthesis?" and h[0]["message_count"] == 2)
    r2 = c.post("/api/chat", json={"message": "And the budget?", "conversation_id": cid}).json()
    ok("follow-up joins the same conversation", r2["conversation_id"] == cid)
    d = c.get(f"/api/chat/history/{cid}").json()
    ok("4 messages in order user/assistant/user/assistant", [m["role"] for m in d["messages"]] == ["user", "assistant", "user", "assistant"] and d["messages"][2]["content"] == "And the budget?")
    a = d["messages"][1]; ok("assistant message keeps sources and retrieved passages", len(a["sources"]) >= 1 and len(a["retrieved"]) == 3 and a["answered"] is True and a["sources"][0]["excerpt"])

    last_before = d["messages"][3]["content"]
    r3 = c.post("/api/chat", json={"message": "And the budget?", "conversation_id": cid, "regenerate": True}).json()
    d = c.get(f"/api/chat/history/{cid}").json()
    ok("regenerate replaces the last answer, no duplicate question", len(d["messages"]) == 4 and d["messages"][3]["content"] != last_before and d["messages"][3]["id"] == r3["message_id"] and [m["content"] for m in d["messages"]].count("And the budget?") == 1)
    r4 = c.post("/api/chat", json={"message": "Retry me", "regenerate": True}).json()
    d4 = c.get(f"/api/chat/history/{r4['conversation_id']}").json()
    ok("regenerate with no conversation (after a failed first try) starts one cleanly", [m["role"] for m in d4["messages"]] == ["user", "assistant"])

    n = counter[0]; r = c.post("/api/chat", json={"message": "x", "conversation_id": "deadbeef"})
    ok("unknown conversation -> 404 and Gemini not called", r.status_code == 404 and counter[0] == n)
    fail[0] = True; count_before = len(c.get("/api/chat/history").json()["conversations"])
    r = c.post("/api/chat", json={"message": "this will fail"}); ok("Gemini failure -> 429", r.status_code == 429)
    r = c.post("/api/chat", json={"message": "this fails too", "conversation_id": cid}); fail[0] = False
    ok("failed requests are not saved", len(c.get("/api/chat/history").json()["conversations"]) == count_before and len(c.get(f"/api/chat/history/{cid}").json()["messages"]) == 4)

    long_q = "word " * 40
    rl = c.post("/api/chat", json={"message": long_q.strip()}).json()
    t = [x for x in c.get("/api/chat/history").json()["conversations"] if x["id"] == rl["conversation_id"]][0]["title"]
    ok("long titles truncated with ellipsis", len(t) <= 60 and t.endswith("…"))
    order = [x["id"] for x in c.get("/api/chat/history").json()["conversations"]]
    c.post("/api/chat", json={"message": "bump this one", "conversation_id": cid})
    ok("most recently active conversation is listed first", c.get("/api/chat/history").json()["conversations"][0]["id"] == cid and len(order) >= 3)

    # persistence across a restart
    from services.conversation_store import ConversationStore
    from pathlib import Path
    reloaded = ConversationStore(Path(tmp) / "conversations.json")
    ok("conversations survive a restart", len(reloaded.get(cid).messages) == 6 and reloaded.list()[0].id == cid)

    ok("delete one conversation", c.delete(f"/api/chat/history/{cid}").json()["deleted"] is True)
    ok("deleted conversation is gone (404 on get/delete)", c.get(f"/api/chat/history/{cid}").status_code == 404 and c.delete(f"/api/chat/history/{cid}").status_code == 404)
    left = len(c.get("/api/chat/history").json()["conversations"]); ok("clear all returns count", c.delete("/api/chat/history").json()["deleted"] == left)
    open(os.path.join(tmp, "conversations.json"), "w").write("{not json")
    ok("damaged history file does not crash", ConversationStore(Path(tmp) / "conversations.json").list() == [])
print("ALL PHASE 4 BACKEND TESTS PASSED")
