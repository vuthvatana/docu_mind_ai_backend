"""Shared documents, the daily limit, flashcards, study notes and suggested questions."""
import json, os, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

prompts, fail = [], [False]


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            data = {"embeddings": [[1.0, 0.5]] * len(body["input"])}
        else:
            system = body["messages"][0]["content"] if body.get("messages") else ""
            prompts.append(system + "\n" + (body["messages"][-1]["content"] if body.get("messages") else ""))
            reply = "It costs twelve dollars [1]."
            if "flashcards" in system:
                reply = json.dumps({"items": [{"front": "Price?", "back": "Twelve dollars"}, {"front": " price? ", "back": "again"}, {"front": "", "back": "x"}, {"front": "Opens?", "back": "(page 1) At nine"}]})
            elif "study notes" in system: reply = "## Main ideas\n- Tickets"
            elif "suggest what a user" in system: reply = json.dumps({"items": ["When does the museum open?", "when does the museum open", "What do tickets cost?", "Is there a cafe?", "x" * 400]})
            data = {"message": {"role": "assistant", "content": reply}, "capabilities": []}
        self.send_response(500 if fail[0] else 200); self.end_headers(); self.wfile.write(json.dumps(data).encode())
    def log_message(self, *args): pass


fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama); fake.daemon_threads = True
threading.Thread(target=fake.serve_forever, daemon=True).start()
os.environ.update(CHAT_MEMORY="false", RERANK="false", INTENT_CHECK="false", DATA_DIR=tempfile.mkdtemp(), LLM_PROVIDER="ollama", OLLAMA_URL=f"http://127.0.0.1:{fake.server_port}", OLLAMA_MODEL="m", OLLAMA_EMBEDDING_MODEL="e",
                  OLLAMA_PROXY="", GEMINI_BACKUP="false", WEB_SEARCH="false", AUTH_ENABLED="true", ALLOW_SIGNUP="true", DAILY_LIMIT="0", ADMIN_USERNAME="", COOKIE_SECURE="false", NO_PROXY="127.0.0.1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import services.ollama_client as oc
from config import settings
from main import app
from services import auth_service, site_settings, usage

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
import types as T; oc.time = T.SimpleNamespace(sleep=lambda s: None)
account = {"password": "password1"}
MUSEUM = ("museum.txt", ("Tickets cost twelve dollars. " * 20).encode(), "text/plain")
PRIVATE = ("diary.txt", ("My secret garden grows roses. " * 20).encode(), "text/plain")

with TestClient(app) as boss, TestClient(app) as dara, TestClient(app) as eve:
    for client, name in ((boss, "boss"), (dara, "dara"), (eve, "eve")):
        ok(f"{name} has an account", client.post("/api/auth/signup", json={"username": name, **account}).status_code == 201)
    settings.admin_username = "boss"

    def wait(client):
        for _ in range(200):
            docs = client.get("/api/documents").json()["documents"]
            if all(d["status"] != "processing" for d in docs): return docs
            time.sleep(0.05)

    ask = lambda client, text="What do tickets cost?", **more: client.post("/api/chat", json={"message": text, **more})

    # ---- Shared documents ----
    ok("only the admin can share", dara.post("/api/admin/documents", files={"file": MUSEUM}).status_code == 403 and dara.get("/api/admin/documents").status_code == 403 and TestClient(app).get("/api/admin/documents").status_code == 401)
    ok("without documents there is no answer", ask(dara).status_code == 409)
    shared = boss.post("/api/admin/documents", files={"file": MUSEUM}); ok("the admin shares a file", shared.status_code == 202 and shared.json()["shared"])
    sid = shared.json()["id"]
    docs = wait(dara); ok("everyone sees it, marked as shared", [(d["filename"], d["shared"]) for d in docs] == [("museum.txt", True)])
    r = ask(dara); ok("everyone can ask about it", r.status_code == 200 and r.json()["sources"][0]["document_id"] == sid)
    ok("...and use the tools on it", dara.post("/api/tools/summary", json={"document_id": sid}).status_code == 200)
    ok("users cannot delete or move it", dara.delete(f"/api/documents/{sid}").status_code == 404 and dara.patch(f"/api/documents/{sid}", json={"folder": "x"}).status_code == 404)
    ok("...or re-index it", dara.post("/api/documents/reindex").status_code == 409)
    ok("sharing the same file twice is refused", boss.post("/api/admin/documents", files={"file": MUSEUM}).status_code == 409)
    own = dara.post("/api/documents/upload", files={"file": PRIVATE}); ok("a user's own file is not shared", own.status_code == 202 and own.json()["shared"] is False)
    oid = own.json()["id"]; wait(dara)
    ok("others do not see it", oid not in eve.get("/api/documents").text and oid not in boss.get("/api/documents").text and "diary" not in boss.get("/api/admin/documents").text)
    prompts.clear(); ask(eve, "secret garden roses"); ok("...and never get it in an answer", "secret garden grows" not in "".join(prompts))
    ok("...also when naming it", ask(eve, document_ids=[oid]).status_code == 409 and eve.post("/api/tools/notes", json={"document_id": oid}).status_code == 404)
    ok("the admin cannot delete it as a shared file", boss.delete(f"/api/admin/documents/{oid}").status_code == 404)
    ok("own and shared are searched together", {s["filename"] for s in ask(dara).json()["retrieved"]} == {"museum.txt", "diary.txt"})
    ok("the admin re-indexes only shared files", boss.post("/api/admin/documents/reindex").json() == {"started": 1}); wait(dara)
    settings.ollama_embedding_model = "other"
    ok("another search model asks for a re-index", boss.get("/api/admin/documents").json()["needs_reindex"] and "Ask the admin" in ask(eve).json()["detail"])
    settings.ollama_embedding_model = "e"

    # ---- Flashcards and notes ----
    r = dara.post("/api/tools/flashcards", json={"document_id": sid, "count": 5}).json()
    ok("flashcards without empty or double ones", [c["front"] for c in r["cards"]] == ["Price?", "Opens?"] and r["cards"][1]["back"] == "At nine (page 1)")
    ok("study notes", dara.post("/api/tools/notes", json={"document_id": sid, "language": "km"}).json()["content"].startswith("## Main") and "Write in Khmer" in prompts[-1])

    # ---- Suggested questions ----
    r = ask(dara).json(); url = f"/api/chat/history/{r['conversation_id']}/messages/{r['message_id']}/suggestions"
    before = usage.used(auth_service.find_user("dara").id); prompts.clear()
    ok("suggestions leave out doubles and the question itself", dara.post(url).json()["questions"] == ["When does the museum open?", "Is there a cafe?"])
    ok("...know the passages", "Tickets cost twelve" in prompts[0])
    n = len(prompts); again = dara.post(url).json()["questions"]
    ok("...are made once, and are free", len(again) == 2 and len(prompts) == n and usage.used(auth_service.find_user("dara").id) == before)
    ok("...are saved", len(dara.get(f"/api/chat/history/{r['conversation_id']}").json()["messages"][-1]["suggestions"]) == 2)
    ok("others cannot ask for them", eve.post(url).status_code == 404)
    r = ask(dara).json(); fail[0] = True
    ok("a failure gives none", dara.post(f"/api/chat/history/{r['conversation_id']}/messages/{r['message_id']}/suggestions").json() == {"questions": []})

    # ---- The daily limit ----
    before = eve.get("/api/usage").json()["used"]
    ok("a failed question does not count", ask(eve).status_code >= 500 and eve.get("/api/usage").json() == {"limit": 0, "used": before}); fail[0] = False
    ok("only the admin sets the limit", eve.put("/api/admin/limit", json={"daily_limit": 9}).status_code == 403 and boss.put("/api/admin/limit", json={"daily_limit": -1}).status_code == 422)
    boss.put("/api/admin/limit", json={"daily_limit": before + 2})
    ok("the dashboard shows it", boss.get("/api/admin/overview").json()["daily_limit"] == before + 2 and site_settings.signup_allowed())
    ok("questions and tools both count", ask(eve).status_code == 200 and eve.post("/api/tools/quiz", json={"document_id": sid}).status_code in (200, 502) and eve.post("/api/tools/notes", json={"document_id": sid}).status_code in (200, 429))
    ask(eve); r = ask(eve); ok("then it stops, and says when to try again", r.status_code == 429 and "24 hours" in r.json()["detail"])
    ok("...for tools too", eve.post("/api/tools/notes", json={"document_id": sid}).status_code == 429)
    last = [json.loads(x) for x in eve.post("/api/chat/stream", json={"message": "hi"}).text.splitlines() if x.strip()][-1]
    ok("...and streamed answers", last["type"] == "error" and "24 hours" in last["detail"])
    eve.delete("/api/chat/history"); ok("deleting chats gives nothing back", ask(eve).status_code == 429)
    codes = []; boss.put("/api/admin/limit", json={"daily_limit": before + 4})
    threads = [threading.Thread(target=lambda: codes.append(ask(eve).status_code)) for _ in range(8)]
    [t.start() for t in threads]; [t.join() for t in threads]
    ok("asking many at once does not get past it", codes.count(200) == 2 and codes.count(429) == 6)
    ok("the admin has no limit", all(ask(boss).status_code == 200 for _ in range(before + 5)) and boss.get("/api/usage").json()["limit"] == 0)
    eid = auth_service.find_user("eve").id
    ok("the admin sees how much is used", next(u for u in boss.get("/api/admin/users").json()["users"] if u["id"] == eid)["recent_requests"] == before + 4)
    with auth_service.database() as db: db.execute("UPDATE requests SET at = at - 86401 WHERE user_id = ?", (eid,))
    ok("after 24 hours it starts again", ask(eve).status_code == 200 and usage.used(eid) == 1)
    boss.put("/api/admin/signup", json={"allowed": False}); ok("the two settings do not overwrite each other", site_settings.daily_limit() == before + 4 and not site_settings.signup_allowed())
    boss.delete(f"/api/admin/users/{eid}"); ok("deleting the account removes its count", eid not in usage.counts())
    ok("the admin can stop sharing", boss.delete(f"/api/admin/documents/{sid}").status_code == 204 and [d["filename"] for d in wait(dara)] == ["diary.txt"])
fake.shutdown()
print("ALL SHARING TESTS PASSED")
