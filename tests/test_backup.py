"""Gemini answers while Ollama cannot be reached; and the admin's status page and sign-up switch."""
import json, os, sys, tempfile, threading, time, types as pytypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

calls, up = [], [True]  # what the fake Ollama was asked, and whether it is on


class FakeOllama(BaseHTTPRequestHandler):
    def reply(self, data):
        if not up[0]:
            self.connection.close(); return
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(data).encode())
    def do_GET(self):
        self.reply({"version": "9.9"} if self.path == "/api/version" else {"models": [{"name": "chat-model:latest"}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        calls.append(self.path)
        self.reply({"embeddings": [[1.0, 0.5]] * len(body["input"])} if self.path == "/api/embed" else {"message": {"role": "assistant", "content": "From Ollama [1]."}, "capabilities": []})
    def log_message(self, *args): pass


fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama); fake.daemon_threads = True
threading.Thread(target=fake.serve_forever, daemon=True).start()
os.environ.update(CHAT_MEMORY="false", RERANK="false", INTENT_CHECK="false", DATA_DIR=tempfile.mkdtemp(), LLM_PROVIDER="ollama", OLLAMA_URL=f"http://127.0.0.1:{fake.server_port}",
                  OLLAMA_MODEL="chat-model", OLLAMA_EMBEDDING_MODEL="search-model", OLLAMA_PROXY="", GEMINI_API_KEY="fake-key-for-test", GEMINI_BACKUP="true", WEB_SEARCH="false",
                  AUTH_ENABLED="true", ALLOW_SIGNUP="true", ADMIN_USERNAME="", COOKIE_SECURE="false", NO_PROXY="127.0.0.1", LOG_QUESTIONS="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import agents.general_chat.general_chat as general, agents.rewriter.question_rewriter as rewriter
import services.document_tools as tools, services.gemini_service as gs, services.ollama_client as oc
from config import on_backup, settings
from services import backup, problems, site_settings
from main import app

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
oc.time = pytypes.SimpleNamespace(sleep=lambda seconds: None)
asked = []  # what Gemini was asked


class Models:
    def generate_content(self, **request):
        asked.append(str(request["contents"])); return pytypes.SimpleNamespace(text="From Gemini [1].")
    def generate_content_stream(self, **request): yield self.generate_content(**request)


for module in (general, rewriter, tools, gs):
    module.get_client = lambda: pytypes.SimpleNamespace(models=Models())


def switch(on):
    up[0] = on; backup.forget(); calls.clear(); asked.clear()


with TestClient(app) as c:
    c.post("/api/auth/signup", json={"username": "boss", "password": "password1"})
    text = "The harbour museum opens at nine. " * 12 + "\n\n" + "Tickets cost twelve dollars for adults. " * 12
    c.post("/api/documents/upload", files={"file": ("museum.txt", text.encode(), "text/plain")})
    for _ in range(200):
        doc = c.get("/api/documents").json()["documents"][0]
        if doc["status"] != "processing": break
        time.sleep(0.05)
    ask = lambda message, **more: c.post("/api/chat", json={"message": message, **more})

    # ---- Ollama is on ----
    switch(True); r = ask("What do tickets cost?").json()
    ok("Ollama answers when it is on", r["answer"].startswith("From Ollama") and not r["backup"] and not asked)

    # ---- Ollama is off ----
    switch(False); r = ask("What do tickets cost?").json()
    ok("Gemini answers when Ollama is off", r["answer"].startswith("From Gemini") and r["backup"] and r["model"] == settings.gemini_model)
    ok("...with passages found by their words", "twelve dollars" in "".join(asked) and r["sources"] and "/api/embed" not in calls)
    saved = c.get(f"/api/chat/history/{r['conversation_id']}").json()["messages"][-1]
    ok("...and the saved answer says so", saved["backup"] is True)
    asked.clear(); r = ask("Zusammenfassung bitte").json()
    ok("a question without words in common gets how the document begins", "harbour museum" in "".join(asked))
    ok("general chat works too", ask("Hello", mode="general").json()["backup"])
    ok("document tools work too", c.post("/api/tools/summary", json={"document_id": doc["id"]}).json()["content"].startswith("From Gemini"))
    lines = [json.loads(l) for l in c.post("/api/chat/stream", json={"message": "What do tickets cost?"}).text.splitlines() if l.strip()]
    ok("streamed answers too", lines[-1]["type"] == "done" and lines[-1]["response"]["backup"])
    ok("the backup ends with the request", on_backup.get() is False and settings.use_ollama)

    switch(True); r = ask("What do tickets cost?").json()
    ok("Ollama takes over again when it is back", r["answer"].startswith("From Ollama") and not r["backup"])

    # ---- Nothing goes to Google unless it was switched on ----
    settings.gemini_backup = False; switch(False); r = ask("What do tickets cost?")
    ok("without GEMINI_BACKUP nothing is sent to Gemini", r.status_code in (502, 503) and "Ollama" in r.json()["detail"] and not asked)
    settings.gemini_backup = True

    # ---- The admin's status page ----
    ok("the status needs the admin", c.get("/api/admin/status").status_code == 403)
    settings.admin_username = "boss"
    s = c.get("/api/admin/status").json()
    ok("the status shows that Ollama is off", s["ollama_reachable"] is False and s["gemini_backup"] and s["problems"])
    switch(True); s = c.get("/api/admin/status").json()
    ok("...and on, with a model that is missing", s["ollama_reachable"] and s["ollama_version"] == "9.9" and s["missing_models"] == ["search-model"])
    import logging
    logging.getLogger("services.test").warning("Could not read %s", "SECRET-QUESTION")
    logging.getLogger("library").error("SECRET-TEXT")
    body = c.get("/api/admin/status").text
    ok("problems never show what people ask", "Could not read …" in body and "SECRET" not in body and "tickets cost" not in body)
    problems.add("A", "same"); problems.add("A", "same")
    ok("a repeated problem is counted", problems.recent()[0]["count"] == 2)

    # ---- Sign-up ----
    with TestClient(app) as guest:
        sign_up = lambda name: guest.post("/api/auth/signup", json={"username": name, "password": "password1"}).status_code
        ok("sign-up is as in .env at first", site_settings.signup_allowed() and guest.put("/api/admin/signup", json={"allowed": True}).status_code == 401)
        ok("the admin can close it", c.put("/api/admin/signup", json={"allowed": False}).status_code == 204 and sign_up("dara") == 403 and guest.get("/api/auth/me").json()["signup_allowed"] is False)
        make = lambda name, password="password1": c.post("/api/admin/users", json={"username": name, "password": password}).status_code
        ok("the admin can still make accounts", make("dara") == 204 and guest.post("/api/auth/login", json={"username": "dara", "password": "password1"}).status_code == 200)
        ok("...with the usual rules", (make("dara"), make("x"), make("sokha", "short"), make("BOSS")) == (409, 422, 422, 409))
        ok("...and stays signed in as the admin", c.get("/api/admin/me").json()["username"] == "boss")
        ok("others cannot make accounts", guest.post("/api/admin/users", json={"username": "eve", "password": "password1"}).status_code == 403)
        site_settings._path().write_text("damaged"); ok("a damaged file keeps sign-up closed", sign_up("eve") == 403)
        c.put("/api/admin/signup", json={"allowed": True}); ok("the admin can open it again", sign_up("eve") == 201)
fake.shutdown()
print("ALL BACKUP TESTS PASSED")
