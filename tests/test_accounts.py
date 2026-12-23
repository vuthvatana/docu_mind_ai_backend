"""Accounts: signing up and in, sessions, and that nobody can reach another user's data."""
import os, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path

tmp = tempfile.mkdtemp()
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", CHUNK_SIZE="300", CHUNK_OVERLAP="50",
                  WEB_SEARCH="false", AUTH_ENABLED="true", ALLOW_SIGNUP="true", COOKIE_SECURE="false")
sys.path.insert(0, BACKEND)
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
import services.document_tools as tools, services.ingestion_service as ing
import services.rag_service as rag, services.retrieval_service as rs
from config import settings
from services import app_settings, auth_service as auth
from services.conversation_store import store
from services.document_registry import registry

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
VECTOR = [1.0] + [0.0] * 767
ing.embed_documents, rs.embed_query = lambda texts, on_progress=None: [VECTOR for _ in texts], lambda text: VECTOR
rag.rewrite_question = lambda question, history, memory="": question
shown = []
def fake_generate(question, chunks, on_text=None): shown.append([c.filename for c in chunks]); return "Yes [1]."
rag.generate_answer = fake_generate
tools._ask = lambda *a, **k: "Summary"
from main import app


def upload(c, name, text):
    r = c.post("/api/documents/upload", files={"file": (name, text.encode(), "text/plain")})
    for _ in range(200):
        if r.status_code != 202 or all(d["status"] != "processing" for d in c.get("/api/documents").json()["documents"]): return r
        time.sleep(0.05)


# ---- Data from before accounts ----
settings.auth_enabled = False
with TestClient(app) as c:
    ok("accounts off: the app works without signing in", c.get("/api/auth/me").json() == {"auth_enabled": False, "signup_allowed": True, "username": ""})
    upload(c, "old.txt", "Old notes. " * 30)
    c.post("/api/chat", json={"message": "Old question"})
    c.put("/api/settings", json={"top_k": 7, "chunk_size": 300, "chunk_overlap": 50})
    ok("accounts off: no sign-up", c.post("/api/auth/signup", json={"username": "dara", "password": "password1"}).status_code == 404)
settings.auth_enabled = True

with TestClient(app) as a, TestClient(app) as b, TestClient(app) as guest:
    # ---- Every route is protected ----
    public = {"/api/health", "/api/auth/me", "/api/auth/signup", "/api/auth/login", "/api/auth/logout"}
    paths = guest.get("/openapi.json").json()["paths"]
    checked = 0
    for path, methods in paths.items():
        for method in methods:
            if path in public: continue
            checked += 1
            r = guest.request(method.upper(), path.replace("{document_id}", "x").replace("{conversation_id}", "x"), json={"message": "q"})
            if r.status_code != 401: ok(f"{method} {path} needs sign-in (got {r.status_code})", False)
    ok(f"all {checked} personal routes refuse visitors", checked >= 14)
    ok("a made-up cookie does not help", guest.get("/api/documents", headers={"cookie": "documind_session=guess"}).status_code == 401)

    # ---- Signing up ----
    sign_up = lambda c, u, p="password1": c.post("/api/auth/signup", json={"username": u, "password": p})
    for u, p, why in [("ab", "password1", "short name"), ("a b c", "password1", "spaces"), ("x" * 33, "password1", "long name"), ("dara", "1234567", "short password"), ("dara", "x" * 200, "huge password")]:
        ok(f"refused: {why}", sign_up(guest, u, p).status_code == 422)
    r = sign_up(a, "Dara"); cookie = r.headers["set-cookie"].lower()
    ok("signing up signs in", r.status_code == 201 and a.get("/api/auth/me").json()["username"] == "Dara")
    ok("the cookie is protected", "httponly" in cookie and "samesite=lax" in cookie)
    ok("the same name in other letters is taken", sign_up(guest, "dARA").status_code == 409)
    ok("the first account takes over the earlier data", [d["filename"] for d in a.get("/api/documents").json()["documents"]] == ["old.txt"] and len(a.get("/api/chat/history").json()["conversations"]) == 1 and a.get("/api/settings").json()["top_k"] == 7)
    ok("Khmer names work", sign_up(b, "សុខា").status_code == 201)
    ok("later accounts start empty", b.get("/api/documents").json()["documents"] == [] and b.get("/api/chat/history").json()["conversations"] == [] and b.get("/api/settings").json()["top_k"] == 3)

    raw = Path(tmp, "users.db").read_bytes()
    ok("neither passwords nor session tokens are stored", b"password1" not in raw and a.cookies["documind_session"].encode() not in raw)

    # ---- One user cannot reach another's data ----
    doc = a.get("/api/documents").json()["documents"][0]["id"]; chat = a.get("/api/chat/history").json()["conversations"][0]["id"]
    ok("b cannot chat without own documents", b.post("/api/chat", json={"message": "q"}).status_code == 409)
    ok("b cannot search a's document by id", b.post("/api/chat", json={"message": "q", "document_ids": [doc]}).status_code == 409)
    ok("b can upload the same file as a", upload(b, "old.txt", "Old notes. " * 30).status_code == 202)
    upload(b, "secret.txt", "Secret of b. " * 30)
    shown.clear(); a.post("/api/chat", json={"message": "secret"}); b.post("/api/chat", json={"message": "q", "document_ids": [doc]})
    ok("answers use only the user's own documents", shown and all(name == "old.txt" for name in shown[0]) and len(shown) == 1)
    ok("b cannot read, continue or delete a's chat", b.get(f"/api/chat/history/{chat}").status_code == 404 and b.post("/api/chat", json={"message": "q", "conversation_id": chat}).status_code == 404 and b.post("/api/chat/stream", json={"message": "q", "conversation_id": chat}).status_code == 404 and b.delete(f"/api/chat/history/{chat}").status_code == 404)
    ok("b cannot delete or summarize a's document", b.delete(f"/api/documents/{doc}").status_code == 404 and b.post("/api/tools/summary", json={"document_id": doc}).status_code == 404 and b.post("/api/tools/quiz", json={"document_id": doc}).status_code == 404)
    mine = b.get("/api/documents").json()["documents"][0]["id"]
    ok("b cannot compare with a's document", b.post("/api/tools/compare", json={"document_ids": [mine, doc]}).status_code == 404)
    ok("re-indexing covers only own documents", b.post("/api/documents/reindex").json()["started"] == 2)
    time.sleep(0.5)
    b.put("/api/settings", json={"top_k": 9, "chunk_size": 400, "chunk_overlap": 50})
    ok("settings are separate", a.get("/api/settings").json()["top_k"] == 7 and b.get("/api/settings").json()["top_k"] == 9)
    b.delete("/api/chat/history"); ok("clearing history clears only one's own", a.get(f"/api/chat/history/{chat}").status_code == 200)
    ok("internal fields stay hidden", "owner_id" not in a.get("/api/documents").json()["documents"][0])

    # ---- Signing in and out ----
    log_in = lambda c, u, p: c.post("/api/auth/login", json={"username": u, "password": p})
    ok("wrong password and unknown name look the same", log_in(guest, "dara", "nope").json() == log_in(guest, "nobody", "nope").json())
    ok("signing in works in other letter case", log_in(guest, " DARA ", "password1").status_code == 200 and len(guest.get("/api/documents").json()["documents"]) == 1)
    token = guest.cookies["documind_session"]; guest.post("/api/auth/logout")
    ok("signing out ends the session itself", guest.get("/api/documents").status_code == 401 and guest.get("/api/documents", headers={"cookie": f"documind_session={token}"}).status_code == 401)

    log_in(guest, "dara", "password1")
    change = lambda c, old, new: c.post("/api/auth/password", json={"current_password": old, "new_password": new})
    ok("changing the password needs the current one", change(a, "wrong", "newpassword").status_code == 400 and change(a, "password1", "short").status_code == 422)
    ok("after a change this device stays signed in, others do not", change(a, "password1", "newpassword").status_code == 200 and a.get("/api/documents").status_code == 200 and guest.get("/api/documents").status_code == 401)
    ok("only the new password works", log_in(guest, "dara", "password1").status_code == 401 and log_in(guest, "dara", "newpassword").status_code == 200)

    for _ in range(5): log_in(guest, "dara", "guess")
    ok("guessing is slowed down", log_in(guest, "dara", "newpassword").status_code == 429)
    ok("...without blocking other accounts", log_in(guest, "សុខា", "password1").status_code == 200)
    real_time = auth.time.time
    auth.time = type("T", (), {"time": staticmethod(lambda: real_time() + 61)}); ok("...and only for a minute", log_in(guest, "dara", "newpassword").status_code == 200)
    auth.time = type("T", (), {"time": staticmethod(lambda: real_time() + auth.SESSION_SECONDS + 60)}); ok("old sessions expire", a.get("/api/documents").status_code == 401)
    auth.time = time

    settings.signups_per_hour = 1; auth._signups.clear()
    ok("sign-ups are limited", sign_up(guest, "fourth").status_code == 201 and sign_up(guest, "fifth").status_code == 429)
    auth.time = type("T", (), {"time": staticmethod(lambda: real_time() + 3601)}); ok("...and open again after an hour", sign_up(guest, "fifth").status_code == 201); auth.time = time
    settings.allow_signup = False
    ok("sign-up can be closed", sign_up(guest, "late").status_code == 403 and guest.get("/api/auth/me").json()["signup_allowed"] is False)

# ---- Command line ----
run = lambda *args: subprocess.run([sys.executable, "-X", "utf8", "manage.py", *args], cwd=BACKEND, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
ok("manage.py lists accounts", run("list-users").stdout.split() == ["Dara", "សុខា", "fourth", "fifth"])
ok("manage.py reports unknown names", run("reset-password", "nobody").returncode == 1)

print("ALL ACCOUNT TESTS PASSED")
