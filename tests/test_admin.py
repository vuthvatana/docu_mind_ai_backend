"""The admin dashboard: who gets in, what it shows, and managing accounts."""
import os, sys, tempfile, time
from pathlib import Path

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", CHUNK_SIZE="300", CHUNK_OVERLAP="50",
                  WEB_SEARCH="false", AUTH_ENABLED="true", ALLOW_SIGNUP="true", COOKIE_SECURE="false", ADMIN_USERNAME="")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import services.ingestion_service as ing, services.rag_service as rag, services.retrieval_service as rs
from config import settings
from services import vector_store
from services.conversation_store import store
from services.document_registry import registry

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
VECTOR = [1.0] + [0.0] * 767
ing.embed_documents, rs.embed_query = lambda texts, on_progress=None: [VECTOR for _ in texts], lambda text: VECTOR
rag.rewrite_question = lambda question, history, memory="": question
rag.generate_answer = lambda question, chunks, on_text=None: "SECRET-ANSWER [1]."
from main import app

ROUTES = [("GET", "/api/admin/me"), ("GET", "/api/admin/overview"), ("GET", "/api/admin/users"),
          ("POST", "/api/admin/users/x/password"), ("PATCH", "/api/admin/users/x"), ("DELETE", "/api/admin/users/x")]
sign = lambda c, how, name, password="password1": c.post(f"/api/auth/{how}", json={"username": name, "password": password})


def codes(c):
    return {c.request(m, p, json={"new_password": "password9", "disabled": True}).status_code for m, p in ROUTES}


def upload(c, name, text):
    c.post("/api/documents/upload", files={"file": (name, text.encode(), "text/plain")})
    for _ in range(200):
        if all(d["status"] != "processing" for d in c.get("/api/documents").json()["documents"]): return
        time.sleep(0.05)


with TestClient(app) as boss, TestClient(app) as dara, TestClient(app) as guest:
    # ---- Who gets in ----
    sign(boss, "signup", "Boss"); sign(dara, "signup", "dara")
    ok("without ADMIN_USERNAME nobody is admin, not even the first account", codes(boss) == {403})
    settings.admin_username = " bOSS "
    ok("visitors are refused", codes(guest) == {401})
    ok("other users are refused", codes(dara) == {403})
    ok("the admin gets in", boss.get("/api/admin/me").json() == {"username": "Boss"})
    settings.admin_username = "future"
    r = sign(guest, "signup", "Future")
    ok("nobody can become admin by signing up with the name", r.status_code == 409 and "taken" in r.json()["detail"])
    settings.admin_username = "boss"
    settings.auth_enabled = False
    ok("there is no admin when accounts are off", codes(guest) == {403})
    settings.auth_enabled = True

    # ---- Figures ----
    upload(dara, "SECRET-FILE.txt", "Private notes. " * 40)
    dara.post("/api/chat", json={"message": "SECRET-QUESTION"})
    dara.put("/api/settings", json={"top_k": 7, "chunk_size": 300, "chunk_overlap": 50})
    dara.put("/api/profile", json={"summary": "SECRET-PROFILE", "enabled": True})
    users, overview = boss.get("/api/admin/users"), boss.get("/api/admin/overview?days=7")
    row = {u["username"]: u for u in users.json()["users"]}
    ok("each user's totals", (row["dara"]["documents"], row["dara"]["chats"], row["dara"]["questions"]) == (1, 1, 1) and row["dara"]["last_active"])
    ok("the admin is marked", row["Boss"]["is_admin"] and not row["dara"]["is_admin"] and row["Boss"]["last_active"] is None)
    o = overview.json()
    ok("totals of everyone", (o["users"], o["users_active"], o["documents"], o["questions"]) == (2, 1, 1, 1) and o["storage_bytes"] > 0)
    ok("the period before is there to compare with", o["questions_before"] == 0)
    ok("one count per day", len(o["questions_per_day"]) == 7 and o["questions_per_day"][-1]["count"] == 1)
    ok("nothing private is sent", "SECRET" not in users.text + overview.text)
    ok("other periods are refused", boss.get("/api/admin/overview?days=5").status_code == 422)

    # ---- Managing accounts ----
    me, her = row["Boss"]["id"], row["dara"]["id"]
    ok("the admin cannot disable, delete or reset themselves", {boss.patch(f"/api/admin/users/{me}", json={"disabled": True}).status_code, boss.delete(f"/api/admin/users/{me}").status_code, boss.post(f"/api/admin/users/{me}/password", json={"new_password": "password9"}).status_code} == {409})
    ok("unknown accounts, and data from before accounts, are refused", boss.delete("/api/admin/users/x").status_code == boss.delete("/api/admin/users/local").status_code == 404)

    ok("disabling works", boss.patch(f"/api/admin/users/{her}", json={"disabled": True}).status_code == 204)
    ok("...signs the user out at once", dara.get("/api/documents").status_code == 401)
    ok("...and refuses the right password", sign(dara, "login", "dara").status_code == 403)
    ok("...without telling a stranger that it exists", sign(guest, "login", "dara", "wrong-one").status_code == 401)
    ok("...and shows in the list", boss.get("/api/admin/overview").json()["users_disabled"] == 1)
    boss.patch(f"/api/admin/users/{her}", json={"disabled": False})
    ok("enabling brings everything back", sign(dara, "login", "dara").status_code == 200 and len(dara.get("/api/documents").json()["documents"]) == 1)

    ok("a short password is refused", boss.post(f"/api/admin/users/{her}/password", json={"new_password": "short"}).status_code == 422)
    ok("a reset works", boss.post(f"/api/admin/users/{her}/password", json={"new_password": "new-password"}).status_code == 204)
    ok("...signs the user out", dara.get("/api/documents").status_code == 401)
    ok("...and only the new password works", sign(dara, "login", "dara").status_code == 401 and sign(dara, "login", "dara", "new-password").status_code == 200)

    record = registry.list(her)[0]
    files = [Path(tmp, "uploads", record.stored_filename), Path(tmp, "texts", f"{record.id}.json"), Path(tmp, "settings", f"{her}.json"), Path(tmp, "profiles", f"{her}.json")]
    ok("before deleting, the files are there", all(f.exists() for f in files))
    upload(boss, "mine.txt", "Admin notes. " * 40)
    ok("deleting works", boss.delete(f"/api/admin/users/{her}").status_code == 204)
    ok("...removes files, passages, chats and settings", not any(f.exists() for f in files) and vector_store.count_chunks(record.id) == 0 and not registry.list(her) and not store.list(her))
    ok("...and the account", dara.get("/api/documents").status_code == 401 and sign(dara, "login", "dara", "new-password").status_code == 401)
    ok("...but nobody else's data", len(boss.get("/api/documents").json()["documents"]) == 1 and boss.get("/api/admin/overview").json()["users"] == 1)
    ok("the name is free again", sign(dara, "signup", "dara").status_code == 201 and dara.get("/api/documents").json()["documents"] == [])
print("ALL ADMIN TESTS PASSED")
