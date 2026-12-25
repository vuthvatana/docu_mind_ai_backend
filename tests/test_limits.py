"""The indexing queue, the upload limits per account, and sign-in while a stranger is guessing."""
import os, sys, tempfile, threading, time

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", CHUNK_SIZE="300", CHUNK_OVERLAP="50",
                  WEB_SEARCH="false", AUTH_ENABLED="true", ALLOW_SIGNUP="true", COOKIE_SECURE="false", ADMIN_USERNAME="", INDEXING_WORKERS="2")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
import services.ingestion_service as ing
from config import settings
from services import auth_service as auth, usage
from services.document_registry import registry
from services.indexing_queue import IndexingQueue

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
gate = threading.Event(); gate.set(); busy = []; most = [0]
def embed(texts, on_progress=None):
    busy.append(1); most[0] = max(most[0], len(busy)); gate.wait(20); busy.pop()
    return [[1.0] + [0.0] * 767 for _ in texts]
ing.embed_documents = embed
from main import app


def wait(done, seconds=15):
    end = time.time() + seconds
    while time.time() < end:
        if done(): return True
        time.sleep(0.02)
    return False


# ---- The queue on its own ----
order, go, started = [], threading.Event(), threading.Event()
def work(name):
    if name == "first": started.set(); go.wait(10); return
    order.append(name)
    if name == "a1": raise RuntimeError("broken document")
q = IndexingQueue(work, 1)
q.add("a", ["first"]); started.wait(5)
q.add("a", ["a1", "a2", "a3"]); q.add("b", ["b1"]); q.add("c", []); go.set()
ok("users take turns, and a failure does not stop the queue", wait(lambda: len(order) == 4) and order == ["a1", "b1", "a2", "a3"])

sign = lambda c, how, name, password="password1": c.post(f"/api/auth/{how}", json={"username": name, "password": password})
up = lambda c, name, text=None: c.post("/api/documents/upload", files={"file": (name, (text or f"Text of {name}. " * 20).encode(), "text/plain")})

with TestClient(app) as boss, TestClient(app) as dara, TestClient(app) as thief, TestClient(app) as phone:
    sign(boss, "signup", "Boss"); sign(dara, "signup", "dara"); settings.admin_username = "boss"
    her = auth.find_user("dara").id
    idle = lambda: wait(lambda: all(r.status != "processing" for r in registry.list()))

    # ---- Many uploads at once ----
    gate.clear()
    codes = [up(dara, f"{n}.txt").status_code for n in range(45)]
    began = time.time(); health = dara.get("/api/health").status_code
    ok("45 uploads do not hold up other requests", set(codes) == {202} and health == 200 and time.time() - began < 2)
    ok("only INDEXING_WORKERS are indexed at once", wait(lambda: len(busy) == 2) and most[0] == 2)
    waiting = registry.list(her)[0]
    ok("a waiting document can be deleted", dara.delete(f"/api/documents/{waiting.id}").status_code == 200)
    gate.set()
    ok("all others are indexed in the end", idle() and len(registry.list(her)) == 44 and all(r.status == "indexed" for r in registry.list(her)))

    # ---- Limits per account ----
    settings.max_documents_per_user = 44
    r = up(dara, "more.txt")
    ok("the number of documents is limited", r.status_code == 409 and "at most 44" in r.json()["detail"])
    settings.max_documents_per_user = 0; settings.max_storage_mb_per_user = 1
    r = up(dara, "big.txt", "x " * 520_000)
    ok("the storage is limited", r.status_code == 409 and "1 MB" in r.json()["detail"] and up(dara, "small.txt").status_code == 202)
    idle(); settings.max_storage_mb_per_user = 0; settings.daily_uploads = 47
    ok("re-indexing counts as one upload", dara.post("/api/documents/reindex").status_code == 202 and idle())
    r = up(dara, "late.txt")
    ok("the uploads of a day are limited", r.status_code == 429 and "47 uploads" in r.json()["detail"] and dara.post("/api/documents/reindex").status_code == 429)
    ok("...a refused file leaves nothing behind", registry.find_by_filename("late.txt", her) is None and len(os.listdir(settings.upload_dir)) == len(registry.list()))
    ok("...a refused re-index changes nothing", all(r.status == "indexed" for r in registry.list(her)))
    ok("deleting documents gives no uploads back", dara.delete(f"/api/documents/{registry.list(her)[0].id}").status_code == 200 and up(dara, "late.txt").status_code == 429)
    ok("uploads do not use up the questions", usage.used(her) == 0)
    settings.daily_uploads = settings.max_documents_per_user = 1
    ok("the admin, and shared files, have no limit", {up(boss, "1.txt").status_code, up(boss, "2.txt").status_code} == {202} and {boss.post("/api/admin/documents", files={"file": (f"s{n}.txt", b"Shared text. " * 20 + bytes([65 + n]), "text/plain")}).status_code for n in range(3)} == {202})
    idle()

    # ---- A stranger guesses the password ----
    dara.post("/api/auth/logout")
    ok("a stranger is stopped after five guesses", [sign(thief, "login", "dara", "guess").status_code for _ in range(6)] == [401] * 5 + [429])
    ok("...the owner's browser can still sign in", sign(dara, "login", "dara").status_code == 200)
    ok("...an unknown browser has to wait", sign(phone, "login", "dara").status_code == 429)
    dara.post("/api/auth/logout")
    ok("a known browser cannot guess without end either", [sign(dara, "login", "dara", "guess").status_code for _ in range(6)] == [401] * 5 + [429])
    auth._failures.clear()
    sign(thief, "signup", "thief")
    ok("a browser known for one account is a stranger to others", [sign(thief, "login", "dara", "guess").status_code for _ in range(6)][-1] == 429 and sign(phone, "login", "dara").status_code == 429)
    auth._failures.clear()
    r = sign(phone, "login", "dara"); device = phone.cookies["documind_device"]
    ok("the device cookie is protected and signs nobody in", "documind_device" in r.headers["set-cookie"] and r.headers["set-cookie"].lower().count("httponly") == 2 and TestClient(app).get("/api/documents", headers={"cookie": f"documind_device={device}; documind_session={device}"}).status_code == 401)
    ok("...is kept, not replaced, at the next sign-in", sign(phone, "login", "dara").status_code == 200 and phone.cookies["documind_device"] == device)
    del phone.cookies["documind_device"]
    ok("who was signed in before this existed gets one too", phone.get("/api/auth/me").status_code == 200 and "documind_device" in phone.cookies)

    boss.delete(f"/api/admin/users/{her}")
    with auth.database() as db:
        ok("deleting the account removes its devices and counts", not any(db.execute(f"SELECT 1 FROM {t} WHERE user_id = ?", (her,)).fetchone() for t in ("devices", "uploads", "sessions")))
print("ALL LIMIT TESTS PASSED")
