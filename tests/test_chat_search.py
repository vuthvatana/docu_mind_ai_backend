"""Searching, renaming and pinning saved chats, and rating answers. Needs no model: the chats are put in the store directly."""
import os, sys, tempfile
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from schemas.chat import ChatMessageOut
from services.conversation_store import ConversationStore, store
from config import settings
from main import app
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

def save(question, answer, owner="local"):
    reply = ChatMessageOut(id="x", role="assistant", content=answer, created_at="2026-01-01")
    return store.save_exchange(None, question, reply, owner_id=owner).id

farm = save("How do I grow rice?", "Flood the PADDY field first.")
khmer = save("តើស្រូវដាំយ៉ាងម៉េច?", "ដាំនៅរដូវវស្សា។")
other = save("Secret rice plan", "Hidden.", owner="someone-else")
c = TestClient(app)
found = lambda q: [x["id"] for x in c.get("/api/chat/history", params={"q": q}).json()["conversations"]]

ok("no search: every own chat, newest first", found("") == [khmer, farm] and found("   ") == [khmer, farm])
ok("finds a word in the title, in any case", found("RICE") == [farm])
ok("finds a word in an answer", found("paddy") == [farm])
ok("all words must be there, in any order", found("field rice") == [farm] and found("rice banana") == [])
ok("finds Khmer text", found("រដូវវស្សា") == [khmer])
ok("special characters are plain text", found(".*") == [] and found("%") == [])
ok("a very long search is refused", c.get("/api/chat/history", params={"q": "a" * 201}).status_code == 422)

before = store.get(farm).updated_at
r = c.patch(f"/api/chat/history/{farm}", json={"title": "  Farm \n notes "})
ok("rename tidies spaces", r.status_code == 200 and r.json()["title"] == "Farm notes")
ok("a renamed chat keeps its place", store.get(farm).updated_at == before and found("") == [khmer, farm])
ok("the new name can be found", found("farm notes") == [farm])
ok("the new name is on disk", ConversationStore(settings.conversations_file).get(farm).title == "Farm notes")
for title, why in [("   ", "empty"), ("a" * 101, "too long")]:
    ok(f"rename refused: {why}", c.patch(f"/api/chat/history/{farm}", json={"title": title}).status_code == 422)
ok("unknown chat -> 404", c.patch("/api/chat/history/nope", json={"title": "x"}).status_code == 404)
ok("someone else's chat cannot be renamed", c.patch(f"/api/chat/history/{other}", json={"title": "x"}).status_code == 404 and store.get(other).title == "Secret rice plan")

pin = lambda id, on: c.patch(f"/api/chat/history/{id}", json={"pinned": on})
r = pin(farm, True)
ok("pinning moves a chat to the top and keeps its name", r.json()["pinned"] is True and r.json()["title"] == "Farm notes" and found("") == [farm, khmer])
newest = save("Newest chat", "Hi.")
ok("a pinned chat stays above newer ones", found("") == [farm, newest, khmer])
ok("the pin is on disk", ConversationStore(settings.conversations_file).get(farm).pinned)
c.patch(f"/api/chat/history/{farm}", json={"title": "Rice"})
ok("renaming keeps the pin", store.get(farm).pinned)
pin(farm, False)
ok("unpinning puts it back in its old place", found("") == [newest, khmer, farm])
ok("someone else's chat cannot be pinned", pin(other, True).status_code == 404 and not store.get(other).pinned)

rate = lambda id, value, message="x": c.put(f"/api/chat/history/{id}/messages/{message}/feedback", json={"feedback": value})
answer = lambda: c.get(f"/api/chat/history/{khmer}").json()["messages"][1]
ok("answers start without a rating", answer()["feedback"] is None)
before = store.get(khmer).updated_at
ok("thumbs down is saved", rate(khmer, "down").status_code == 200 and answer()["feedback"] == "down")
ok("rating does not move the chat", store.get(khmer).updated_at == before)
ok("the rating is on disk", ConversationStore(settings.conversations_file).get(khmer).messages[1].feedback == "down")
import subprocess
shown = subprocess.run([sys.executable, "manage.py", "bad-answers"], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), capture_output=True).stdout.decode("utf-8")
ok("manage.py lists the bad answer with its question", "តើស្រូវដាំយ៉ាងម៉េច?" in shown and "ដាំនៅរដូវវស្សា។" in shown and "thumbs down: 1" in shown)
ok("a rating can be changed and taken back", rate(khmer, "up").status_code == 200 and answer()["feedback"] == "up" and rate(khmer, None).status_code == 200 and answer()["feedback"] is None)
ok("other ratings are refused", rate(khmer, "maybe").status_code == 422)
question_id = store.get(khmer).messages[0].id
ok("a question or unknown answer cannot be rated", rate(khmer, "up", question_id).status_code == 404 and rate(khmer, "up", "nope").status_code == 404)
ok("someone else's answer cannot be rated", rate(other, "up").status_code == 404 and store.get(other).messages[1].feedback is None)
