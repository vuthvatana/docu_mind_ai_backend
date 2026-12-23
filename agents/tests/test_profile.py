"""The summary of the user: writing it, saving it, and using it in answers. Needs no API key."""
import os, sys, tempfile, types as pytypes
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="true", INTENT_CHECK="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fastapi.testclient import TestClient
import agents.general_chat.general_chat as gchat, agents.profile.profile_agent as pa, agents.web.web_fallback as fallback
import services.gemini_service as gs, services.rag_service as rag
from agents.web.web_agent import WebSource
from schemas.chat import ChatMessageOut
from schemas.profile import Profile
from services import user_profile
from services.conversation_store import store
from services.vector_store import RetrievedChunk
from main import app
import types as _types, agents.rewriter.question_rewriter as _qr
# The question rewriter gets a stand-in that corrects nothing, so no test goes online.
_qr.get_client = lambda: _types.SimpleNamespace(models=_types.SimpleNamespace(generate_content=lambda **_: _types.SimpleNamespace(text="")))
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

class Models:
    reply, calls = "", []
    def generate_content(self, **kw): self.calls.append(kw); return pytypes.SimpleNamespace(text=self.reply)
models = Models()
gchat.get_client = pa.get_client = gs.get_client = lambda: pytypes.SimpleNamespace(models=models)
system = lambda: str(models.calls[-1]["config"].system_instruction)
def save(question, owner="local"):
    store.save_exchange(None, question, ChatMessageOut(id="a", role="assistant", content="SECRET-ANSWER", created_at="2026-01-01"), owner_id=owner)

c = TestClient(app)
get = lambda: c.get("/api/profile").json()
ok("there is no summary at first", get() == {"summary": "", "enabled": True})
for q in ("How do I grow rice?", "How do I grow rice?"): save(q)
for q in ("OTHER-USER one", "OTHER-USER two", "OTHER-USER three"): save(q, "someone-else")
r = c.post("/api/profile/draft")
ok("too few different questions -> 409, no model call", r.status_code == 409 and "at least 3" in r.json()["detail"] and not models.calls)

save("Best rice for\n  dry soil?"); save("ស្រូវ"); save("x" * 5000)
models.reply = "Here is the summary:\n\n* Asks about farming\n- Writes Khmer\n"
r = c.post("/api/profile/draft"); prompt = models.calls[-1]["contents"]
ok("only the bullet points are kept", r.json() == {"summary": "- Asks about farming\n- Writes Khmer"})
ok("the agent reads each question once, and no answers", prompt.count("grow rice") == 1 and "Best rice for dry soil?" in prompt and "SECRET-ANSWER" not in prompt)
ok("the agent never sees another user's chats", "OTHER-USER" not in prompt)
ok("a long message is shortened", "x" * 300 in prompt and "x" * 301 not in prompt)
ok("a draft is not saved", get()["summary"] == "")
models.reply = "\n".join("- " + "y" * 500 for _ in range(10)); text = c.post("/api/profile/draft").json()["summary"]
ok("a draft that is too long is cut at a line end", len(text) <= 2000 and all(len(line) == 502 for line in text.split("\n")))
models.reply = "  "; ok("an empty reply is an error", c.post("/api/profile/draft").status_code >= 500)

put = lambda summary, enabled=True: c.put("/api/profile", json={"summary": summary, "enabled": enabled})
ok("the user can save their own text", put("  - Likes SHORT-ANSWERS ស្រូវ ").json()["summary"] == "- Likes SHORT-ANSWERS ស្រូវ" and get()["summary"] == "- Likes SHORT-ANSWERS ស្រូវ")
ok("a summary over the limit is refused", put("z" * 2001).status_code == 422 and "SHORT" in get()["summary"])
ok("users do not share a summary", user_profile.get("someone-else") == Profile())
models.reply = "- New"; c.post("/api/profile/draft")
ok("a new draft starts from the saved summary", "SHORT-ANSWERS" in models.calls[-1]["contents"])

models.reply = "Hello!"
general = lambda: c.post("/api/chat", json={"message": "Hi there", "mode": "general"})
ok("general chat reads the summary", general().status_code == 200 and "SHORT-ANSWERS" in system())
rag.retrieve = lambda *a, **k: [RetrievedChunk(document_id="d", filename="a.txt", page=None, chunk_index=0, text="Rice needs water.", score=0.9)]
models.reply = "Water [1]."
docs = lambda: c.post("/api/chat", json={"message": "What does rice need?"}).json()
ok("answers from documents never get it", docs()["answered"] and "SHORT" not in str(models.calls[-1]))
asked = []
def fake_web(question, on_status=None, must_search=False): asked.append(question); return "Web answer [1].", [WebSource(index=1, title="T", url="https://e.com", snippet="s")]
fallback.answer_from_web = fake_web
models.reply = "NOT_FOUND"; docs()
ok("the web agent does not get it", bool(asked) and "SHORT" not in str(asked))
put("- Likes SHORT-ANSWERS", False); models.reply = "Hello!"; general()
ok("switched off: kept, but not used", get()["summary"] != "" and "SHORT" not in system() and "about_user" not in system())
put(""); general(); ok("an empty summary changes nothing", "about_user" not in system())
with open(os.path.join(tmp, "profile.json"), "w") as f: f.write("{broken")
ok("a damaged file does not stop the chat", get()["summary"] == "" and general().status_code == 200)

private = ["My password is hunter2-XYZ, is it strong?", "I have diabetes, what can I eat?", "Write to sok@example.com", "Call +855 12 345 678 please", "Why is sk4f9a8b7c6d5e4f3a2b1c refused?", "ខ្ញុំមានជំងឺ"]
for q in private: save(q)
save("ទីក្រុងភ្នំពេញនៅឯណា?")
models.reply = "- Learns farming\n- Worries about password strength\n- Has an illness"
text = c.post("/api/profile/draft").json()["summary"]; prompt = models.calls[-1]["contents"]
ok("private questions never reach the model", not any(q[:25] in prompt for q in private) and "hunter2" not in prompt)
ok("private lines are removed from a draft", text == "- Learns farming")
ok("the model is told which scripts are used", "writes in: Khmer, Latin" in prompt)
put("- Has an illness"); models.reply = "- Has an illness\n- Learns farming"
ok("a private line the user saved themselves is kept", "- Has an illness" in c.post("/api/profile/draft").json()["summary"])
