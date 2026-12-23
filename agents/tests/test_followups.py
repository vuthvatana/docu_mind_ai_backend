"""Follow-up questions: rewriting them with the chat history before searching."""
import os, sys, time, tempfile, types as pytypes

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", CHUNK_SIZE="300", CHUNK_OVERLAP="50", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fastapi.testclient import TestClient
from google.genai import errors as gerr
import services.gemini_client as gc, agents.rewriter.question_rewriter as qr
import services.ingestion_service as ing, services.retrieval_service as rs, services.rag_service as rag
from schemas.chat import ChatMessageOut
from services.errors import GenerationError

gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))


class FakeModels:
    """Stands in for the Gemini client used by the rewriter."""
    reply, calls = "", []
    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return pytypes.SimpleNamespace(text=self.reply)


models = FakeModels()
qr.get_client = lambda: pytypes.SimpleNamespace(models=models)
user = lambda text: ChatMessageOut(id="u", role="user", content=text, created_at="t")
bot = lambda text, answered=True: ChatMessageOut(id="a", role="assistant", content=text, answered=answered, created_at="t")

# ---------- the rewriter ----------
models.reply = "What is X?"
ok("no history, no mistakes -> unchanged", qr.rewrite_question("What is X?", []) == "What is X?")
models.reply = "Explain photosynthesis in three lines."
ok("no history -> spelling and grammar corrected", qr.rewrite_question("explan fotosynthesis in 3 line", []) == models.reply)
unsafe = {"who is hun manet": "Hun Manet is the prime minister of Cambodia.", "rules from 2024": "Rules from 2025", "what is rice": "អង្ករជាអ្វី?", "he go to school yesterday, is it correct?": "He went to school yesterday.", "best laptop": "What is the best laptop to buy in 2026?", "hello": ""}
ok("an answer, a translation, another number or a dropped part is not accepted", [q for q, a in unsafe.items() if qr.accept_correction(q, a)] == [])
asked_before = len(models.calls)
ok("a long text is not sent for correction", qr.rewrite_question("word " * 100, []) == "word " * 100 and len(models.calls) == asked_before)
models.calls.clear()

history = [user("OLDEST"), bot("old"), user("q2"), bot("a2"), user("q3"), bot("refused", False), user("Which plans exist?"), bot("Basic [1] and Pro [2, 3]. " + "x" * 3000)]
models.reply = '  "What does the Pro plan\n cost?" '
ok("reply is cleaned up", qr.rewrite_question("and the second one?", history) == "What does the Pro plan cost?")
prompt = models.calls[-1]["contents"]
ok("prompt has recent messages and the follow-up", "User: Which plans exist?" in prompt and prompt.endswith("Latest message: and the second one?"))
ok("only the last three exchanges are sent", "OLDEST" not in prompt and "User: q2" in prompt)
ok("citations are dropped, long answers cut, refusals marked", "Basic and Pro." in prompt and len(prompt) < 2500 and "no answer was found" in prompt)

for label, reply in [("empty reply", None), ("overlong reply", "y" * 2001),
                     ("rate limit", gerr.ClientError(429, {"error": {"code": 429, "message": "quota"}})), ("network problem", OSError("offline"))]:
    models.reply = reply
    ok(f"{label} -> falls back to the question as typed", qr.rewrite_question("and then?", history) == "and then?")

# ---------- through the API ----------
VECTOR = [1.0] + [0.0] * 767
searched, asked = [], []
ing.embed_documents = lambda texts, on_progress=None: [VECTOR for _ in texts]
rs.embed_query = lambda text: searched.append(text) or VECTOR
state = {"reply": "Basic and Pro [1]."}


def fake_generate(question, chunks):
    asked.append(question)
    if state["reply"] is None:
        raise GenerationError("The Gemini rate limit or quota was reached.", status_code=429)
    return state["reply"]


rag.generate_answer = fake_generate
from main import app

with TestClient(app) as c:
    c.post("/api/documents/upload", files={"file": ("a.txt", b"Basic costs 5. Pro costs 9. " * 30, "text/plain")})
    for _ in range(200):
        if c.get("/api/documents").json()["documents"][0]["status"] == "indexed": break
        time.sleep(0.05)

    models.calls.clear()
    models.reply = "Which plans exist?"
    first = c.post("/api/chat", json={"message": "Which plans exist?"}).json()
    cid = first["conversation_id"]
    ok("a correct first question is checked once and left as typed", len(models.calls) == 1 and first["search_query"] is None and first["question"] is None)

    models.reply = "What does the Pro plan cost?"
    follow = {"message": "and the second one?", "conversation_id": cid}
    r = c.post("/api/chat", json=follow).json()
    ok("rewritten question is searched and answered", searched[-1] == asked[-1] == models.reply)
    ok("response says what was searched", r["search_query"] == models.reply)
    saved = c.get(f"/api/chat/history/{cid}").json()["messages"]
    ok("history keeps the question as typed, plus the search", saved[2]["content"] == "and the second one?" and saved[3]["search_query"] == models.reply)

    c.post("/api/chat", json={**follow, "regenerate": True})
    prompt = models.calls[-1]["contents"]
    ok("regenerate leaves out the exchange it replaces", prompt.count("and the second one?") == 1 and "Which plans exist?" in prompt)

    state["reply"] = None
    ok("failed follow-up is reported", c.post("/api/chat", json={"message": "why?", "conversation_id": cid}).status_code == 429)
    state["reply"] = "Because [1]."
    c.post("/api/chat", json={"message": "why?", "conversation_id": cid, "regenerate": True})
    ok("retry after a failure still sees the whole chat", "User: and the second one?" in models.calls[-1]["contents"])

    models.reply = "What is the refund policy?"
    r = c.post("/api/chat", json={"message": "What is the refund policy?", "conversation_id": cid}).json()
    ok("complete question is not labelled as rewritten", r["search_query"] is None)

    models.calls.clear()
    c.post("/api/chat", json={"message": "and the second one?"})
    ok("a new chat does not see other chats", [call["contents"] for call in models.calls] == ["and the second one?"])

print("ALL FOLLOW-UP TESTS PASSED")
