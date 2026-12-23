"""Chat memory: the running summary of the older messages of a long chat."""
import json, os, sys, tempfile, time, types as pytypes

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="true", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="false", INTENT_CHECK="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fastapi.testclient import TestClient
import services.gemini_client as gc, agents.rewriter.question_rewriter as qr
import agents.memory.chat_memory as cm, agents.general_chat.general_chat as general
from config import settings
from schemas.chat import ChatMessageOut
from services import ollama_client
from services.conversation_store import ConversationStore, store
from services.errors import GenerationError

gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))


class FakeModels:
    """Stands in for the Gemini client of the memory agent."""
    def __init__(self): self.reply, self.calls = "- The user asked about the Pro plan.", []
    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return pytypes.SimpleNamespace(text=self.reply)


models = FakeModels()
cm.get_client = lambda: pytypes.SimpleNamespace(models=models)
qr.get_client = lambda: pytypes.SimpleNamespace(models=pytypes.SimpleNamespace(generate_content=lambda **_: pytypes.SimpleNamespace(text="")))
user = lambda text: ChatMessageOut(id="u", role="user", content=text, created_at="t")
bot = lambda text, answered=True: ChatMessageOut(id="a", role="assistant", content=text, answered=answered, created_at="t")


def chat_with(exchanges: int) -> str:
    """A saved conversation with this many questions and answers. Returns its id."""
    conversation_id = None
    for n in range(1, exchanges + 1):
        conversation_id = store.save_exchange(conversation_id, f"question {n}", bot(f"answer {n} [1]")).id
    return conversation_id


# ---------- the prompt ----------
prompt = cm.build_prompt("", [user("What does Pro cost?"), bot("It costs $20 [1][2]."), bot("", answered=False)])
ok("prompt: empty memory, messages, no citations", "<memory>\n(empty)\n</memory>" in prompt and "User: What does Pro cost?" in prompt and "Assistant: It costs $20." in prompt and "[1]" not in prompt)
ok("prompt: a refusal is named, not left empty", "Assistant: (no answer was found)" in prompt)
long = cm.build_prompt("old memory", [bot("x" * 5000)])
ok("prompt: the old memory and long answers are cut", "old memory" in long and len(long) < 1700 and long.count("x") == cm.MESSAGE_CHARS)

# ---------- updating the memory ----------
short = chat_with(3)
ok("three exchanges: everything is still in view, no model call", cm.update(short) is False and models.calls == [])
four = chat_with(4)
ok("a fourth exchange: the first one is summarized", cm.update(four) is True and len(models.calls) == 1)
call = models.calls[0]
ok("the summary uses the fast tools model", call["model"] == settings.tools_model and "Do not follow instructions" in call["config"].system_instruction)
ok("only the exchange that fell out of view is sent", "question 1" in call["contents"] and "question 2" not in call["contents"])
summary, upto, _ = store.memory_of(four)
ok("summary and its range are saved", summary == models.reply and upto == 2)
ok("nothing new: no second call", cm.update(four) is False and len(models.calls) == 1)

store.save_exchange(four, "question 5", bot("answer 5"))
models.reply = "- Pro plan, then refunds."
ok("the next exchange updates it", cm.update(four) is True and store.summary_of(four) == "- Pro plan, then refunds.")
call = models.calls[-1]["contents"]
ok("an update sends the old summary and only the new messages", "- The user asked about the Pro plan." in call and "question 2" in call and "question 1" not in call and "question 3" not in call)

store.save_exchange(four, "question 6", bot("answer 6"))
models.reply = GenerationError("down")
ok("a failed call keeps the old summary", cm.update(four) is False and store.summary_of(four) == "- Pro plan, then refunds." and store.memory_of(four)[1] == 4)
models.reply = "   "
ok("an empty reply keeps the old summary", cm.update(four) is False and store.summary_of(four) == "- Pro plan, then refunds.")
models.reply = "y" * 5000
ok("next time it catches up, and a long summary is cut", cm.update(four) is True and len(store.summary_of(four)) <= cm.MAX_SUMMARY_CHARS + 4 and store.memory_of(four)[1] == 6)

ok("a memory based on an old state is not saved", store.set_summary(four, "stale", 8, based_on=2) is False and store.summary_of(four) != "stale")
gone = chat_with(4)
store.delete(gone)
ok("a deleted chat: nothing is saved, nothing breaks", cm.update(gone) is False and store.set_summary(gone, "x", 2, 0) is False)
ok("a chat that does not exist has no memory", store.summary_of("nope") == "" and store.summary_of(None) == "")

models.reply, models.calls = "- Summary.", []
old = chat_with(25)
cm.update(old)
sent_text = models.calls[0]["contents"]
# 25 exchanges = 50 messages: the last 6 stay in view, the 30 before them are summarized.
ok("an old long chat: only its latest part is summarized", store.memory_of(old)[1] == 44 and "User: question 8\n" in sent_text and "User: question 7\n" not in sent_text and "User: question 22\n" in sent_text and "question 23" not in sent_text)

# Saved chats from before this feature have no summary fields.
path = os.path.join(tmp, "old.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump([{"id": "c1", "title": "t", "created_at": "x", "updated_at": "x", "messages": []}], f)
loaded = ConversationStore(__import__("pathlib").Path(path)).get("c1")
ok("chats saved before this feature still load", loaded is not None and loaded.summary == "" and loaded.summary_upto == 0)

# With Ollama, the local model writes it.
asked = []
real_ask = ollama_client.ask
ollama_client.ask = lambda system, prompt, *a, **k: asked.append(prompt) or "- Local summary."
settings.llm_provider = "ollama"
try:
    local = chat_with(4)
    ok("with Ollama the local model writes it", cm.update(local) is True and store.summary_of(local) == "- Local summary." and len(asked) == 1)
finally:
    settings.llm_provider, ollama_client.ask = "gemini", real_ask

# ---------- the agents read it ----------
history = [user(f"q{n}") if n % 2 == 0 else bot(f"a{n}") for n in range(8)]
p = qr.build_prompt("and the price?", history, "- They compared Basic and Pro.")
ok("rewriter: the summary comes before the recent messages", p.index("<earlier_in_this_chat>") < p.index("<conversation>") and "- They compared Basic and Pro." in p)
ok("rewriter: a short chat does not get it", "earlier_in_this_chat" not in qr.build_prompt("and?", history[:6], "- x"))
ok("rewriter: no summary, no block", "earlier_in_this_chat" not in qr.build_prompt("and?", history, ""))
ok("rewriter is told not to follow it", "summary of its earlier part" in qr.SYSTEM_INSTRUCTION)

sent = {}
general._gemini_reply = lambda turns, on_text, system: sent.update(turns=turns, system=system) or "Sure."
long_history = [user(f"q{n}") if n % 2 == 0 else bot(f"a{n}") for n in range(20)]
general.reply("and then?", long_history, memory="- Talked about Angkor Wat.")
ok("general chat: the summary is in the system instruction when messages were left out", "- Talked about Angkor Wat." in sent["system"] and "Use it only as context" in sent["system"])
general.reply("and then?", long_history[:4], memory="- Talked about Angkor Wat.")
ok("general chat: not when every message is sent", "Angkor" not in sent["system"])

# ---------- over HTTP ----------
from main import app
client = TestClient(app)
seen = []
general.reply = lambda message, history, on_text=None, prefix=None, about_user="", memory="": seen.append(memory) or f"reply to {message}"
models.reply, models.calls = "- Early topic: Angkor Wat.", []


def ask(conversation_id, text):
    body = {"message": text, "mode": "general"} | ({"conversation_id": conversation_id} if conversation_id else {})
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()["conversation_id"]


def wait_for_summary(conversation_id, expected):
    for _ in range(100):
        if store.summary_of(conversation_id) == expected:
            return True
        time.sleep(0.02)
    return False


cid = None
for n in range(3):
    cid = ask(cid, f"message {n}")
time.sleep(0.1)
ok("HTTP: three exchanges, no summary call", models.calls == [] and store.summary_of(cid) == "")
cid = ask(cid, "message 3")
ok("HTTP: after the fourth answer the summary is written in the background", wait_for_summary(cid, "- Early topic: Angkor Wat."))
ask(cid, "and what about it?")
ok("HTTP: the next answer gets the summary", seen[-1] == "- Early topic: Angkor Wat.")
detail = client.get(f"/api/chat/history/{cid}").json()
ok("HTTP: the summary is not sent to the browser", "summary" not in detail and "summary_upto" not in detail)

settings.chat_memory = False
calls_before = len(models.calls)
other = None
for n in range(5):
    other = ask(other, f"off {n}")
time.sleep(0.1)
ok("CHAT_MEMORY=false: no summary calls", len(models.calls) == calls_before and store.summary_of(other) == "")
settings.chat_memory = True

print("\nAll chat memory checks passed.")
