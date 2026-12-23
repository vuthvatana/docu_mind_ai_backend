"""General chat mode: talking to the model without documents or the web.
Needs no internet or API key: Gemini is replaced by a stand-in."""
import json, os, re, sys, tempfile, types as pytypes

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="true")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fastapi.testclient import TestClient
from google.genai import errors as gerr
import agents.general_chat.general_chat as gchat, services.gemini_client as gc, services.rag_service as rag
from main import app
import types as _types, agents.rewriter.question_rewriter as _qr
# The question rewriter gets a stand-in that corrects nothing, so no test goes online.
_qr.get_client = lambda: _types.SimpleNamespace(models=_types.SimpleNamespace(generate_content=lambda **_: _types.SimpleNamespace(text="")))
from schemas.chat import ChatMessageOut

gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))


class FakeModels:
    """Stands in for the Gemini client used by general chat."""
    reply, calls = "Hello!", []
    intent, intent_calls = '{"needs_web": false, "search_query": ""}', []  # the intent check
    def generate_content(self, **kwargs):
        if getattr(kwargs.get("config"), "response_schema", None) is not None:
            self.intent_calls.append(kwargs)
            if isinstance(self.intent, Exception):
                raise self.intent
            return pytypes.SimpleNamespace(text=self.intent)
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return pytypes.SimpleNamespace(text=self.reply)
    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return [pytypes.SimpleNamespace(text=piece) for piece in re.findall(r"\S+\s*", self.reply)]


models = FakeModels()
gchat.get_client = lambda: pytypes.SimpleNamespace(models=models)
user = lambda text: ChatMessageOut(id="u", role="user", content=text, created_at="t")
bot = lambda text, answered=True: ChatMessageOut(id="a", role="assistant", content=text, answered=answered, created_at="t")
roles = lambda call: [(c.role, c.parts[0].text) for c in call["contents"]]

# ---------- the agent ----------
ok("replies without history", gchat.reply("Hi", []) == "Hello!" and roles(models.calls[-1]) == [("user", "Hi")])
system = models.calls[-1]["config"].system_instruction
ok("system prompt says it cannot see documents, and gives the date", "cannot see the user's uploaded documents" in system and "Today is" in system)

history = [bot("stray answer"), user("OLDEST")] + [m for i in range(6) for m in (user(f"q{i}"), bot(f"a{i} [1]"))] + [user("refused?"), bot("not in docs", False)]
gchat.reply("and now?", history)
sent = roles(models.calls[-1])
ok("only the recent messages are sent", ("user", "OLDEST") not in sent and sent[-1] == ("user", "and now?"))
ok("starts with the user, uses Gemini's 'model' role", sent[0][0] == "user" and ("model", "a5") in sent)
ok("citations are dropped and refusals left out", all("[1]" not in text for _, text in sent) and all(text != "not in docs" for _, text in sent))

gchat.reply("long?", [user("q"), bot("z" * 10_000)])
ok("one long answer is cut", len(roles(models.calls[-1])[1][1]) < 4_100)

pieces = []
models.reply = "Streaming works fine"
ok("streams the reply", gchat.reply("s?", [], pieces.append) == "Streaming works fine" and len(pieces) == 3)

for label, reply in [("empty reply", ""), ("bad key", gerr.ClientError(403, {"error": {"code": 403, "message": "API key not valid"}}))]:
    models.reply = reply
    try:
        gchat.reply("x", [])
        ok(f"{label} -> error", False)
    except Exception as exc:
        ok(f"{label} -> friendly error", type(exc).__name__ == "GenerationError")

# ---------- through the API ----------
models.reply = "General answer here"
client = TestClient(app)
calls_before = len(models.calls)
r = client.post("/api/chat", json={"message": "Tell me a joke", "mode": "general"})
body = r.json()
ok("general mode works with no documents", r.status_code == 200 and body["answer"] == "General answer here" and body["origin"] == "general")
ok("no sources, answered, the answer model is named", body["sources"] == [] and body["web_sources"] == [] and body["answered"] and body["model"])
ok("one model call, no document or web search", len(models.calls) == calls_before + 1)

r = client.post("/api/chat", json={"message": "Tell me a joke", "mode": "documents"})
ok("documents mode still needs documents", r.status_code == 409)
ok("unknown mode is rejected", client.post("/api/chat", json={"message": "x", "mode": "other"}).status_code == 422)

cid = body["conversation_id"]
models.reply = "Second answer"
with client.stream("POST", "/api/chat/stream", json={"message": "Another one", "mode": "general", "conversation_id": cid}) as s:
    events = [json.loads(line) for line in s.iter_lines() if line.strip()]
types_ = [e["type"] for e in events]
ok("stream: status, deltas at once, then done", types_[0] == "status" and events[0]["text"] == "Thinking" and "delta" in types_ and types_[-1] == "done")
ok("follow-up gets the history", ("user", "Tell me a joke") in roles(models.calls[-1]) and ("model", "General answer here") in roles(models.calls[-1]))
saved = client.get(f"/api/chat/history/{cid}").json()["messages"]
ok("saved in the conversation as general answers", [m["origin"] for m in saved if m["role"] == "assistant"] == ["general", "general"])

# ---------- Stop ----------
import routes.chat as chat_route


def press_stop_after(n):
    """A Gemini stream that presses Stop (for every running answer) after `n` pieces."""
    def stream(**kwargs):
        models.calls.append(kwargs)
        for i, piece in enumerate(["One ", "two ", "three ", "four"]):
            if i == n:
                for event in list(chat_route._running.values()):
                    event.set()
            yield pytypes.SimpleNamespace(text=piece)
    return stream


def ask_streaming(payload):
    with client.stream("POST", "/api/chat/stream", json=payload) as s:
        return [json.loads(line) for line in s.iter_lines() if line.strip()]


real_stream = FakeModels.generate_content_stream
models.generate_content_stream = press_stop_after(2)
events = ask_streaming({"message": "Count", "mode": "general", "stream_id": "s1"})
done = events[-1]
ok("Stop: ends with done, marked stopped", done["type"] == "done" and done["response"]["stopped"] is True)
ok("Stop: keeps exactly what was shown", done["response"]["answer"] == "One two" and "".join(e["text"] for e in events if e["type"] == "delta") == "One two ")
saved = client.get(f"/api/chat/history/{done['response']['conversation_id']}").json()["messages"]
ok("Stop: the partial answer is saved as stopped", saved[-1]["content"] == "One two" and saved[-1]["stopped"] is True)
ok("Stop: the answer is no longer running", chat_route._running == {})

models.generate_content_stream = press_stop_after(0)
events = ask_streaming({"message": "Count again", "mode": "general", "stream_id": "s2"})
ok("Stop before any text: 'stopped' event, nothing saved", events[-1] == {"type": "stopped"} and not any(e["type"] == "delta" for e in events))
ok("Stop before any text: no conversation was created", len(client.get("/api/chat/history").json()["conversations"]) == 2)

models.generate_content_stream = press_stop_after(99)  # never presses
r = client.post("/api/chat/stop/does-not-exist")
ok("Stop for an unknown id does nothing", r.status_code == 200 and r.json() == {"stopped": False})
ok("stream ids with odd characters are rejected", client.post("/api/chat/stream", json={"message": "x", "mode": "general", "stream_id": "../x"}).status_code == 422)

import services.retrieval_service as rs
from services.vector_store import RetrievedChunk
rs_retrieve = rag.retrieve
rag.retrieve = lambda *a, **k: [RetrievedChunk("d", "f.txt", None, 0, "text", 0.9)]
def doc_answer(question, chunks, on_text=None):
    on_text("The answer is long enough to be shown right away " * 5)
    for event in list(chat_route._running.values()):
        event.set()
    on_text("and this part is never shown")
    return "unused"
rag.generate_answer = doc_answer
events = ask_streaming({"message": "Docs?", "mode": "documents", "stream_id": "s3"})
resp = events[-1]["response"]
ok("Stop works in Documents mode too", resp["stopped"] and resp["origin"] == "documents" and "never shown" not in resp["answer"])
rag.retrieve = rs_retrieve
models.generate_content_stream = real_stream.__get__(models)

# ---------- Continue after Stop ----------
from services.continuation import CONTINUE_INSTRUCTION, join
ok("join: keeps a seam that has a space", join("Hello", " world") == "Hello world" and join("Hello ", "world") == "Hello world")
ok("join: adds a missing space, not before punctuation", join("green", "plants") == "green plants" and join("end", ". Next") == "end. Next")
ok("join: a new list item goes on its own line", join("1. **Practice.**", "2. Build") == "1. **Practice.**\n2. Build")
ok("join: nothing new keeps the text", join("Part", "") == "Part")

models.generate_content_stream = press_stop_after(2)
first = ask_streaming({"message": "Count to four", "mode": "general", "stream_id": "c1"})[-1]["response"]
cid = first["conversation_id"]
models.generate_content_stream = real_stream.__get__(models)
models.reply = "three four."
events = ask_streaming({"message": "Count to four", "mode": "documents", "conversation_id": cid, "resume": True, "stream_id": "c2"})
done = events[-1]["response"]
sent = roles(models.calls[-1])
ok("continue: sends the stopped text and the continue instruction", sent[-2] == ("model", "One two") and sent[-1] == ("user", CONTINUE_INSTRUCTION))
ok("continue: status, then only the new text is streamed", events[0] == {"type": "status", "text": "Continuing"} and "".join(e["text"] for e in events if e["type"] == "delta") == "three four.")
ok("continue: keeps the stopped answer's mode, joins the text", done["origin"] == "general" and done["answer"] == "One two three four." and done["stopped"] is False)
saved = client.get(f"/api/chat/history/{cid}").json()["messages"]
ok("continue: replaces the stopped answer instead of adding one", [m["role"] for m in saved] == ["user", "assistant"] and saved[-1]["content"] == "One two three four.")
ok("continue: refused when the last answer was not stopped", client.post("/api/chat", json={"message": "Count to four", "conversation_id": cid, "resume": True}).status_code == 409)
ok("continue: refused for another question", client.post("/api/chat", json={"message": "Other", "conversation_id": cid, "resume": True}).status_code == 409)
ok("continue: refused without a conversation", client.post("/api/chat", json={"message": "x", "resume": True}).status_code == 409)

rag.retrieve = lambda *a, **k: [RetrievedChunk("d", "f.txt", None, 0, "text", 0.9)]
prefixes = []
def doc_answer_stopping(question, chunks, on_text=None, prefix=None):
    prefixes.append(prefix)
    if prefix is None:
        on_text("The office opens at 8:00 [1] and " * 3)
        for event in list(chat_route._running.values()):
            event.set()
        on_text("never shown")
    on_text("closes at 17:00 [1].")
    return join(prefix, "closes at 17:00 [1].")
rag.generate_answer = doc_answer_stopping
first = ask_streaming({"message": "Hours?", "mode": "documents", "stream_id": "d1"})[-1]["response"]
done = ask_streaming({"message": "Hours?", "mode": "general", "conversation_id": first["conversation_id"], "resume": True, "stream_id": "d2"})[-1]["response"]
ok("continue in Documents mode: same passages, the model gets the stopped text", prefixes[-1] == first["answer"] and done["origin"] == "documents")
ok("continue in Documents mode: citations of the whole answer become sources", done["answer"].endswith("closes at 17:00 [1].") and [s["index"] for s in done["sources"]] == [1])
rag.retrieve = rs_retrieve

# ---------- General chat asks for a web search ----------
import agents.web.web_fallback as fallback
from agents.web.web_agent import WebSource
from services import app_settings
ok("asks for a search: detected", all(gchat.wants_web(t) for t in [
    "can you search through website and give me the source to search about human evolution",
    "search the web for the iPhone price", "give me some sources about climate change", "look it up online",
    "ស្វែងរកនៅលើអ៊ីនធឺណិត"]))
ok("ordinary questions: not detected", not any(gchat.wants_web(t) for t in [
    "how old are you", "Where can I find the source code of Linux?", "What is a binary search tree?",
    "What is the source of the Nile river?", "Help me find a name for my cat"]))

web_calls = []
def fake_web(question, on_status=None, must_search=False):
    web_calls.append((question, must_search))
    return ("See [Human evolution](https://en.wikipedia.org/wiki/Human_evolution) and https://example.org/other.",
            [WebSource(1, "Human evolution", "https://en.wikipedia.org/wiki/Human_evolution", "s"),
             WebSource(2, "Unused", "https://en.wikipedia.org/wiki/Unused", "s")])
real_web = fallback.answer_from_web
fallback.answer_from_web = fake_web
calls_before = len(models.calls)
r = client.post("/api/chat", json={"message": "search the web for human evolution and give me sources", "mode": "general"}).json()
ok("search request in General mode: the web agent answers, made to search", r["origin"] == "web" and web_calls[-1][1] is True)
ok("pasted links to found pages become citations and sources", "Human evolution [1]" in r["answer"] and [s["index"] for s in r["web_sources"]] == [1])
ok("links to pages it did not find are left alone", "https://example.org/other" in r["answer"])

gave_up = lambda question, on_status=None, must_search=False: ("NOT_FOUND", [
    WebSource(1, "Human evolution", "https://en.wikipedia.org/wiki/Human_evolution", "s"),
    WebSource(2, "Timeline", "https://example.org/timeline", "s")])
fallback.answer_from_web = gave_up
r = client.post("/api/chat", json={"message": "research human evoulution with a source web", "mode": "general"}).json()
ok("model gives up but pages were found: the pages are shown as sources", r["origin"] == "web" and r["answered"] and "Human evolution [1]" in r["answer"] and [s["index"] for s in r["web_sources"]] == [1, 2])
fallback.answer_from_web = lambda question, on_status=None, must_search=False: ("NOT_FOUND", [])
r = client.post("/api/chat", json={"message": "search the web for xqzv", "mode": "general"}).json()
ok("nothing found at all: says so", not r["answered"] and "couldn't find" in r["answer"] and r["web_sources"] == [])
fallback.answer_from_web = fake_web

ok("'from the web' / 'from website' are search requests", gchat.wants_web("can you summarize from the web") and gchat.wants_web("tell me about agritcullture from website"))
ok("'on a website once' and 'the web of a spider' are not", not gchat.wants_web("I learned it on a website once, what is X?") and not gchat.wants_web("a story set in the web of a spider"))
models.reply = "I can't access websites or browse the internet in real time, so I can't retrieve that."
asked = len(web_calls)
with client.stream("POST", "/api/chat/stream", json={"message": "what do people say about rice farming nowadays", "mode": "general", "stream_id": "nb1"}) as st:
    ev = [json.loads(line) for line in st.iter_lines() if line.strip()]
done = ev[-1]["response"]
ok("the model says it cannot browse: the reply is cleared and the web agent answers", len(web_calls) == asked + 1 and done["origin"] == "web" and "reset" in [e["type"] for e in ev] and "can't access" not in done["answer"])
models.reply = "The web is a network of pages. You cannot skip HTTP."
r = client.post("/api/chat", json={"message": "what is the web", "mode": "general"}).json()
ok("an ordinary answer about the web is kept", r["origin"] == "general" and len(web_calls) == asked + 1)
models.reply = "Hello!"

# ---------- the intent check ----------
models.reply = "From memory."
asked = len(web_calls)
models.intent = '{"needs_web": true, "search_query": "gold price"}'
r = client.post("/api/chat", json={"message": "what's the price of gold today", "mode": "general"}).json()
ok("intent check: no search words, but it needs the web -> web agent", r["origin"] == "web" and len(web_calls) == asked + 1)
ok("intent check: the agent gets the request and the clean topic", web_calls[-1][0].startswith("what's the price of gold today") and "Topic to search for: gold price" in web_calls[-1][0] and r["search_query"] == "gold price")
ok("intent check: sees the message and the conversation", "Latest message: what's the price of gold today" in models.intent_calls[-1]["contents"])
models.intent = '{"needs_web": false, "search_query": "ignored"}'
r = client.post("/api/chat", json={"message": "Explain recursion", "mode": "general"}).json()
ok("intent check: no web needed -> the model answers", r["origin"] == "general" and r["answer"] == "From memory." and len(web_calls) == asked + 1)
models.intent = "not json at all"
r = client.post("/api/chat", json={"message": "search the web for rice prices", "mode": "general"}).json()
ok("intent check unusable: the phrase list still sends search requests to the web", r["origin"] == "web" and len(web_calls) == asked + 2)
models.intent = gerr.ServerError(503, {"error": {"code": 503, "message": "overloaded"}})
r = client.post("/api/chat", json={"message": "Explain recursion", "mode": "general"}).json()
ok("intent check fails: the model still answers", r["origin"] == "general" and r["answer"] == "From memory.")
from config import settings as cfg
cfg.intent_check, before = False, len(models.intent_calls)
r = client.post("/api/chat", json={"message": "Explain recursion", "mode": "general"}).json()
ok("intent check turned off: no extra call", len(models.intent_calls) == before and r["origin"] == "general")
cfg.intent_check = True
models.intent = '{"needs_web": false, "search_query": ""}'
models.reply = "Hello!"

c2 = client.post("/api/chat", json={"message": "Tell me about Angkor Wat", "mode": "general"}).json()["conversation_id"]
client.post("/api/chat", json={"message": "search that on the web", "mode": "general", "conversation_id": c2})
ok("'search that': the previous question is added so the agent knows the topic", "Tell me about Angkor Wat" in web_calls[-1][0])

settings_now = app_settings.get("local")
app_settings.update(settings_now.model_copy(update={"web_search": False}), "local")
asked = len(web_calls)
r = client.post("/api/chat", json={"message": "search the web for news", "mode": "general"}).json()
ok("web search off: says how to turn it on, no search", "Settings > Web search" in r["answer"] and len(web_calls) == asked)
app_settings.update(settings_now, "local")
fallback.answer_from_web = real_web

models.reply = gerr.ServerError(503, {"error": {"code": 503, "message": "down"}})
r = client.post("/api/chat", json={"message": "x", "mode": "general"})
ok("model outage -> clear error status", r.status_code == 503)

# ---------- files and pictures ----------
ok("asking for a file or picture is recognised", all(map(gchat.wants_file, ("Can you create a file?", "Make me a Word document about rice", "turn this into a PDF", "draw me a cat", "I need an excel sheet or xlsx", "សូមបង្កើតឯកសារអំពីស្រូវ"))))
ok("other questions are not", not any(map(gchat.wants_file, ("What is the capital of Cambodia?", "Explain photosynthesis", "Give me a Python script that prints the date", "What is a PDF?"))))
models.reply = "# Tips\n\n1. Download the PDF file\n\n---\n\n[Download](https://example.com/tips.pdf) this PDF file.\n\n*Note: check the dates.*"
text = gchat.reply("Create a PDF with tips", [])
ok("a made-up download is removed, the rest stays", text == "# Tips\n\n1. Download the PDF file\n\n---\n\n\n*Note: check the dates.*")
ok("the file rule is sent for a file request", "cannot create, attach or link" in str(models.calls[-1]["config"].system_instruction))
gchat.reply("What is the capital of Cambodia?", [])
ok("and not for other questions", "Download" not in str(models.calls[-1]["config"].system_instruction))
keep = ["Use the Download button to save it as a PDF file.", "```\nDownload\n```", "You can download Python from python.org.", "Download"]
ok("the real button, code and real sites are kept, a reply is never emptied", [gchat.drop_fake_download(t) for t in keep] == keep)
print("\nAll general chat tests passed.")
