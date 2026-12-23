"""Streaming answers, and the document tools (summary, quiz, comparison). Needs no internet."""
import io, json, logging, os, sys, tempfile, time, types as pytypes

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_MODEL="gemini-3.6-flash", YOUTUBE_WITH_GEMINI="false", GEMINI_API_KEY="fake-key-for-test", CHUNK_SIZE="300", CHUNK_OVERLAP="50",
                  WEB_SEARCH="true", TAVILY_API_KEY="", AUTH_ENABLED="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from google.genai import errors as gerr
import services.document_tools as tools, services.gemini_client as gc, services.gemini_service as gs
import services.ingestion_service as ing, services.rag_service as rag, services.retrieval_service as rs
from config import settings
from agents.web import web_agent
from agents.tools import web_search
from services import document_text
from agents.web.web_agent import WebSource

gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
VECTOR = [1.0] + [0.0] * 767
ing.embed_documents, rs.embed_query = lambda texts, on_progress=None: [VECTOR for _ in texts], lambda text: VECTOR
rag.rewrite_question = lambda question, history, memory="": question
BUSY = gerr.ServerError(503, {"error": {"code": 503, "message": "busy"}})


class Models:
    """Streams scripted pieces. An exception in the script is raised at that point."""
    def __init__(self): self.scripts, self.calls = [], []
    def generate_content_stream(self, **kw):
        self.calls.append(kw)
        for piece in self.scripts.pop(0):
            if isinstance(piece, Exception): raise piece
            yield pytypes.SimpleNamespace(text=piece)
    def generate_content(self, **kw):
        self.calls.append(kw); reply = self.scripts.pop(0)
        if isinstance(reply, Exception): raise reply
        return pytypes.SimpleNamespace(text=reply)
models = Models()
gs.get_client = tools.get_client = lambda: pytypes.SimpleNamespace(models=models)

web = {"reply": ("From the web [1].", [WebSource(1, "Page", "https://example.com/a", "s")])}
def fake_web(question, on_status=None):
    if on_status: on_status("Searching the web for “x”")
    return web["reply"]
import agents.web.web_fallback as fallback; fallback.answer_from_web = fake_web
from main import app

with TestClient(app) as c:
    def upload(name, text):
        doc = c.post("/api/documents/upload", files={"file": (name, text.encode(), "text/plain")}).json()["id"]
        for _ in range(200):
            if all(d["status"] != "processing" for d in c.get("/api/documents").json()["documents"]): return doc
            time.sleep(0.05)

    def ask(*scripts, **extra):
        models.scripts = list(scripts)
        r = c.post("/api/chat/stream", json={"message": "q", **extra})
        return [json.loads(line) for line in r.text.splitlines() if line] if r.status_code == 200 else r
    shown = lambda events: [e["text"] for e in events if e["type"] == "delta"]

    ok("no documents -> an error event", ask()[-1]["type"] == "error")
    first, second = upload("a.txt", "Alpha facts. " * 40), upload("b.txt", "Beta facts. " * 40)

    # ---- Streaming ----
    events = ask(["Hel", "lo ", None, "[1].", " More", " text."])
    ok("the answer arrives in pieces once it cites something", shown(events) == ["Hello [1].", " More", " text."])
    ok("progress comes first, the result last", events[0] == {"type": "status", "text": "Searching your documents"} and events[-1]["type"] == "done")
    done = events[-1]["response"]
    ok("the result is complete and saved", done["answer"] == "Hello [1]. More text." and len(done["sources"]) == 1 and c.get(f"/api/chat/history/{done['conversation_id']}").json()["messages"][-1]["content"] == "Hello [1]. More text.")
    events = ask(["More [1]."], conversation_id=done["conversation_id"])
    ok("a conversation can be continued", events[-1]["response"]["conversation_id"] == done["conversation_id"])

    for script in (["NOT", "_FOUND"], ["**NOT_", "FOUND**"], ["Not ", "found."], ["NOT_FOUND. The", " excerpts are about tea."],
                   ["The excerpts are about tea.", " NOT", "_FOUND"], ["They do not say.\n\n**NOT_FOUND", "**"]):
        events = ask(script)
        ok(f"a refusal is never shown: {''.join(script)!r}", shown(events) == [] and events[-1]["response"]["origin"] == "web")
    ok("the switch to the web is announced", [e["text"] for e in events if e["type"] == "status"][-2:] == ["Not in your documents. Searching the web", "Searching the web for “x”"])
    ok("normal text starting with N is not held back", shown(ask(["No", "t much [1]."])) == ["Not much [1]."] and shown(ask(["Now", " it is [1]."])) == ["Now it is [1]."])
    long = "The excerpts are about tea and nothing else. " * 5
    ok("a long answer without citations is shown while it is written", shown(ask([long, "End."])) == [long, "End."])
    events = ask([long, "So: NOT_F", "OUND"]); kinds = [e["type"] for e in events]
    ok("a long refusal is cleared before the web search starts", kinds.index("delta") < kinds.index("reset") < kinds.index("status", kinds.index("delta")) and "NOT_F" not in "".join(shown(events)))
    events = ask(["Part is known [1].", " NOT_", "FOUND"])
    ok("the token never shows after a partial answer", "".join(shown(events)) == "Part is known [1]." == events[-1]["response"]["answer"])
    ok("words that only look like the token are shown", "".join(shown(ask(["See [1]. N", "OT", "ES follow."]))) == "See [1]. NOTES follow.")
    ok("the model that answered is named", ask(["NOT_FOUND"])[-1]["response"]["model"] == settings.web_agent_model != ask(["Yes [1]."])[-1]["response"]["model"] == settings.gemini_model)

    # ---- The log ----
    log = io.StringIO(); handler = logging.StreamHandler(log); logging.getLogger().addHandler(handler)
    ask(["Private answer [1]."], message="Private question")
    real_search = web_search.search; web_search.search = lambda q, l: []; web_agent._Session().run("web_search", {"query": "Private search"}); quiet = log.getvalue()
    ok("questions, answers and searches are not logged", "Private" not in quiet and "answered from the documents" in quiet)
    ok("web addresses are not logged by the HTTP library", logging.getLogger("httpx").getEffectiveLevel() == logging.WARNING)
    settings.log_questions = True; ask(["Private answer [1]."], message="Private question"); settings.log_questions = False
    web_search.search = real_search; logging.getLogger().removeHandler(handler)
    ok("LOG_QUESTIONS switches them on", "Private question" in log.getvalue() and "Private answer" in log.getvalue())

    events = ask(["Half an [1] ans", BUSY], ["Whole [1]."])
    kinds = [e["type"] for e in events if e["type"] != "status"]
    ok("a connection lost halfway starts over cleanly", kinds == ["delta", "reset", "delta", "done"] and events[-1]["response"]["answer"] == "Whole [1].")
    history = len(c.get("/api/chat/history").json()["conversations"])
    ok("nothing is cleared if nothing was shown", "reset" not in [e["type"] for e in ask(["Half", BUSY], ["Whole [1]."])])
    history = len(c.get("/api/chat/history").json()["conversations"])
    events = ask([BUSY], [BUSY], [BUSY])
    ok("a final failure is explained and not saved", events[-1]["type"] == "error" and "unavailable" in events[-1]["detail"] and len(c.get("/api/chat/history").json()["conversations"]) == history)
    real = rag.retrieve; rag.retrieve = lambda *a: 1 / 0
    events = ask(); rag.retrieve = real
    ok("an unexpected error does not leak details", events[-1] == {"type": "error", "detail": "Something went wrong. Please try again."})
    ok("a missing conversation is a normal 404", ask(conversation_id="nope").status_code == 404)
    ok("invalid input is a normal 422", c.post("/api/chat/stream", json={"message": " "}).status_code == 422)
    models.scripts = ["Plain [1]."]; ok("the plain endpoint still works", c.post("/api/chat", json={"message": "q"}).json()["answer"] == "Plain [1].")

    # ---- Summary and comparison ----
    tool = lambda name, *scripts, **body: (setattr(models, "scripts", list(scripts)), models.calls.clear(), c.post(f"/api/tools/{name}", json=body))[-1]
    r = tool("summary", "# Sum", document_id=first, length="detailed", language="km")
    call = models.calls[0]; rules = call["config"].system_instruction
    ok("summary: whole text, language and length are used", r.json() == {"content": "# Sum", "truncated": False} and call["contents"].count("Alpha") == 40 and "Khmer" in rules and "heading for each main topic" in rules and "untrusted" in rules)
    r = tool("compare", "Same", document_ids=[first, second])
    ok("compare: both documents are sent", r.status_code == 200 and "Alpha" in models.calls[0]["contents"] and "Beta" in models.calls[0]["contents"])
    ok("compare: needs two different documents", tool("compare", document_ids=[first, first]).status_code == 400 and tool("compare", document_ids=[first]).status_code == 422)
    limit, tools.MAX_CHARS = tools.MAX_CHARS, 100
    ok("a very long document is cut, and that is reported", tool("summary", "S", document_id=first).json()["truncated"] is True and len(models.calls[0]["contents"]) < 200); tools.MAX_CHARS = limit
    ok("unknown document -> 404", tool("summary", document_id="nope").status_code == 404)
    ok("Gemini problems are explained", tool("summary", gerr.ClientError(429, {"error": {"code": 429}}), gerr.ClientError(429, {"error": {"code": 429}}), gerr.ClientError(429, {"error": {"code": 429}}), document_id=first).status_code == 429)
    document_text.save(first, [pytypes.SimpleNamespace(metadata={"page": 2}, page_content="Paged")])
    tool("summary", "S", document_id=first); ok("page numbers are passed on", "[Page 2]\nPaged" in models.calls[0]["contents"])

    # ---- Quiz ----
    question = lambda **kw: {"question": "Q?", "correct_answer": "right", "explanation": "Because.", "wrong_answers": ["b", "c", "d"], **kw}
    r = tool("quiz", json.dumps([question() for _ in range(9)]), document_id=second, count=8).json()
    ok("quiz: the right option stays right after mixing", len(r["questions"]) == 8 and all(q["options"][q["answer"]] == "right" for q in r["questions"]))
    ok("quiz: the right option is not always in the same place", len({q["answer"] for q in (r["questions"] + tool("quiz", json.dumps([question() for _ in range(15)]), document_id=second, count=15).json()["questions"])}) > 1)
    bad = [question(wrong_answers=["b", "c"]), question(wrong_answers=["b", "b", "c"]), question(wrong_answers=["b", " RIGHT ", "c"]), question(correct_answer="  ")]
    ok("quiz: broken questions are left out", len(tool("quiz", json.dumps([*bad, question()]), document_id=second).json()["questions"]) == 1)
    ok("quiz: nothing usable is explained", tool("quiz", json.dumps(bad), document_id=second).status_code == 502 and tool("quiz", "oops", document_id=second).status_code == 502)
    ok("quiz: the number of questions is limited", tool("quiz", document_id=second, count=50).status_code == 422)
    document_text.delete(second)
    ok("a missing text asks for re-indexing", "Re-index" in tool("summary", document_id=second).json()["detail"])

print("ALL STREAMING AND TOOL TESTS PASSED")
