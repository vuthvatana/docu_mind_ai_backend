"""The web agent: search providers, page reading, the tool loop, and the fallback in chat.
Needs no internet: Gemini and the web are replaced by stand-ins."""
import json, os, sys, tempfile, time, types as pytypes

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", CHUNK_SIZE="300", CHUNK_OVERLAP="50",
                  WEB_SEARCH="true", TAVILY_API_KEY="")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import httpx
from fastapi.testclient import TestClient
from google.genai import errors as gerr, types
import services.gemini_client as gc, services.ingestion_service as ing, services.rag_service as rag
import services.retrieval_service as rs, agents.web.web_agent as agent, agents.tools.web_search as ws
from config import settings
from services.errors import GenerationError

gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))


def fails_with(fn, text):
    try: fn()
    except ws.WebSearchError as exc: return text in str(exc)
    return False


# ---------- Part A: search providers (the HTTP layer is replaced) ----------
requests, reply = [], {}
def handler(request):
    requests.append(request)
    if isinstance(reply.get("error"), Exception): raise reply["error"]
    return httpx.Response(reply.get("status", 200), json=reply.get("json"), headers=reply.get("headers"), content=reply.get("content"))
real_client = httpx.Client
fake_http = lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)
def one_request(method, url, timeout=None, **kw):
    with fake_http() as c: return c.request(method, url, **kw)
ws.httpx = pytypes.SimpleNamespace(
    get=lambda url, **kw: one_request("GET", url, **kw), post=lambda url, **kw: one_request("POST", url, **kw),
    Client=fake_http, HTTPError=httpx.HTTPError, HTTPStatusError=httpx.HTTPStatusError, InvalidURL=httpx.InvalidURL)
def respond(**kw): reply.clear(); reply.update(kw); requests.clear()

pages = [{"index": 2, "title": "B", "fullurl": "https://en.wikipedia.org/wiki/B"},
         {"index": 1, "title": "A", "fullurl": "https://en.wikipedia.org/wiki/A", "extract": "About A."}]
respond(json={"query": {"pages": pages}})
found = ws.search("apple", "km")
ok("without a key Wikipedia is searched, best match first", ws.provider() == "wikipedia" and [r.title for r in found] == ["A", "B"] and found[0].snippet == "About A.")
ok("the language picks the Wikipedia edition", requests[0].url.host == "km.wikipedia.org")
ws.search("apple", "evil.com/x"); ok("a bad language code cannot change the host", requests[-1].url.host == "en.wikipedia.org")
respond(json={"batchcomplete": True}); ok("no matches -> empty list", ws.search("zzz") == [])
respond(status=500); ok("a server error is reported", fails_with(lambda: ws.search("a"), "returned an error"))
respond(error=httpx.ConnectError("offline")); ok("a network problem is reported", fails_with(lambda: ws.search("a"), "could not be reached"))
respond(json=[1]); ok("an unexpected reply is reported", fails_with(lambda: ws.search("a"), "unexpected"))

settings.tavily_api_key = "tvly-test"
respond(json={"results": [{"title": "T", "url": "https://t.example/1", "content": "x" * 5000}, {"title": "Bad", "url": "javascript:alert(1)", "content": ""}]})
found = ws.search("news")
ok("with a key Tavily is used", ws.provider() == "tavily" and requests[0].url.host == "api.tavily.com" and requests[0].headers["authorization"] == "Bearer tvly-test" and json.loads(requests[0].content)["query"] == "news")
ok("long snippets are cut and unsafe links dropped", len(found) == 1 and len(found[0].snippet) == ws.MAX_SNIPPET_CHARS)
respond(status=401); ok("a wrong Tavily key is explained", fails_with(lambda: ws.search("a"), "TAVILY_API_KEY"))
respond(status=432); ok("a used-up Tavily plan is explained", fails_with(lambda: ws.search("a"), "limit"))
settings.tavily_api_key = ""

# ---------- Part B: reading pages ----------
real_lookup = ws.socket.getaddrinfo
hosts = {"good.example": "93.184.215.14", "inside.example": "192.168.1.5"}
ws.socket = pytypes.SimpleNamespace(getaddrinfo=lambda host, port: [(0, 0, 0, "", (hosts.get(host, host), port))])
HTML = "<head><title>T</title><style>.a{}</style></head><nav>Menu</nav><h1>Title</h1><p>Hello&nbsp;<b>big</b>\n world &amp; co</p><script>bad()</script><table><tr><td>Pop</td><td>42</td></tr></table><footer>Foot</footer>"
respond(content=HTML.encode(), headers={"content-type": "text/html; charset=utf-8"})
text = ws.read_page("https://good.example/a")
ok("visible text is kept", "Title\nHello big world & co" in text and "Pop 42" in text)
ok("menus, scripts, styles and footers are dropped", not any(w in text for w in ("Menu", "bad()", ".a{}", "Foot")))
respond(content=("<p>" + "y" * 50_000).encode(), headers={"content-type": "text/html"})
ok("long pages are shortened", len(ws.read_page("https://good.example/a")) == ws.MAX_PAGE_CHARS)
respond(content=b"hi there", headers={"content-type": "text/plain; charset=nonsense"})
ok("an unknown encoding does not break reading", ws.read_page("https://good.example/a") == "hi there")
respond(content=b"%PDF", headers={"content-type": "application/pdf"})
ok("non-text links are refused", fails_with(lambda: ws.read_page("https://good.example/a"), "not a readable"))
respond(status=404); ok("a missing page is reported", fails_with(lambda: ws.read_page("https://good.example/a"), "could not be opened"))
for url in ("http://127.0.0.1:8000/api/documents", "http://inside.example/", "http://169.254.169.254/", "http://[::1]/", "file:///C:/secret.txt"):
    respond(content=b"secret", headers={"content-type": "text/plain"})
    ok(f"local address is refused: {url}", fails_with(lambda: ws.read_page(url), "cannot be opened") and not requests)
respond(status=302, headers={"location": "http://inside.example/admin"})
ok("a redirect to a local address is refused", fails_with(lambda: ws.read_page("https://good.example/a"), "cannot be opened") and len(requests) == 1)
respond(status=302, headers={"location": "/again"})
ok("endless redirects stop", fails_with(lambda: ws.read_page("https://good.example/a"), "too many times"))

# ---------- Part C: the agent loop with a scripted Gemini ----------
def call(name, **args): return types.Part(function_call=types.FunctionCall(id="c1", name=name, args=args))
def turn(*parts):
    parts = [types.Part(text=p) if isinstance(p, str) else p for p in parts]
    return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model", parts=parts))])
class Models:
    def __init__(self, *script): self.script, self.calls = list(script), []
    def generate_content(self, **kw):
        self.calls.append({**kw, "contents": list(kw["contents"])})
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception): raise step
        return step
def script(*steps):
    models = Models(*steps); agent.get_client = lambda: pytypes.SimpleNamespace(models=models); return models
def tool_results(models, index): return [p.function_response.response for p in models.calls[index]["contents"][-1].parts if p.function_response]

searches, opened = [], []
def fake_search(query, language="en"):
    searches.append((query, language))
    if query == "fail": raise ws.WebSearchError("The web search limit was reached.")
    if query == "nothing": return []
    return [ws.SearchResult(f"{query} {n}", f"https://good.example/{query}/{n}", f"snippet {n}") for n in (1, 2)]
def fake_read(url):
    opened.append(url)
    if "/broken/" in url: raise ws.WebSearchError("The page could not be opened.")
    return f"text of {url}"
ws.search, ws.read_page = fake_search, fake_read

m = script(turn(call("web_search", query="moon", language="en")), turn("It is far [1]."))
text, sources = agent.answer_from_web("How far is the moon?")
ok("searches, then answers", text == "It is far [1]." and searches == [("moon", "en")] and [s.index for s in sources] == [1, 2])
ok("uses the web agent model and allows searching", m.calls[0]["model"] == settings.web_agent_model and m.calls[0]["config"].tool_config.function_calling_config.mode == "AUTO")
ok("the question and today's date are sent", "How far is the moon?" in m.calls[0]["contents"][0].parts[0].text and "Today is" in m.calls[0]["contents"][0].parts[0].text)
result = tool_results(m, 1)[0]
ok("results are numbered and the best one is opened", [r["number"] for r in result["results"]] == [1, 2] and result["results"][0]["page_text"].startswith("text of") and "page_text" not in result["results"][1])
ok("the model's own turn is sent back", m.calls[1]["contents"][1].role == "model" and m.calls[1]["contents"][2].parts[0].function_response.id == "c1")

opened.clear()
m = script(turn(call("web_search", query="moon")), turn(call("read_page", number=2), call("read_page", number=1), call("read_page", number=99)), turn("Done [2]."))
agent.answer_from_web("q"); results = tool_results(m, 2)
ok("another result can be opened by number", results[0]["page_text"] == "text of https://good.example/moon/2")
ok("a page is not opened twice, and unknown numbers are refused", "already" in results[1]["error"] and "error" in results[2] and len(opened) == 2)

m = script(turn(call("web_search", query="broken")), turn("From the snippet [1]."))
ok("an unreadable page still leaves its snippet", agent.answer_from_web("q")[0] == "From the snippet [1]." and "page_text" not in tool_results(m, 1)[0]["results"][0])

m = script(turn(call("web_search", query="moon")))  # never stops searching
text, sources = agent.answer_from_web("q")
ok("the number of steps is limited", len(m.calls) == agent.MAX_STEPS and text == "NOT_FOUND")
ok("the last step must answer", m.calls[-1]["config"].tool_config.function_calling_config.mode == "NONE" and m.calls[-1]["contents"][-1].parts[-1].text == agent.ANSWER_NOW)
ok("repeated results keep their number", len(sources) == 2)
searches.clear(); m = script(turn(*[call("web_search", query=f"q{n}") for n in range(6)]), turn("ok"))
agent.answer_from_web("q"); ok("too many calls in one step are refused", len(searches) == 3 and len(tool_results(m, 1)) == 6)

script(turn(call("web_search", query="fail")), turn("From memory."))
ok("an answer without any working search is not trusted", fails_with(lambda: agent.answer_from_web("q"), "limit"))
m = script(turn(call("web_search", query="fail")), turn(call("web_search", query="moon")), turn("Yes [1]."))
ok("the agent can recover from a failed search", agent.answer_from_web("q")[0] == "Yes [1].")
searches.clear(); script(turn("Hello!")); ok("small talk needs no search", agent.answer_from_web("hi") == ("Hello!", []) and not searches)

# ---------- Part D: the fallback in chat ----------
VECTOR = [1.0] + [0.0] * 767
ing.embed_documents, rs.embed_query = lambda texts, on_progress=None: [VECTOR for _ in texts], lambda text: VECTOR
rag.rewrite_question = lambda question, history, memory="": question
state = {"doc": "NOT_FOUND", "web": ("Far away [2].", [agent.WebSource(n, f"Page {n}", f"https://good.example/{n}", "s") for n in (1, 2)])}
rag.generate_answer = lambda question, chunks: state["doc"]
asked = []
def fake_agent(question):
    asked.append(question)
    if isinstance(state["web"], Exception): raise state["web"]
    return state["web"]
import agents.web.web_fallback as fallback; fallback.answer_from_web = fake_agent
from main import app

with TestClient(app) as c:
    ask = lambda message="q", **extra: c.post("/api/chat", json={"message": message, **extra})
    ok("without documents the web is not used", ask().status_code == 409 and not asked)
    c.post("/api/documents/upload", files={"file": ("a.txt", b"Hello world. " * 60, "text/plain")})
    for _ in range(200):
        if c.get("/api/documents").json()["documents"][0]["status"] == "indexed": break
        time.sleep(0.05)

    state["doc"] = "In the file [1]."; j = ask().json()
    ok("answers from documents never reach the web agent", j["origin"] == "documents" and j["web_sources"] == [] and not asked)
    state["doc"] = "NOT_FOUND"; j = ask("How far is the moon?").json()
    ok("out of scope -> the web agent answers, clearly marked", j["answered"] and j["origin"] == "web" and j["answer"] == "Far away [2]." and asked == ["How far is the moon?"])
    ok("only cited pages are sources, and no passage is", [s["index"] for s in j["web_sources"]] == [2] and j["sources"] == [])
    saved = c.get(f"/api/chat/history/{j['conversation_id']}").json()["messages"][-1]
    ok("the web answer is saved with its sources", saved["origin"] == "web" and saved["web_sources"] == j["web_sources"])

    state["web"] = ("NOT_FOUND", []); j = ask().json()
    ok("nothing on the web either -> refusal that says so", not j["answered"] and j["origin"] == "documents" and "or on the web" in j["answer"])
    for error in (GenerationError("The Gemini rate limit or quota was reached.", 429), ws.WebSearchError("The web search limit was reached.")):
        state["web"] = error; r = ask(); j = r.json()
        ok(f"a web problem keeps the normal refusal ({type(error).__name__})", r.status_code == 200 and not j["answered"] and "limit" in j["answer"] and "couldn't find" in j["answer"])
    state["web"] = ("Hi! [១]", [agent.WebSource(1, "P", "https://good.example/1", "s")]); j = ask().json()
    ok("citations in other digits are converted", j["answer"] == "Hi! [1]" and len(j["web_sources"]) == 1)

    # The setting
    s = c.get("/api/settings").json()
    ok("web search is on by default and names its provider", s["web_search"] is True and s["web_search_provider"] == "wikipedia")
    base = {"top_k": 3, "chunk_size": 300, "chunk_overlap": 50}
    asked.clear(); c.put("/api/settings", json={**base, "web_search": False}); j = ask().json()
    ok("switched off -> only the documents are used", not asked and not j["answered"] and j["answer"] == rag.NOT_FOUND_MESSAGE)
    ok("the key is never sent to the browser", "tavily_api_key" not in json.dumps(s))
asked.clear(); rag.answer_question("q")
ok("the evaluation (default arguments) never uses the web", not asked)

print("ALL WEB AGENT TESTS PASSED")
