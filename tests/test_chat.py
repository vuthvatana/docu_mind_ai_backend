import os, sys, time, tempfile, hashlib, re, math, types as pytypes
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_MODEL="gemini-3.6-flash", YOUTUBE_WITH_GEMINI="false", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", CHUNK_SIZE="300", CHUNK_OVERLAP="50", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pymupdf
from google.genai import errors as gerr, types as gtypes
from fastapi.testclient import TestClient
import services.gemini_client as gc, services.gemini_service as gs, services.ingestion_service as ing
import services.retrieval_service as rs, services.rag_service as rag
from services.errors import GenerationError, EmbeddingError
from services.vector_store import RetrievedChunk
gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

# ---------- Part A: gemini_service against a fake SDK client ----------
class FakeModels:
    def __init__(self, behaviours): self.behaviours, self.calls = list(behaviours), []
    def generate_content(self, **kw):
        self.calls.append(kw); b = self.behaviours.pop(0)
        if isinstance(b, Exception): raise b
        return b
def fake_client(*behaviours):
    m = FakeModels(behaviours); gs.get_client = lambda: pytypes.SimpleNamespace(models=m); return m
resp = lambda text: pytypes.SimpleNamespace(text=text, prompt_feedback=None)
chunks = [RetrievedChunk("d1", "a.pdf", 3, 0, "Chlorophyll absorbs light.", .9), RetrievedChunk("d2", "n.txt", None, 1, "Notes text.", .5)]

m = fake_client(resp("  Answer [1]  "))
out = gs.generate_answer("What is chlorophyll?", chunks); call = m.calls[0]
ok("returns stripped text", out == "Answer [1]")
ok("model from settings", call["model"] == "gemini-3.6-flash")
cfg = call["config"]
ok("system instruction set, no temperature/top_p/top_k", "NOT_FOUND" in cfg.system_instruction and "summary" in cfg.system_instruction and cfg.temperature is None and cfg.top_p is None and cfg.top_k is None)
ok("prompt numbers excerpts with file+page", "[1] Source: a.pdf, page 3\nChlorophyll absorbs light." in call["contents"] and "[2] Source: n.txt\nNotes text." in call["contents"])
ok("prompt ends with the question", call["contents"].endswith("Question: What is chlorophyll?"))

fake_client(resp(None))
try: gs.generate_answer("q", chunks); ok("blocked/empty -> GenerationError", False)
except GenerationError as e: ok("blocked/empty -> GenerationError", "safety" in str(e))

def api_err(cls, code, status, msg): return cls(code, {"error": {"code": code, "status": status, "message": msg}})
m = fake_client(api_err(gerr.ServerError, 503, "UNAVAILABLE", "overloaded"), resp("ok after retry"))
ok("503 is retried then succeeds", gs.generate_answer("q", chunks) == "ok after retry" and len(m.calls) == 2)
m = fake_client(*[api_err(gerr.ClientError, 429, "RESOURCE_EXHAUSTED", "quota")] * 5)
try: gs.generate_answer("q", chunks); ok("429 -> error", False)
except GenerationError as e: ok(f"429 retried 3x then friendly error (status {e.status_code})", e.status_code == 429 and "rate limit" in str(e) and len(m.calls) == 3)
m = fake_client(api_err(gerr.ClientError, 400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."))
try: gs.generate_answer("q", chunks); ok("bad key -> error", False)
except GenerationError as e: ok("bad key is not retried, mapped to 503 with advice", e.status_code == 503 and "API key" in str(e) and len(m.calls) == 1)
m = fake_client(*[ConnectionError("dns")] * 5)
try: gs.generate_answer("q", chunks); ok("network -> error", False)
except GenerationError as e: ok("network failure -> 503 friendly", e.status_code == 503 and "internet" in str(e))

# ---------- Part B: full pipeline over HTTP ----------
def vec(text):
    v = [0.0] * 768
    for w in re.findall(r"[a-z]+", text.lower()):
        if len(w) > 2: v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 768] += 1
    n = math.sqrt(sum(x*x for x in v)) or 1
    return [x / n for x in v]
ing.embed_documents = lambda texts, on_progress=None: [vec(t) for t in texts]
rs.embed_query = vec

calls = []
def fake_generate(question, chunks):
    calls.append((question, chunks))
    qw = set(re.findall(r"[a-z]{4,}", question.lower()))
    best = max(range(len(chunks)), key=lambda i: len(qw & set(re.findall(r"[a-z]{4,}", chunks[i].text.lower()))))
    overlap = len(qw & set(re.findall(r"[a-z]{4,}", chunks[best].text.lower())))
    if overlap < 2: return "NOT_FOUND"
    return f"**Answer** found in the documents [{best + 1}]."
gs_generate = fake_generate
rag.generate_answer = lambda q, c: gs_generate(q, c)

from main import app
import types as _types, agents.rewriter.question_rewriter as _qr
# The question rewriter gets a stand-in that corrects nothing, so no test goes online.
_qr.get_client = lambda: _types.SimpleNamespace(models=_types.SimpleNamespace(generate_content=lambda **_: _types.SimpleNamespace(text="")))
def make_pdf(pages):
    d = pymupdf.open()
    for t in pages:
        p = d.new_page(); p.insert_textbox(pymupdf.Rect(50, 50, 550, 780), t, fontsize=11)
    return d.tobytes()
def wait_all(c):
    for _ in range(200):
        docs = c.get("/api/documents").json()["documents"]
        if docs and all(d["status"] != "processing" for d in docs): return docs
        time.sleep(0.1)
bio = ("Photosynthesis is the process by which plants convert sunlight into chemical energy. Chlorophyll is the green pigment that absorbs sunlight. " * 4)
fin = ("The quarterly budget was approved on Friday. Marketing revenue increased while hiring costs were reduced across departments. " * 4)
hist = [("The Roman Empire expanded across the Mediterranean under emperor Augustus. Roman legions built roads and aqueducts. " * 4),
        ("The Ottoman Empire captured Constantinople in 1453 under sultan Mehmed. Ottoman architecture flourished in Istanbul. " * 4)]

with TestClient(app) as c:
    r = c.post("/api/chat", json={"message": "anything"}); ok("no documents -> 409 with clear message", r.status_code == 409 and "Upload" in r.json()["detail"])
    for name, data, ct in [("biology.txt", bio.encode(), "text/plain"), ("finance.txt", fin.encode(), "text/plain"), ("history.pdf", make_pdf(hist), "application/pdf")]:
        assert c.post("/api/documents/upload", files={"file": (name, data, ct)}).status_code == 202
    docs = wait_all(c); ok("3 documents indexed", len(docs) == 3 and all(d["status"] == "indexed" for d in docs))

    r = c.post("/api/chat", json={"message": "What does chlorophyll absorb during photosynthesis?"}); j = r.json()
    ok("answered with 200 and model name", r.status_code == 200 and j["answered"] and j["model"] == "gemini-3.6-flash")
    ok("answered reply also lists all 3 retrieved passages", len(j["retrieved"]) == 3)
    ok("answer keeps markdown and citation", "**Answer**" in j["answer"] and re.search(r"\[\d\]", j["answer"]))
    ok("only cited source returned, from biology.txt", len(j["sources"]) == 1 and j["sources"][0]["filename"] == "biology.txt" and j["sources"][0]["page"] is None)
    s = j["sources"][0]; ok("source has index, excerpt, score in 0-1", s["index"] == 1 and "Chlorophyll" in s["excerpt"] and 0 < s["score"] <= 1)
    q, sent = calls[-1]; ok("exactly top 3 chunks passed to Gemini (default TOP_K)", len(sent) == 3)
    ok("best chunk is first and from the right document", sent[0].filename == "biology.txt")
    ok("scores are sorted best-first", [x.score for x in sent] == sorted([x.score for x in sent], reverse=True))

    j = c.post("/api/chat", json={"message": "When did the Ottoman sultan capture Constantinople?"}).json()
    ok("PDF source carries page number 2", j["answered"] and j["sources"][0]["filename"] == "history.pdf" and j["sources"][0]["page"] == 2)

    j = c.post("/api/chat", json={"message": "Explain quantum chromodynamics lattice gauge theory"}).json()
    ok("missing info -> answered False, fixed refusal, no sources", j["answered"] is False and j["sources"] == [] and "couldn't find" in j["answer"])
    ok("refusal still reports the 3 passages that were checked", len(j["retrieved"]) == 3 and all(x["excerpt"] and x["filename"] for x in j["retrieved"]))

    for variant in ["**NOT_FOUND**", "not_found.", "NOT_FOUND\nThe documents discuss other things.", "`NOT_FOUND`"]:
        gs_generate = lambda q, ch, v=variant: v
        ok(f"refusal variant {variant!r}", c.post("/api/chat", json={"message": "x y z"}).json()["answered"] is False)
    gs_generate = lambda q, ch: "Plan covers A [1, 3] and B [2][3]. Bogus [9] and [0]."
    j = c.post("/api/chat", json={"message": "multi cite"}).json()
    ok("citation styles parsed, out-of-range ignored", [x["index"] for x in j["sources"]] == [1, 2, 3])
    gs_generate = lambda q, ch: "An answer with no citation markers at all."
    j = c.post("/api/chat", json={"message": "no cite"}).json()
    ok("uncited answer lists no sources, only the passages that were checked", j["answered"] and j["sources"] == [] and len(j["retrieved"]) == 3)
    gs_generate = fake_generate
    j = c.post("/api/chat", json={"message": "What does chlorophyll absorb during photosynthesis?", "top_k": 1}).json()
    ok("top_k override respected", len(calls[-1][1]) == 1)

    ok("blank message -> 422", c.post("/api/chat", json={"message": "   "}).status_code == 422)
    ok("too long -> 422", c.post("/api/chat", json={"message": "a" * 2001}).status_code == 422)
    ok("top_k 0 -> 422", c.post("/api/chat", json={"message": "hi", "top_k": 0}).status_code == 422)

    def boom(q, ch): raise GenerationError("The Gemini rate limit or quota was reached. Wait a minute and try again.", status_code=429)
    gs_generate = boom
    r = c.post("/api/chat", json={"message": "hello there"}); ok("Gemini rate limit -> 429 with message", r.status_code == 429 and "rate limit" in r.json()["detail"])
    def boom2(q, ch): raise EmbeddingError("Gemini rejected the API key.", status_code=503)
    rs.embed_query = lambda q: boom2(q, None)
    r = c.post("/api/chat", json={"message": "hello there"}); ok("embedding failure on a question -> 503", r.status_code == 503)
    rs.embed_query = vec; gs_generate = fake_generate

    r = c.post("/api/documents/upload", files={"file": ("tmp.txt", b"temporary notes about gardens and flowers " * 10, "text/plain")})
    wait_all(c); did = r.json()["id"]
    c.delete(f"/api/documents/{did}")
    j = c.post("/api/chat", json={"message": "gardens flowers temporary notes"}).json()
    ok("deleted document is never retrieved", all(x["filename"] != "tmp.txt" for x in j["sources"]) and all(ch.filename != "tmp.txt" for ch in calls[-1][1]))
print("ALL CHAT TESTS PASSED")
