"""Rate limits, timeouts and batching when talking to Gemini. Needs no internet:
the timeout checks use the real SDK against a local server that never answers."""
import os, socket, sys, tempfile, time, types as pytypes

# A server that accepts connections but never replies.
hung = socket.socket(); hung.bind(("127.0.0.1", 0)); hung.listen(16)
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tempfile.mkdtemp(), LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false",
                  GOOGLE_GEMINI_BASE_URL=f"http://127.0.0.1:{hung.getsockname()[1]}",
                  EMBEDDING_BATCH_SIZE="2", EMBEDDING_BATCH_DELAY="3", NO_PROXY="127.0.0.1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from google.genai import errors as gerr
from pydantic import ValidationError
import services.embedding_service as es, services.gemini_client as gc, services.gemini_service as gs
import agents.rewriter.question_rewriter as qr
from config import Settings, settings
from schemas.chat import ChatMessageOut
from services.errors import EmbeddingError, GenerationError
from services.vector_store import RetrievedChunk

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
waits = []
gc.time = es.time = pytypes.SimpleNamespace(sleep=waits.append)


def rate_limit(*details):
    return gerr.ClientError(429, {"error": {"code": 429, "message": "quota", "details": list(details)}})


RETRY_37 = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}
PER_DAY = {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
           "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}


def attempt(*behaviours, **options):
    """Run call_with_retry over scripted outcomes. Returns (result or error, calls, waits)."""
    waits.clear()
    script, calls = list(behaviours), []
    def fn():
        calls.append(1)
        outcome = script.pop(0)
        if isinstance(outcome, Exception): raise outcome
        return outcome
    try: result = gc.call_with_retry(fn, GenerationError, "test", **options)
    except GenerationError as exc: result = exc
    return result, len(calls), list(waits)


# ---- Rate limits ----
result, calls, waited = attempt(*[rate_limit()] * 6, max_attempts=6, patient=True)
ok("background work outlasts a one-minute quota", calls == 6 and waited == [15, 30, 60, 60, 60])
ok("...and still ends with a friendly error", result.status_code == 429 and "rate limit" in str(result))
result, _, waited = attempt(rate_limit(RETRY_37), "done", patient=True)
ok("the wait Gemini asks for is respected", result == "done" and waited == [38])
_, _, waited = attempt(rate_limit({"retryDelay": "900s"}), "done", patient=True)
ok("a very long requested wait is capped", waited == [60])
_, _, waited = attempt(rate_limit(RETRY_37), "done")
ok("a waiting user gets short waits", waited == [2])
for patient in (True, False):
    result, calls, waited = attempt(rate_limit(PER_DAY, RETRY_37), "done", patient=patient)
    ok(f"a used-up daily quota is not retried (patient={patient})",
       calls == 1 and waited == [] and result.status_code == 429 and "daily" in str(result))
for body in (None, [], "text", {"error": "text"}, {"error": {"details": "text"}}, {"error": {"details": [None, {"violations": None}]}}):
    error = rate_limit(); error.details = body
    ok(f"unexpected error body is handled: {body!r}", attempt(error, "done", patient=True)[0] == "done")
_, _, waited = attempt(gerr.ServerError(503, {"error": {"code": 503, "message": "busy"}}), "done", patient=True)
ok("outages keep the short backoff", waited == [2])

# ---- Batches ----
class Models:
    def __init__(self): self.calls, self.failures = [], []
    def embed_content(self, **kw):
        self.calls.append(kw)
        if self.failures: raise self.failures.pop()
        return pytypes.SimpleNamespace(embeddings=[pytypes.SimpleNamespace(values=[3.0, 4.0]) for _ in kw["contents"]])

models = Models()
es.get_client = lambda: pytypes.SimpleNamespace(models=models)
waits.clear()
ok("every text gets a vector", len(es.embed_documents(list("abcde"))) == 5 and len(models.calls) == 3)
ok("there is a pause between batches, not before the first", waits == [3, 3])
models.calls.clear(); waits.clear()
real_embed = models.embed_content
def second_batch_limited(**kw):
    if len(models.calls) == 1: models.failures = [rate_limit()]
    return real_embed(**kw)
models.embed_content = second_batch_limited
ok("a rate limit repeats only the batch it hit",
   len(es.embed_documents(list("abcd"))) == 4 and [c["contents"] for c in models.calls] == [["a", "b"], ["c", "d"], ["c", "d"]])
ok("...after a long wait", waits == [3, 15])
models.calls.clear(); es.embed_query("q")
ok("a question is embedded with the quick timeout", models.calls[0]["config"].http_options.timeout == 15_000)
es.get_client = gc.get_client

# ---- Timeouts (real SDK, hung server) ----
ok("the client has the configured timeout", gc.get_client()._api_client._http_options.timeout == 60_000)
settings.gemini_timeout_seconds = 1  # below the allowed minimum, to keep the test fast
gc._client = None


def timed(fn):
    waits.clear(); start = time.monotonic()
    try: value = fn()
    except (GenerationError, EmbeddingError) as exc: value = exc
    return value, time.monotonic() - start


chunk = RetrievedChunk("d", "a.txt", None, 0, "text", 0.9)
error, seconds = timed(lambda: gs.generate_answer("q", [chunk]))
ok("a hung answer request ends with a clear 504", isinstance(error, GenerationError) and error.status_code == 504 and "too long" in str(error))
ok("...without repeating it while the user waits", waits == [] and seconds < 10)
error, seconds = timed(lambda: es.embed_query("q"))
ok("a hung question embedding ends too", isinstance(error, EmbeddingError) and error.status_code == 504 and seconds < 10)
history = [ChatMessageOut(id="1", role="user", content="Hi", created_at="")]
value, seconds = timed(lambda: qr.rewrite_question("and then?", history))
ok("a hung rewrite falls back to the question as typed", value == "and then?" and seconds < 10)
error, _ = timed(lambda: es.embed_documents(["a"]))
ok("background work retries timeouts, then gives up", isinstance(error, EmbeddingError) and error.status_code == 504 and len(waits) == 5)

# ---- Ollama on another computer: a reply can get lost on the way ----
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import services.ollama_client as oc

lost, asked, release = [1], [], threading.Event()  # lost[0]: how many replies never arrive


class FakeOllama(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        asked.append(self.path)
        if len(asked) <= lost[0]:
            release.wait(10)
            return
        self.send_response(200); self.end_headers(); self.wfile.write(b'{"embeddings": [[3.0, 4.0]]}')
    def log_message(self, *args): pass


fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama); fake.daemon_threads = True
threading.Thread(target=fake.serve_forever, daemon=True).start()
settings.llm_provider, settings.ollama_url = "ollama", f"http://127.0.0.1:{fake.server_port}"
es.QUERY_TIMEOUT_SECONDS = 0.5
ok("a question is embedded again when Ollama's reply is lost", es.embed_query("q") == [0.6, 0.8] and len(asked) == 2)
asked.clear(); lost[0] = 99
error, seconds = timed(lambda: es.embed_query("q"))
ok("...but not forever", isinstance(error, EmbeddingError) and error.status_code == 504 and len(asked) == 3 and seconds < 5)
asked.clear()
error, _ = timed(lambda: oc.chat([], GenerationError, "test", timeout=0.5))
ok("a slow answer is not asked for again", isinstance(error, GenerationError) and asked.count("/api/chat") == 1)
release.set(); fake.shutdown()
settings.llm_provider = "gemini"

# ---- Configuration ----
for field, value in (("gemini_timeout_seconds", 5), ("embedding_batch_delay", -1)):
    try: Settings(**{field: value}); ok(f"{field}={value} is rejected", False)
    except ValidationError: ok(f"{field}={value} is rejected", True)

print("ALL RELIABILITY TESTS PASSED")
