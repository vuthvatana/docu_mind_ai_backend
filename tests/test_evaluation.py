"""Tests for the evaluation module, using stand-ins for Gemini (no network, no API key needed)."""
import hashlib, json, math, os, re, sys, tempfile, types as pytypes
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false")
BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)
from pathlib import Path
import services.ingestion_service as ing, services.retrieval_service as rs, services.rag_service as rag
import services.gemini_client as gc
from services.errors import GenerationError
from evaluation import judge, metrics, runner, report, evaluate_rag
from evaluation.dataset import DEFAULT_DATASET, DEFAULT_DOCS_DIR, load_dataset, EvalCase, normalize
gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

def raises_exit(fn):
    try: fn()
    except SystemExit as e: return str(e)
    return None

# ---------- dataset ----------
ds = load_dataset(DEFAULT_DATASET, DEFAULT_DOCS_DIR)
single = [c for c in ds.cases if not c.is_follow_up]; follow = [c for c in ds.cases if c.is_follow_up]; TOTAL = len(ds.cases)
ok("sample dataset loads: 12 answerable + 5 unanswerable single questions", sum(c.answerable for c in single) == 12 and sum(not c.answerable for c in single) == 5)
ok("sample dataset has 6 answerable + 2 unanswerable follow-ups", sum(c.answerable for c in follow) == 6 and sum(not c.answerable for c in follow) == 2)
bad = Path(tmp) / "bad.json"
data = json.loads(DEFAULT_DATASET.read_text())
data["cases"][0]["evidence"] = ["this sentence is not in the document"]
bad.write_text(json.dumps(data))
msg = raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR))
ok("evidence phrase missing from its document is reported", msg and "does not appear" in msg)
data = json.loads(DEFAULT_DATASET.read_text()); data["cases"][0]["evidence"] = []
bad.write_text(json.dumps(data)); ok("answerable case without evidence is rejected", raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR)) is not None)
data = json.loads(DEFAULT_DATASET.read_text()); data["cases"][1]["id"] = data["cases"][0]["id"]
bad.write_text(json.dumps(data)); ok("duplicate case ids are rejected", "duplicate" in (raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR)) or ""))
data = json.loads(DEFAULT_DATASET.read_text()); data["cases"][0]["query_includes"] = ["x"]
bad.write_text(json.dumps(data)); ok("query checks without a history are rejected", "has no 'history'" in (raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR)) or ""))
data = json.loads(DEFAULT_DATASET.read_text()); data["cases"][-1]["query_includes"] = []
bad.write_text(json.dumps(data)); ok("follow-up without query checks is rejected", "needs 'query_includes'" in (raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR)) or ""))
data = json.loads(DEFAULT_DATASET.read_text()); data["cases"][-1]["history"] = [{"question": "No answer given?"}]
bad.write_text(json.dumps(data)); ok("history turn without an answer is rejected", "needs an 'answer'" in (raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR)) or ""))
bad.write_text("{not json"); ok("invalid JSON gives a readable error", raises_exit(lambda: load_dataset(bad, DEFAULT_DOCS_DIR)) is not None)
ok("missing dataset file gives a readable error", "not found" in (raises_exit(lambda: load_dataset(Path(tmp) / "nope.json", DEFAULT_DOCS_DIR)) or ""))

# ---------- metrics ----------
case = EvalCase(id="c", question="A question?", answerable=True, source="a.txt", evidence=["alpha beta", "gamma delta"], expected_facts=["30", "Tuesday"])
P = lambda i, f, t: metrics.RetrievedPassage(i, f, None, .5, t)
hit, rec, rr = metrics.evaluate_retrieval(case, [P(1, "a.txt", "x"), P(2, "a.txt", "Alpha\n beta here"), P(3, "a.txt", "gamma  delta")])
ok("retrieval: all evidence found -> hit, recall 1, MRR 1/2", hit and rec == 1 and rr == 0.5)
hit, rec, rr = metrics.evaluate_retrieval(case, [P(1, "a.txt", "alpha beta")])
ok("retrieval: partial evidence is a miss with recall 0.5", not hit and rec == .5 and rr == 1)
hit, rec, rr = metrics.evaluate_retrieval(case, [P(1, "other.txt", "alpha beta gamma delta")])
ok("retrieval: right text in the wrong file does not count", not hit and rec == 0 and rr == 0)
ok("fact coverage is case-insensitive and partial", metrics.fact_coverage("It is 30 days", case.expected_facts) == .5 and metrics.fact_coverage("x", []) is None)
fc = EvalCase(id="f", question="And it?", answerable=False, history=[{"question": "q", "answer": "a"}], query_includes=["coffee|gram"], query_excludes=["museum"])
ok("query check: alternatives, missing and unwanted terms", metrics.query_resolved(fc, "How many GRAMS?") and not metrics.query_resolved(fc, "And it?") and not metrics.query_resolved(fc, "Coffee at the museum?"))
ok("empty summary does not crash", metrics.summarize([])["retrieval_relevance"]["hit_rate"] is None)

# ---------- judge parsing and calls (fake SDK client) ----------
ok("JSON inside a code fence is parsed", judge.parse_json_reply('```json\n{"a": 1}\n```') == {"a": 1})
for text in ["not json", "[1, 2]", ""]:
    try: judge.parse_json_reply(text); good = False
    except judge.JudgeError: good = True
    ok(f"unusable judge reply {text!r} raises JudgeError", good)
class FakeModels:
    def __init__(self, text): self.text, self.calls = text, []
    def generate_content(self, **kw): self.calls.append(kw); return pytypes.SimpleNamespace(text=self.text)
def fake(text): m = FakeModels(text); judge.get_client = lambda: pytypes.SimpleNamespace(models=m); return m
passages = [(1, "A"), (2, "B"), (3, "C")]
m = fake('{"excerpts":[{"index":1,"relevant":true},{"index":2,"relevant":false},{"index":9,"relevant":true},{"index":3,"relevant":"yes"}]}')
ok("context judge keeps only valid, strictly-true indexes", judge.judge_context_relevance("q", passages) == [1])
ok("judge asks for JSON and sends the question + excerpts", m.calls[0]["config"].response_mime_type == "application/json" and "Question: q" in m.calls[0]["contents"] and "[3]\nC" in m.calls[0]["contents"])
fake('{"claims":[{"claim":"a","supported":true},{"claim":"b","supported":false},{"claim":"c","supported":true},{"claim":"d"}]}')
score, unsupported = judge.judge_faithfulness("ans", passages)
ok("faithfulness = supported / claims; missing flag counts as unsupported", score == .5 and unsupported == ["b", "d"])
fake('{"claims":[]}'); ok("answer without claims is faithful", judge.judge_faithfulness("ans", passages) == (1.0, []))

# ---------- end to end with stand-ins ----------
STOP = {"the", "how", "what", "which", "does", "many", "much", "for", "are", "and", "was", "from", "all", "can", "who", "have", "has", "into", "day", "days", "per", "must", "should", "often", "long", "that", "with", "this", "when", "where", "there", "each", "than"}
def words(s): return [w.rstrip("s") for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 2 and w not in STOP]
def vec(text):
    v = [0.0] * 768
    for w in words(text): v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 768] += 1
    n = math.sqrt(sum(x * x for x in v)) or 1
    return [x / n for x in v]
embed_calls = [0]
def fake_embed(texts, on_progress=None): embed_calls[0] += 1; return [vec(t) for t in texts]
ing.embed_documents = fake_embed; rs.embed_query = vec
def sentences(t): return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]
# What a perfect rewriter would return for each follow-up.
REWRITES = {
    "fu-single-basket": "How many grams of coffee go into the single basket?",
    "fu-second-item": "How much is the monthly internet allowance at Brightwave Labs?",
    "fu-pronoun": "What time does the Harbor Maritime Museum open, Tuesday to Sunday?",
    "fu-why": "Why should vinegar never be used for descaling the Aurora X2?",
    "fu-two-turns-back": "What do students pay for tickets to the Harbor Maritime Museum?",
    "fu-topic-switch": "How many days per year can employees work from another country?",
    "fu-no-price": "How much does the Aurora X2 cost?",
    "fu-no-sick-leave": "What is the sick leave policy at Brightwave Labs?",
}
CASES = {c.question: c for c in ds.cases}
CASES.update({REWRITES[c.id]: c for c in follow})
histories = []
def rewrite_good(question, history, memory=""):
    if not history: return question
    histories.append(history)
    return REWRITES[next(c.id for c in follow if c.question == question and c.history[0].question == history[0].content)]
rag.rewrite_question = rewrite_good
def gen_good(question, chunks):
    """Answers only when the evidence is really among the retrieved passages (like a perfect model)."""
    case = CASES[question]
    if case.answerable:
        for i, c in enumerate(chunks, 1):
            for s in sentences(c.text):
                if any(normalize(e) in normalize(s) for e in case.evidence): return f"{s} [{i}]"
    return "NOT_FOUND"
def gen_always(question, chunks): return "The answer is 42 and also the moon is made of cheese [1]."
def gen_never(question, chunks): return "NOT_FOUND"
def judge_ctx(question, passages, model=None): return [i for i, t in passages if len(set(words(question)) & set(words(t))) >= 2]
def judge_faith(answer, passages, model=None):
    texts = " ".join(t for _, t in passages); claims = sentences(re.sub(r"\[\d+\]", "", answer))
    bad = [c for c in claims if normalize(c) not in normalize(texts)]
    return (len(claims) - len(bad)) / len(claims), bad
judge.judge_context_relevance, judge.judge_faithfulness = judge_ctx, judge_faith

out = Path(tmp) / "results.json"
def run(gen, *extra):
    rag.generate_answer = gen
    return evaluate_rag.main(["--data-dir", tmp, "--output", str(out), *extra])
import io, contextlib
def run_quiet(gen, *extra):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): code = run(gen, *extra)
    return code, buf.getvalue()

code, text = run_quiet(gen_good)
res = json.loads(out.read_text()); S = S_good = res["summary"]
ok("good pipeline: CLI exits 0 and writes JSON", code == 0 and res["answer_model"] and len(res["cases"]) == TOTAL)
ok("good pipeline: retrieval hit rate is high", S["retrieval_relevance"]["hit_rate"] >= .8 and S["retrieval_relevance"]["mean_reciprocal_rank"] >= .6)
F = S["follow_ups"]
ok("good pipeline: every follow-up is understood and handled correctly", F["cases"] == 8 and F["query_resolved_rate"] == 1.0 and F["behaved_correctly_rate"] == 1.0 and F["hit_rate"] == 1.0 and F["fact_coverage"] == 1.0)
ok("single-question scores do not include follow-ups", S["retrieval_relevance"]["cases"] == 12 and S["refusal"]["unanswerable_cases"] == 5)
ok("scripted history reaches the rewriter, including refusals", any(len(h) == 4 for h in histories) and any(h[-1].role == "assistant" and not h[-1].answered for h in histories))
ok("good pipeline: refuses all unanswerable questions", S["refusal"]["correct_refusal_rate"] == 1.0)
ok("good pipeline: answers are faithful and contain the facts", S["answer_faithfulness"]["score"] == 1.0 and S["answer_correctness"]["fact_coverage"] >= .8)
ok("report lists the four required metric groups", all(k in text for k in ["Retrieval relevance", "Context relevance", "Answer faithfulness", "Correct refusal", "Follow-up questions"]))
from services.document_registry import registry
ok("sample documents are indexed in the evaluation folder", sorted(d.filename for d in registry.list()) == sorted(ds.documents) and all(d.status == "indexed" for d in registry.list()))

first_calls = embed_calls[0]
run_quiet(gen_good); ok("second run reuses the index (no document is embedded again)", embed_calls[0] == first_calls)
before = embed_calls[0]; run_quiet(gen_good, "--reindex"); ok("--reindex embeds the documents again", embed_calls[0] - before >= 3 and len(registry.list()) == 3)

# Vectors from another embedding model or size must not be reused or mixed.
from config import settings
from services import vector_store
original = (settings.embedding_model, settings.embedding_dimensions)
real_documents, real_query = ing.embed_documents, rs.embed_query
for label, model, size in [("model", "another-model", original[1]), ("size", "another-model", 64)]:
    settings.embedding_model, settings.embedding_dimensions = model, size
    ing.embed_documents = lambda texts, on_progress=None: [v[:size] for v in real_documents(texts)]
    rs.embed_query = lambda text: real_query(text)[:size]
    before = embed_calls[0]; code, text = run_quiet(gen_good)
    res = json.loads(out.read_text())
    ok(f"changed embedding {label}: documents are embedded again", code == 0 and "embedding settings changed" in text and embed_calls[0] - before >= 3)
    ok(f"changed embedding {label}: the index works and has no leftovers", res["summary"]["run"]["failed_cases"] == 0 and len(registry.list()) == 3 and vector_store.count_chunks() == sum(d.chunk_count for d in registry.list()))
    before = embed_calls[0]; run_quiet(gen_good)
    ok(f"changed embedding {label}: the next run reuses the new index", embed_calls[0] == before)
settings.embedding_model, settings.embedding_dimensions = original
ing.embed_documents, rs.embed_query = real_documents, real_query

code, text = run_quiet(gen_always)
S = json.loads(out.read_text())["summary"]
ok("hallucinating pipeline: correct-refusal rate drops to 0", S["refusal"]["correct_refusal_rate"] == 0.0)
ok("hallucinating pipeline: faithfulness is low", S["answer_faithfulness"]["score"] < .2)
ok("report points at the unanswerable question that was answered", "answered a question the documents do not cover" in text)
code, text = run_quiet(gen_never)
S = json.loads(out.read_text())["summary"]
ok("always-refusing pipeline: refuses everything, false-refusal rate 1.0", S["refusal"]["correct_refusal_rate"] == 1.0 and S["refusal"]["false_refusal_rate"] == 1.0)
ok("always-refusing pipeline: retrieval metric unaffected", S["retrieval_relevance"]["hit_rate"] >= .8)
ok("--fail-under returns exit code 1 for a weak pipeline", run_quiet(gen_never, "--fail-under", "0.9")[0] == 1)
ok("--fail-under passes a strong pipeline", run_quiet(gen_good, "--fail-under", "0.5")[0] == 0)

# A rewriter that does nothing must show up in the follow-up scores only.
rag.rewrite_question = lambda question, history, memory="": question
gen_lenient = lambda question, chunks: gen_good(question, chunks) if question in CASES else "NOT_FOUND"
code, text = run_quiet(gen_lenient)
broken = json.loads(out.read_text())["summary"]
ok("broken rewriter: only the complete question and 'sick leave' still pass", broken["follow_ups"]["query_resolved_rate"] == 2 / 8)
ok("broken rewriter: single-question scores are unchanged", broken["retrieval_relevance"] == S_good["retrieval_relevance"] and broken["refusal"] == S_good["refusal"])
ok("broken rewriter: the report shows what was searched", "searched for: 'Why?' (not what was meant)" in text and "MISUNDERSTOOD" in text)
ok("broken rewriter: --fail-under notices", run_quiet(gen_lenient, "--fail-under", "0.5")[0] == 1)
rag.rewrite_question = lambda question, history, memory="": rewrite_good(question, history) + (" And the Aurora X2?" if history else "")
run_quiet(gen_lenient, "--case", "fu-topic-switch")
ok("mixing in the old topic counts as misunderstood", json.loads(out.read_text())["summary"]["follow_ups"]["query_resolved_rate"] == 0)
rag.rewrite_question = rewrite_good
run_quiet(gen_good, "--follow-ups")
ok("--follow-ups runs only follow-up cases", len(json.loads(out.read_text())["cases"]) == 8)

code, text = run_quiet(gen_good, "--no-judge")
S = json.loads(out.read_text())["summary"]
ok("--no-judge skips the two graded metrics", S["context_relevance"]["cases"] == 0 and S["answer_faithfulness"]["cases"] == 0 and "n/a" in text)
code, text = run_quiet(gen_good, "--case", "rw-stipend", "--case", "no-ceo")
ok("--case runs only the chosen cases", len(json.loads(out.read_text())["cases"]) == 2)
ok("unknown --case id is reported", raises_exit(lambda: run_quiet(gen_good, "--case", "zzz")) and "Unknown case" in raises_exit(lambda: run_quiet(gen_good, "--case", "zzz")))
ok("--top-k out of range is reported", raises_exit(lambda: run_quiet(gen_good, "--top-k", "50")) is not None)
ok("the real data folder is refused", "Refusing" in (raises_exit(lambda: evaluate_rag.main(["--data-dir", str(Path(BACKEND) / "data")])) or ""))

# ---------- failure handling ----------
def gen_down(question, chunks): raise GenerationError("The Gemini rate limit or quota was reached.", status_code=429)
code, text = run_quiet(gen_down)
res = json.loads(out.read_text())
ok("repeated errors stop the run early with exit code 2", code == 2 and len(res["cases"]) == 3 and "Stopped early" in text)
ok("errors are recorded per case and excluded from averages", all(c["error"] for c in res["cases"]) and res["summary"]["run"]["failed_cases"] == 3)
calls = [0]
def gen_flaky(question, chunks):
    calls[0] += 1
    if calls[0] == 2: raise GenerationError("temporary outage", status_code=503)
    return gen_good(question, chunks)
code, text = run_quiet(gen_flaky)
res = json.loads(out.read_text())
ok("one failed question does not stop the run", code == 0 and len(res["cases"]) == TOTAL and sum(bool(c["error"]) for c in res["cases"]) == 1)
def judge_broken(*a, **k): raise judge.JudgeError("bad json")
judge.judge_context_relevance = judge_broken
code, text = run_quiet(gen_good)
res = json.loads(out.read_text())
ok("a judge failure keeps the other metrics for that case", res["summary"]["run"]["judge_failures"] >= 1 and res["summary"]["refusal"]["correct_refusal_rate"] == 1.0)
print("ALL EVALUATION TESTS PASSED")
