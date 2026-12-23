"""The file agent: "make it into pdf" and "create ... as a pdf". Needs no model and no internet."""
import os, sys, tempfile
from urllib.parse import unquote
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tempfile.mkdtemp(), LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import json
from fastapi.testclient import TestClient
import agents.general_chat.general_chat as gchat
from agents.file_maker.file_agent import read_request, unwrap
from main import app
import types as _types, agents.rewriter.question_rewriter as _qr
# The question rewriter gets a stand-in that corrects nothing, so no test goes online.
_qr.get_client = lambda: _types.SimpleNamespace(models=_types.SimpleNamespace(generate_content=lambda **_: _types.SimpleNamespace(text="")))
from schemas.chat import ChatMessageOut, WebSourceReference
from services.conversation_store import store
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

# ---------- which messages ask for a file ----------
def check(name, cases):
    wrong = [(m, got) for m, want in cases.items() if (got := (r := read_request(m)) and (r.format, r.only_file)) != want]
    ok(f"{name} ({len(cases)}) {wrong or ''}", not wrong)
pdf, word = ("pdf", True), ("docx", True)
check("only a file of the previous answer", {
    "make it into pdf": pdf, "Make it a PDF": pdf, "turn that into a pdf file please": pdf, "pdf version please, make it in pdf": pdf,
    "can you turn that recap into pdf?": pdf, "convert this to Word": word, "save it as a word document": word, "give me a pdf": pdf,
    "export as markdown": ("md", True), "create the recap as a pdf": pdf, "I want it in PDF.": pdf, "create a recap pdf": pdf,
    "turn that recap about the US president into pdf": pdf, "ok now make a docx": word, "let's make it a pdf": pdf,
    "ធ្វើវាជា PDF": pdf, "សូមបម្លែងចម្លើយនេះទៅជាPDF": pdf, "បង្កើតឯកសារ Word": word})
pdf, word = ("pdf", False), ("docx", False)
check("a question with its answer as a file", {
    "create a recap of what the US president has done as a pdf": pdf, "Create a PDF with 5 tips for learning Python.": pdf,
    "Make me a Word document: a short leave letter": word, "summarize chapter 2 and save it as Word": word,
    "translate it to Khmer and make it a pdf": pdf, "create a recap of the US president pdf": pdf,
    "summarize https://example.com/a.pdf as a word file": word, "What has the president done? Make it a pdf.": pdf,
    "សូមបង្កើតឯកសារ Word អំពីស្រូវ": word})
check("not a request for a file", dict.fromkeys((
    "What is a PDF?", "summarize this pdf", "what does the pdf say about prices?", "How do I convert Word to PDF?",
    "make a summary of my pdf", "give me the main points from the pdf", "summarize https://example.com/report.pdf",
    "write a script to create a pdf", "tell me in a word", "translate it word for word", "what's in the Word document?",
    "don't make it a pdf", "make a summary of report.pdf", "Recap what US president has done", "explain photosynthesis",
    "Make me an Excel file", "what is the pdf's title?", "Is it in pdf?", "compare the two pdf files")))
asks = lambda m: read_request(m).question
ok("the question loses the words about the file", [asks(m) for m in ("Create a recap of the president as a pdf.", "Create a PDF with 5 tips", "create a recap of the president pdf", "read https://example.com/a.pdf, save it as Word")]
   == ["Create a recap of the president.", "Create a document with 5 tips", "create a recap of the president", "read https://example.com/a.pdf"])
ok("so do requests with two steps", [asks(m) for m in ("make it shorter and save it as pdf", "What has he done? Make it a pdf.", "translate it to Khmer and make it a pdf", "summarize chapter 2 and save it as Word, in Khmer")]
   == ["make it shorter", "What has he done?", "translate it to Khmer", "summarize chapter 2, in Khmer"])
ok("a document in a code block is unwrapped, code is not", unwrap("```markdown\n# A\n\n**b**\n```") == "# A\n\n**b**" and unwrap("```python\nx\n```") == "```python\nx\n```")
long = "```markdown\n# A\n\n" + "text " * 20 + "\n```"
ok("the rest of the message stays as typed", asks("Finish this: once upon a time ... as a pdf, 3.5 pages") == "Finish this: once upon a time ... 3.5 pages")
ok("remarks around the document are left out", unwrap("Here it is:\n\n" + long + "\n\nSave it as .pdf") == "# A\n\n" + ("text " * 20).strip() and unwrap("Use this:\n```markdown\n# A\n```\n" + "words " * 20).startswith("Use this"))

# ---------- in the chat ----------
asked, histories = [], []
def fake_reply(message, history, *rest, **more):
    asked.append(message); histories.append([m.content for m in history]); return "```markdown\n# Rice\n\nIt grows.\n```"
gchat.reply, gchat.check_intent = fake_reply, lambda *a: None
c = TestClient(app)
recap = ChatMessageOut(id="recap", role="assistant", content="He signed **orders** [1].", created_at="t", origin="web", web_sources=[WebSourceReference(index=1, title="News", url="https://example.com/n", snippet="s")])
chat = store.save_exchange(None, "Recap what US president has done", recap).id
send = lambda message, chat=chat, **more: c.post("/api/chat", json={"message": message, "conversation_id": chat, **more})
export = lambda chat, message, kind="md": c.get(f"/api/chat/history/{chat}/messages/{message}/export", params={"format": kind})
name = lambda r: unquote(r.headers["content-disposition"].split("UTF-8''")[1])
for mode in ("general", "documents"):
    r = send("make it into pdf", mode=mode).json()
    ok(f"{mode}: points to the recap, without asking a model or needing documents", r["file"] == {"format": "pdf", "message_id": "recap"} and not asked and all(t in r["answer"] for t in ("Recap what US president has done", "with its sources", "Downloads folder")))
file = export(chat, r["message_id"])
ok("its download is the recap, unchanged and with sources", name(file) == "Recap what US president has done.md" and "He signed **orders** [1]." in file.text and "example.com/n" in file.text)
ok("as a real PDF", export(chat, r["message_id"], "pdf").content.startswith(b"%PDF"))
r = send("ធ្វើវាជា Word", mode="general").json()
ok("asking in Khmer gives a Khmer reply, still for the recap", r["file"] == {"format": "docx", "message_id": "recap"} and "រួចរាល់" in r["answer"])
saved = c.get(f"/api/chat/history/{chat}").json()["messages"][-1]
ok("the button is still there when the chat is opened again", saved["file"] == r["file"])
with c.stream("POST", "/api/chat/stream", json={"message": "make it into pdf", "conversation_id": chat}) as s:
    events = [json.loads(line) for line in s.iter_lines() if line.strip()]
ok("streaming works too", events[-1]["type"] == "done" and events[-1]["response"]["file"]["message_id"] == "recap" and any(e["type"] == "delta" for e in events))

r = send("Create a recap about rice as a pdf", mode="general").json()
ok("a new question is answered and gets the file itself", asked[-1] == "Create a recap about rice" and r["file"] == {"format": "pdf", "message_id": None} and r["answer"] == "# Rice\n\nIt grows.")
ok("the model never sees the notes about files", histories[-1] == ["Recap what US president has done", "He signed **orders** [1]."])
ok("the file's name has no 'as a pdf'", name(export(chat, r["message_id"])) == "Create a recap about rice.md")
ok("the next request takes the newest answer", send("make it into pdf").json()["file"]["message_id"] == r["message_id"])
r = send("make a pdf", chat=None, mode="general").json()
ok("nothing to save yet: asks what it should be about", r["file"] is None and "What should the PDF file be about?" in r["answer"])
r = send("make the first chat into pdf").json()
ok("'the first chat' is the first answer", r["file"]["message_id"] == "recap" and read_request("make the second answer a pdf").position == 1)
old = store.save_exchange(None, "Recap rice", ChatMessageOut(id="good", role="assistant", content="Rice.", created_at="t")).id
store.save_exchange(old, "make it into pdf", ChatMessageOut(id="rewritten", role="assistant", content="Rice, again.", created_at="t"))
ok("a text the model wrote for 'make it into pdf' is not taken for the answer", send("make it into pdf", chat=old).json()["file"]["message_id"] == "good")

# ---------- the corrected sentence ----------
import routes.chat as chat_routes
chat_routes.rewrite_question = lambda m, h, memory="": "Summarize what the head of the Senate of Cambodia has done." if "senat" in m else m
r = send("summary cambodai hed of senat has done as a pdf", chat=None, mode="general").json()
senate = r["conversation_id"]
ok("a message with mistakes: the corrected sentence is given, the model still sees what was typed", r["question"].startswith("Summarize what the head") and asked[-1] == "summary cambodai hed of senat has done")
file = export(senate, r["message_id"])
ok("it is the title and the name of the file", name(file) == "Summarize what the head of the Senate of Cambodia has done.md" and file.text.startswith("# Summarize what the head of the Senate of Cambodia has done\n"))
r = send("make it into pdf", chat=senate).json()
ok("also when the file is asked for afterwards", "Summarize what the head" in r["answer"] and "senat " not in r["answer"])
ok("a correct message is left alone", send("hello there", mode="general").json()["question"] is None)
ok("an ordinary question has no file", send("hello there", mode="general").json()["file"] is None)
