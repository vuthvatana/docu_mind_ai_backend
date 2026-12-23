"""Saving an answer as a Word, PDF or Markdown file. Needs no model and no internet."""
import io, os, sys, tempfile
from urllib.parse import unquote
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pymupdf
from docx import Document
from docx.oxml.ns import qn
from fastapi.testclient import TestClient
from schemas.chat import ChatMessageOut, SourceReference, WebSourceReference
from services.answer_export import file_name
from services.conversation_store import store
from main import app
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))

ANSWER = '''Rice needs **water** and *sun* [1]. ដាំ**ស្រូវ**នៅរដូវវស្សា។ See [the guide](https://example.com/a?b=1&c=2).

## Steps

1. Plough
2. Flood
   - 5 cm
   - 10 cm

Then:

1. Plant

| Crop | Days |
|---|---:|
| Rice | **120** |
| Corn |

```python
def f(x):
    return x < 5 & True  # <b>
```

> Quoted

![a field](https://example.com/secret.png)

---

Bad \x0b character, `a[1]` and ~~old~~ text. [click](javascript:alert(1)) and [up](#top) here
'''
sources = [SourceReference(index=1, document_id="d", filename="my_rice_*notes*.pdf", page=3, excerpt="x", score=0.9)]
web = [WebSourceReference(index=2, title="Rice [guide]", url="https://example.com/r (1)", snippet="s")]
c = TestClient(app)
def save(question, answer=ANSWER, owner="local", **more):
    reply = ChatMessageOut(id="m1", role="assistant", content=answer, created_at="2026-01-01", **more)
    return store.save_exchange(None, question, reply, owner_id=owner)
get = lambda chat, kind, message="m1": c.get(f"/api/chat/history/{chat.id}/messages/{message}/export", params={"format": kind})
name = lambda r: unquote(r.headers["content-disposition"].split("UTF-8''")[1])
chat = save("How do I grow rice?", sources=sources, web_sources=web)

# ---- Markdown ----
r = get(chat, "md"); text = r.content.decode("utf-8")
ok("markdown: title, answer and sources", text.startswith("# How do I grow rice?\n\nRice needs **water**") and "## Sources" in text and "page 3" in text)
ok("markdown: the file name comes from the question", name(r) == "How do I grow rice.md" and r.headers["content-type"].startswith("text/markdown"))

# ---- Word ----
r = get(chat, "docx"); doc = Document(io.BytesIO(r.content)); paragraphs = doc.paragraphs
texts = [p.text for p in paragraphs]; styles = {p.text: p.style.name for p in paragraphs}
runs = {run.text: run for p in paragraphs for run in p.runs}
ok("word: headings", styles["How do I grow rice?"] == "Heading 1" and styles["Steps"] == "Heading 2" and styles["Sources"] == "Heading 2")
ok("word: bold and italic, for Khmer too", runs["water"].bold and runs["sun"].italic and runs["ស្រូវ"].font.cs_bold)
ok("word: lists and nested lists", styles["Plough"] == "List Number" and styles["10 cm"] == "List Bullet 2")
number = lambda t: next(p for p in paragraphs if p.text == t)._p.pPr.numPr.numId.val
ok("word: a new numbered list starts again at 1", number("Plough") == number("Flood") != number("Plant"))
cells = [[cell.text for cell in row.cells] for row in doc.tables[0].rows]
ok("word: table, also with a short row", cells == [["Crop", "Days"], ["Rice", "120"], ["Corn", ""]])
code = next(p for p in paragraphs if p.text.startswith("def f"))
ok("word: code keeps its lines, spaces and signs", code.text == "def f(x):\n    return x < 5 & True  # <b>" and code.runs[0].font.name == "Consolas")
links = [rel.target_ref for rel in doc.part.rels.values() if rel.is_external]
ok("word: links work, a dangerous one is not a link", "https://example.com/a?b=1&c=2" in links and not any("javascript" in link or "#top" in link for link in links) and any("and up here" in t for t in texts))
ok("word: no pictures, only the description", not doc.inline_shapes and "a field" in texts and not any("secret.png" in link for link in links))
ok("word: sources with their signs as they are", any(t == "[1] my_rice_*notes*.pdf, page 3" for t in texts) and any("Rice [guide]" in t for t in texts))
khmer = Document(io.BytesIO(get(save("ស្រូវ rice", "# ស្រូវ\n\nរដូវ **វស្សា** a\n\n|ស្រូវ|\n|-|\n\n`ស្រូវ x`\n\n```\nស្រូវ = 1\n```"), "docx").content))
pieces = [(t.text, t.getparent().find(qn("w:rPr") + "/" + qn("w:rFonts"))) for t in khmer.element.body.iter(qn("w:t"))]
font = lambda fonts: fonts.get(qn("w:ascii")) if fonts is not None else None
ok("word: all Khmer text, also in tables and code, has the Khmer font and nothing else has", len(pieces) > 8 and all((font(f) == "Leelawadee UI") == any("\u1780" <= ch <= "\u17ff" for ch in text) for text, f in pieces))
order = [child.tag for child in code._p.pPr]
ok("word: the file follows Word's order of elements", order.index(qn("w:shd")) < order.index(qn("w:ind")))

# ---- PDF ----
r = get(chat, "pdf"); pdf = pymupdf.open("pdf", r.content); text = "".join(page.get_text() for page in pdf)
ok("pdf: title, text, table, code and sources", all(part in text for part in ("How do I grow rice?", "Plough", "Corn", "return x < 5 & True", "my_rice_*notes*.pdf, page 3")))
fonts = " ".join(font[3] for page in pdf for font in page.get_fonts())
ok("pdf: a Khmer font is inside, no character is missing", "Khmer" in fonts and "\ufffd" not in text)
ok("pdf: links work, no pictures", {"https://example.com/a?b=1&c=2", "https://example.com/r%20(1)"} == {link.get("uri") for page in pdf for link in page.get_links()} and not any(page.get_images() for page in pdf))
long = save("Long", "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(120)) + "\n\n```\n" + "x" * 3000 + "\n```\n\nTHE-END")
pdf = pymupdf.open("pdf", get(long, "pdf").content)
ok(f"pdf: a long answer is complete ({len(pdf)} pages)", len(pdf) > 5 and "THE-END" in "".join(page.get_text() for page in pdf))

# ---- names and access ----
ok("a long question is given in full under the title", "> " + "why " * 40 in get(save("why " * 50), "md").text.lower() + " ")
ok("Khmer file names are kept", name(get(save("តើស្រូវដាំយ៉ាងម៉េច?"), "pdf")) == "តើស្រូវដាំយ៉ាងម៉េច.pdf")
ok("file names are safe", [file_name(q, "pdf") for q in ('a/b\\c:"d"', "../../x", "con", "???", "two\nlines")] == ["a b c d.pdf", "x.pdf", "answer con.pdf", "answer.pdf", "two lines.pdf"])
question = store.get(chat.id).messages[0].id
ok("only saved answers: question, unknown answer and unknown chat -> 404", [get(chat, "pdf", question).status_code, get(chat, "pdf", "nope").status_code, c.get("/api/chat/history/nope/messages/m1/export").status_code] == [404] * 3)
ok("someone else's answer -> 404", get(save("Secret", owner="someone-else"), "md").status_code == 404)
ok("other formats are refused", get(chat, "exe").status_code == 422)
