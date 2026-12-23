"""Hybrid search, the file loaders, and reading scanned pages. Needs no internet."""
import io, os, sys, tempfile, time, types as pytypes, zipfile

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", CHUNK_SIZE="300", CHUNK_OVERLAP="50",
                  WEB_SEARCH="false", AUTH_ENABLED="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pathlib import Path
import docx, pptx, pymupdf
from fastapi.testclient import TestClient
from langchain_core.documents import Document
import services.ingestion_service as ing, services.ocr_service as ocr, services.retrieval_service as rs
from config import settings
from services import document_loader as dl, document_text, keyword_search as ks, vector_store as vs
from services.errors import DocumentProcessingError, GenerationError
from services.text_splitter import split_documents

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))


def refused(fn, text):
    try: fn()
    except DocumentProcessingError as exc: return text in str(exc)
    return False


# ---------- Part A: keyword search ----------
ok("codes are found whole and in parts", ks.tokenize("Order AX-204 now") == ["order", "ax-204", "ax", "204", "now"])
ok("common words are ignored", ks.tokenize("What is the price?") == ["price"])
ok("Khmer is searchable without spaces", set(ks.tokenize("ភ្នំពេញ")) & set(ks.tokenize("រាជធានីភ្នំពេញ")) and not set(ks.tokenize("ភ្នំពេញ")) & set(ks.tokenize("សៀមរាប")))
ok("invisible word breaks do not matter", ks.tokenize("ភ្នំ​ពេញ") == ks.tokenize("ភ្នំពេញ"))

VECTOR = [1.0] + [0.0] * 767
OTHER = [0.6, 0.8] + [0.0] * 766
def store(doc, texts, vectors=None):
    vs.add_chunks(doc, f"{doc}.txt", [Document(page_content=t, metadata={"page": None, "chunk_index": i}) for i, t in enumerate(texts)], vectors or [VECTOR] * len(texts))
store("d1", ["The blue hinge AX-204 costs 5 dollars.", "The blue hinge AX-205 costs 6 dollars.", "Opening hours are listed here."])
hits = ks.search("price of AX-205", ["d1"], 10)
ok("the exact code ranks first", hits[0].chunk_index == 1)
ok("no shared words -> no hits", ks.search("zebra", ["d1"], 10) == [] and ks.search("what is the", ["d1"], 10) == [])
ok("only the given documents are searched", ks.search("hinge", ["nope"], 10) == [])
vs.delete_document("d1"); store("d1", ["Completely new text about zebras."])
ok("the cache follows changes", len(ks.search("zebras", ["d1"], 10)) == 1 and ks.search("hinge", ["d1"], 10) == [])
vs.delete_document("d1"); ok("deleted chunks are gone", ks.search("zebras", ["d1"], 10) == [])

# Combined: 30 chunks have the same meaning to the vector search; only the words differ.
registry_rows = [pytypes.SimpleNamespace(id="d2", status="indexed", chunk_count=31, searchable_now=True)]
rs.registry = pytypes.SimpleNamespace(readable=lambda *a, **k: registry_rows)
rs.embed_query = lambda text: VECTOR
store("d2", [f"Part number ZZ-{n} is in stock." for n in range(100, 130)] + ["Unrelated ZZ-999 note."], [VECTOR] * 30 + [OTHER])
found = rs.retrieve("Where is ZZ-999?", 3)
ok("a passage only keywords can find is returned", any("ZZ-999" in c.text for c in found))
ok("...with its real similarity", abs(next(c.score for c in found if "ZZ-999" in c.text) - 0.6) < 0.01)
ok("top_k is respected and nothing is repeated", len(found) == 3 and len({c.chunk_index for c in found}) == 3)
settings.hybrid_search = False
ok("HYBRID_SEARCH=false uses vectors only", not any("ZZ-999" in c.text for c in rs.retrieve("Where is ZZ-999?", 3)))
settings.hybrid_search = True

# ---------- Part B: splitting ----------
chunks = split_documents([Document(page_content="ខ្ញុំចូលចិត្តអាន។" * 60, metadata={})], 300, 0)
ok("Khmer text is split at sentence ends", len(chunks) > 2 and all(c.page_content.endswith("។") for c in chunks))
chunks = split_documents([Document(page_content="One two three four. " * 60, metadata={})], 300, 0)
ok("full stops stay with their sentence", all(c.page_content[0] != "." and c.page_content.endswith(".") for c in chunks))
page = lambda n, text: Document(page_content=text, metadata={"page": n})
joined = dl.carry_over_page_breaks([page(1, "Done. The deadline for\n3"), page(2, "applications is May 1. More."), page(4, "Far away.")])
ok("a sentence cut by a page break is completed on the next page", joined[1].page_content == "The deadline for applications is May 1. More." and joined[1].metadata["page"] == 2)
ok("...but not across missing pages, and page one is unchanged", joined[2].page_content == "Far away." and joined[0].page_content.startswith("Done."))
ok("a finished page carries nothing", dl.unfinished_sentence('He said "stop."\nPage 3 of 9') == "" and dl.unfinished_sentence("ចប់។") == "")
ok("a page without punctuation carries only a little", len(dl.unfinished_sentence("word " * 1000)) <= dl.MAX_CARRIED_CHARS)

ok("tables and new headings are left alone", dl.unfinished_sentence("Fee | 5") == "" and dl.carry_over_page_breaks([page(1, "A list item"), page(2, "Chapter two")])[1].page_content == "Chapter two")

# ---------- Part C: file types ----------
folder = Path(tempfile.mkdtemp())
def write(name, data): (folder / name).write_bytes(data); return folder / name
d = docx.Document(); d.add_heading("Leave policy", 1); d.add_paragraph("Staff get 18 days.")
t = d.add_table(2, 2); [setattr(t.cell(r, c), "text", v) for r, c, v in [(0, 0, "Role"), (0, 1, "Days"), (1, 0, "Intern"), (1, 1, "9")]]; d.add_paragraph("After the table.")
buffer = io.BytesIO(); d.save(buffer); WORD = buffer.getvalue()
text = dl.load_document(write("a.docx", WORD), "docx").pages[0].page_content
ok("Word: headings, text and tables in order", text.split("\n\n") == ["# Leave policy", "Staff get 18 days.", "Role | Days\nIntern | 9", "After the table."])

p = pptx.Presentation(); s = p.slides.add_slide(p.slide_layouts[1]); s.shapes.title.text = "Budget"; s.placeholders[1].text = "It is 5M."; s.notes_slide.notes_text_frame.text = "Say hello"
p.slides.add_slide(p.slide_layouts[6]); s = p.slides.add_slide(p.slide_layouts[5]); s.shapes.title.text = "Third"
buffer = io.BytesIO(); p.save(buffer); SLIDES = buffer.getvalue()
loaded = dl.load_document(write("a.pptx", SLIDES), "pptx")
ok("PowerPoint: slide numbers, text and notes", loaded.page_count == 3 and [x.metadata["page"] for x in loaded.pages] == [1, 3] and loaded.pages[0].page_content == "Budget\n\nIt is 5M.\n\nSpeaker notes: Say hello")

rows = dl.load_document(write("a.csv", "Name;Price;Note\nPen;2;\n\"Big; box\";10;\"two\nlines\";extra\n".encode()), "csv").pages[0].page_content.split("\n")
ok("CSV: every row names its columns", rows == ["Row 1. Name: Pen; Price: 2", "Row 2. Name: Big; box; Price: 10; Note: two lines; Column 4: extra"])
ok("CSV: a single line still works", dl.load_document(write("b.csv", b"just text"), "csv").pages[0].page_content == "just text")
ok("Markdown is read as text", dl.load_document(write("a.md", b"# Hi\n\n- item"), "md").pages[0].page_content == "# Hi\n\n- item")

empty = io.BytesIO(); docx.Document().save(empty)
ok("an empty Word file is explained", refused(lambda: dl.load_document(write("e.docx", empty.getvalue()), "docx"), "No text"))
for name, data, kind, why in [("text named .docx", b"hello", "docx", "valid Word"), ("slides named .docx", SLIDES, "docx", "valid Word"), ("Word named .pptx", WORD, "pptx", "valid PowerPoint"), ("binary .csv", b"a\x00b", "csv", "plain text")]:
    ok(f"refused: {name}", refused(lambda: dl.check_contents(data, kind), why))
bomb = io.BytesIO()
with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("word/document.xml", "x")
    for n in range(4): z.writestr(f"big{n}", b"\0" * (100 * 1024 * 1024))
ok("an archive that unpacks to a huge size is refused", len(bomb.getvalue()) < 2_000_000 and refused(lambda: dl.check_contents(bomb.getvalue(), "docx"), "too large"))

# ---------- Part D: scanned pages ----------
def scan(*kinds):
    """A PDF with text pages ("t"), scanned pages ("s") and blank pages ("b")."""
    pdf = pymupdf.open(); picture = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80)); picture.clear_with(200)
    for kind in kinds:
        q = pdf.new_page()
        if kind == "t": q.insert_text((50, 80), "A normal page with real text.")
        if kind == "s": q.insert_image(q.rect, pixmap=picture)
    return pdf.tobytes()
read = []
replies = {}
class Models:
    def generate_content(self, model, contents):
        read.append((model, contents[0].inline_data)); reply = replies.get(len(read), f"Scanned text {len(read)}.")
        if isinstance(reply, Exception): raise reply
        return pytypes.SimpleNamespace(text=reply)
ocr.get_client = lambda: pytypes.SimpleNamespace(models=Models())
def load(*kinds): read.clear(); return dl.load_document(write("s.pdf", scan(*kinds)), "pdf", lambda a, b: steps.append((a, b)))
steps = []
loaded = load("t", "s", "b", "s")
ok("only scanned pages are sent to Gemini, as images", len(read) == 2 and read[0][0] == settings.ocr_model and read[0][1].mime_type == "image/jpeg" and read[0][1].data[:2] == b"\xff\xd8")
ok("their text keeps the right page numbers", [(x.metadata["page"], x.page_content) for x in loaded.pages] == [(1, "A normal page with real text."), (2, "Scanned text 1."), (4, "Scanned text 2.")])
ok("progress is reported", steps == [(1, 2), (2, 2)] and loaded.warning is None)
replies = {1: "NO_TEXT"}; ok("a picture without text is skipped", [x.metadata["page"] for x in load("t", "s").pages] == [1])
ok("nothing readable at all is explained", refused(lambda: load("s"), "could not be read")); replies = {}
settings.ocr_max_pages = 2; loaded = load("s", "s", "s", "s")
ok("the page limit is respected and reported", len(read) == 2 and "2 scanned pages were skipped" in loaded.warning)
settings.ocr_enabled = False; loaded = load("t", "s")
ok("OCR can be switched off", not read and "1 scanned page was skipped" in loaded.warning)
ok("...and a fully scanned file says why it fails", refused(lambda: load("s"), "switched off"))
settings.ocr_enabled, settings.ocr_max_pages = True, 50

# ---------- Part E: through the API ----------
import services.document_registry as dr
rs.registry = dr.registry
ing.embed_documents = lambda texts, on_progress=None: [VECTOR for _ in texts]
from main import app
with TestClient(app) as c:
    def upload(name, data):
        r = c.post("/api/documents/upload", files={"file": (name, data, "application/octet-stream")})
        if r.status_code != 202: return r.json()
        for _ in range(200):
            doc = next(x for x in c.get("/api/documents").json()["documents"] if x["id"] == r.json()["id"])
            if doc["status"] != "processing": return doc
            time.sleep(0.05)
    for name, data, kind in [("w.docx", WORD, "docx"), ("p.pptx", SLIDES, "pptx"), ("c.csv", b"a,b\n1,2", "csv"), ("m.markdown", b"# T\n\ntext", "md"), ("s.pdf", scan("s"), "pdf")]:
        doc = upload(name, data); ok(f"{name} is indexed", doc["status"] == "indexed" and doc["file_type"] == kind and doc["error"] is None)
    ok("the list of file types reaches the browser", ".docx" in c.get("/api/documents").json()["allowed_extensions"])
    ok("other types are refused with the full list", "PowerPoint" in upload("x.exe", b"MZ")["detail"])
    ok("the full text is kept for the document tools", document_text.load(doc["id"])[0][0] == 1)
    c.delete(f"/api/documents/{doc['id']}"); ok("...and deleted with the document", document_text.load(doc["id"]) is None)
    real = ing.load_document; ing.load_document = lambda *a: (_ for _ in ()).throw(GenerationError("The Gemini rate limit or quota was reached.", 429))
    doc = upload("q.txt", b"hello"); ok("a Gemini problem while reading a scan is explained", doc["status"] == "failed" and "rate limit" in doc["error"]); ing.load_document = real
    dr.registry.update(next(x for x in dr.registry.list() if x.filename == "w.docx").id, index_version=1)
    ok("documents indexed by an older version are offered for re-indexing", c.get("/api/settings").json()["stale_documents"] == 1)

print("ALL SEARCH AND FILE TESTS PASSED")
