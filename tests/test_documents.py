import os, sys, time, tempfile, hashlib, random
tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", MAX_UPLOAD_MB="1", CHUNK_SIZE="300", CHUNK_OVERLAP="50")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pymupdf
from fastapi.testclient import TestClient
import services.ingestion_service as ing
from services.errors import EmbeddingError
from services import vector_store

def fake_embed(texts, on_progress=None):
    out = []
    for i, t in enumerate(texts):
        rnd = random.Random(hashlib.md5(t.encode()).hexdigest())
        out.append([rnd.random() for _ in range(768)])
        if on_progress and (i+1) % 2 == 0: on_progress(i+1, len(texts))
    if on_progress: on_progress(len(texts), len(texts))
    return out
ing.embed_documents = fake_embed

from main import app
def make_pdf(pages, encrypt=False):
    d = pymupdf.open()
    for t in pages:
        p = d.new_page()
        if t: p.insert_textbox(pymupdf.Rect(50,50,550,780), t, fontsize=11)
    if encrypt: return d.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
    return d.tobytes()

def wait(c, did, timeout=20):
    for _ in range(timeout*10):
        docs = {d["id"]: d for d in c.get("/api/documents").json()["documents"]}
        if docs[did]["status"] != "processing": return docs[did]
        time.sleep(0.1)
    raise SystemExit("timeout")

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
lorem = "Photosynthesis converts light into chemical energy. " * 20
with TestClient(app) as c:
    r = c.get("/api/documents"); ok("empty list", r.json()["documents"] == [] and r.json()["max_upload_mb"] == 1)

    pdf = make_pdf([lorem, "", lorem + " second"])
    r = c.post("/api/documents/upload", files={"file": ("../../evil/Report.PDF", pdf, "application/pdf")})
    ok("pdf upload 202, filename sanitized", r.status_code == 202 and r.json()["filename"] == "Report.PDF" and r.json()["status"] == "processing")
    ok("response hides internals", "content_hash" not in r.json())
    d = wait(c, r.json()["id"])
    ok(f"pdf indexed ({d['chunk_count']} chunks, {d['page_count']} pages)", d["status"] == "indexed" and d["page_count"] == 3 and d["chunk_count"] > 2 and d["progress"] == 100)
    ok("chroma has the chunks", vector_store.count_chunks(d["id"]) == d["chunk_count"])
    col = vector_store._get_collection()
    pages = {m["page"] for m in col.get(where={"document_id": d["id"]}, include=["metadatas"])["metadatas"]}
    ok(f"page numbers kept {sorted(pages)} (blank page 2 skipped)", pages == {1, 3})
    pdf_id = d["id"]

    r = c.post("/api/documents/upload", files={"file": ("copy.pdf", pdf, "application/pdf")})
    ok("identical content -> 409", r.status_code == 409 and "Report.PDF" in r.json()["detail"])
    r = c.post("/api/documents/upload", files={"file": ("report.pdf", make_pdf(["different"]), "application/pdf")})
    ok("same name, new content -> 409", r.status_code == 409)

    txt = ("Café résumé naïve. " * 60).encode("cp1252")
    r = c.post("/api/documents/upload", files={"file": ("notes.txt", txt, "text/plain")})
    d = wait(c, r.json()["id"]); ok("cp1252 txt indexed, no pages", d["status"] == "indexed" and d["page_count"] is None)
    pages = {m["page"] for m in col.get(where={"document_id": d["id"]}, include=["metadatas"])["metadatas"]}
    ok("txt page stored as 0", pages == {0}); txt_id = d["id"]

    bad = {
        "wrong type": ("a.docx", b"hello", 400),
        "empty": ("e.txt", b"", 400),
        "fake pdf": ("f.pdf", b"not a pdf at all", 400),
        "binary txt": ("b.txt", b"abc\x00\x01\x02", 400),
        "too big": ("big.txt", b"a" * (1024*1024 + 10), 413),
    }
    for k, (n, b, code) in bad.items():
        r = c.post("/api/documents/upload", files={"file": (n, b, "application/octet-stream")})
        ok(f"reject {k} -> {code}", r.status_code == code)

    for label, data, frag in [
        ("corrupt pdf", b"%PDF-1.4\ngarbage garbage", "could not be read"),
        ("scanned/blank pdf", make_pdf(["", ""]), "No text was found"),
        ("encrypted pdf", make_pdf([lorem], encrypt=True), "password"),
        ("whitespace txt", b"   \n\n  ", "empty"),
    ]:
        ext = "txt" if "txt" in label else "pdf"
        r = c.post("/api/documents/upload", files={"file": (f"{label}.{ext}", data, "application/octet-stream")})
        ok(f"{label} accepted for processing", r.status_code == 202)
        d = wait(c, r.json()["id"])
        ok(f"{label} -> failed with clear message", d["status"] == "failed" and frag in d["error"]); 
        ok(f"{label} left no chunks", vector_store.count_chunks(d["id"]) == 0)

    def boom(texts, on_progress=None): raise EmbeddingError("The Gemini rate limit or quota was reached. Wait a minute and try again.")
    ing.embed_documents = boom
    r = c.post("/api/documents/upload", files={"file": ("quota.txt", b"some text " * 40, "text/plain")})
    d = wait(c, r.json()["id"]); ok("gemini error -> failed w/ friendly message", d["status"] == "failed" and "rate limit" in d["error"])
    ing.embed_documents = fake_embed
    r = c.post("/api/documents/upload", files={"file": ("quota.txt", b"some text " * 40, "text/plain")})
    ok("re-upload of failed doc replaces it", r.status_code == 202)
    d = wait(c, r.json()["id"]); ok("...and now indexes", d["status"] == "indexed")
    names = [x["filename"] for x in c.get("/api/documents").json()["documents"] if x["filename"] == "quota.txt"]
    ok("no duplicate quota.txt row", len(names) == 1)

    r = c.delete(f"/api/documents/{pdf_id}")
    ok("delete ok", r.status_code == 200 and r.json()["deleted"])
    ok("chunks removed from chroma", vector_store.count_chunks(pdf_id) == 0)
    ok("saved file removed", not any(f.startswith(pdf_id) for f in os.listdir(os.path.join(tmp, "uploads"))))
    ok("delete again -> 404", c.delete(f"/api/documents/{pdf_id}").status_code == 404)
    ok("other doc untouched", vector_store.count_chunks(txt_id) > 0)
    ok("pdf can be re-uploaded after delete", c.post("/api/documents/upload", files={"file": ("Report.PDF", pdf, "application/pdf")}).status_code == 202)
    time.sleep(1.5)

# restart: persistence + stale processing cleanup
import json
reg = os.path.join(tmp, "documents.json"); data = json.load(open(reg)); data[0]["status"] = "processing"; json.dump(data, open(reg, "w"))
from services.document_registry import DocumentRegistry
r2 = DocumentRegistry(__import__("pathlib").Path(reg)); n = r2.fail_stale_processing()
ok("registry persisted across restart + stale processing failed", n == 1 and len(r2.list()) == len(data))
print("ALL BACKEND TESTS PASSED")
