"""Folders for documents: move a document, rename a folder, remove a folder."""
import json, os, sys, tempfile

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="false")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastapi.testclient import TestClient
from config import settings
from main import app
from services.document_registry import DocumentRecord, DocumentRegistry, registry

ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))
client = TestClient(app)


def add(doc_id, owner="local", folder=None):
    registry.add(DocumentRecord(
        id=doc_id, owner_id=owner, filename=f"{doc_id}.pdf", file_type="pdf", size_bytes=1,
        status="indexed", chunk_count=3, uploaded_at=f"2026-12-{10 + len(registry.list()):02d}T00:00:00+00:00",
        content_hash=doc_id, stored_filename=f"{doc_id}.pdf", folder=folder,
    ))


folders = lambda: {d["id"]: d["folder"] for d in client.get("/api/documents").json()["documents"]}
move = lambda doc_id, folder: client.patch(f"/api/documents/{doc_id}", json={"folder": folder})

for doc_id in ("a", "b", "c"):
    add(doc_id)
add("theirs", owner="someone-else", folder="Contracts")

ok("documents start outside any folder", folders() == {"a": None, "b": None, "c": None})

r = move("a", "Contracts")
ok("a new name makes a folder", r.status_code == 200 and r.json()["folder"] == "Contracts")
ok("the list shows it", folders()["a"] == "Contracts")
r = move("b", "  contracts  ")
ok("the same name in other capitals joins that folder", r.json()["folder"] == "Contracts")
r = move("c", "Notes\n 2024/25\t")
ok("spaces and line breaks are tidied; a slash is fine", r.json()["folder"] == "Notes 2024/25")
ok("another account's folder is not reused or shown", registry.get("theirs").folder == "Contracts" and "theirs" not in folders())

ok("a folder name that is too long is refused", move("a", "x" * 61).status_code == 422)
ok("moving an unknown document -> 404", move("nope", "X").status_code == 404)
ok("another account's document cannot be moved", move("theirs", "Mine").status_code == 404 and registry.get("theirs").folder == "Contracts")

r = move("c", "")
ok("an empty folder takes it out", r.json()["folder"] is None and folders()["c"] is None)
move("c", "Notes 2024/25")
ok("null takes it out too", move("c", None).json()["folder"] is None)
move("c", "Notes 2024/25")

rename = lambda name, new: client.post("/api/documents/folders/rename", json={"name": name, "new_name": new})
r = rename("Contracts", "Legal")
ok("renaming moves every document of the folder", r.status_code == 200 and r.json() == {"folder": "Legal", "documents": 2} and folders() == {"a": "Legal", "b": "Legal", "c": "Notes 2024/25"})
ok("another account's folder of the same name is untouched", registry.get("theirs").folder == "Contracts")
r = rename("Legal", "LEGAL")
ok("a folder can change its own capitals", r.json()["folder"] == "LEGAL" and folders()["a"] == "LEGAL")
r = rename("LEGAL", "notes 2024/25")
ok("renaming to another folder's name merges them, with its spelling", r.json() == {"folder": "Notes 2024/25", "documents": 2} and set(folders().values()) == {"Notes 2024/25"})
ok("renaming a folder that does not exist -> 404", rename("Nothing", "X").status_code == 404)
ok("renaming another account's folder -> 404", rename("Contracts", "Stolen").status_code == 404 and registry.get("theirs").folder == "Contracts")
ok("an empty new name is refused", rename("Notes 2024/25", "   ").status_code == 422)

r = client.post("/api/documents/folders/remove", json={"name": "Notes 2024/25"})
ok("removing a folder keeps its documents, outside any folder", r.json() == {"folder": None, "documents": 3} and folders() == {"a": None, "b": None, "c": None})
ok("removing a folder that does not exist -> 404", client.post("/api/documents/folders/remove", json={"name": "Notes 2024/25"}).status_code == 404)

move("a", "Saved")
saved = json.loads(settings.registry_file.read_text(encoding="utf-8"))
ok("the folder is saved in documents.json", next(d for d in saved if d["id"] == "a")["folder"] == "Saved")
ok("it is still there after a restart", DocumentRegistry(settings.registry_file).get("a").folder == "Saved")
registry.update("a", status="processing", progress=10)
registry.update("a", status="indexed", progress=100)
ok("re-indexing keeps the folder", registry.get("a").folder == "Saved")

old = settings.registry_file.with_name("old.json")
old.write_text(json.dumps([{k: v for k, v in saved[0].items() if k != "folder"}]), encoding="utf-8")
ok("documents saved before folders still load", DocumentRegistry(old).list()[0].folder is None)

print("\nAll folder checks passed.")
