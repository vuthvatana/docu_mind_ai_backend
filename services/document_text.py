"""The extracted text of each document, kept in backend/data/texts.

The document tools need the whole text, not just some passages. Keeping it also means
scanned pages do not have to be read again.
"""

import json
import os
from pathlib import Path

from langchain_core.documents import Document

from config import settings


def _path(document_id: str) -> Path:
    return settings.data_dir / "texts" / f"{document_id}.json"


def save(document_id: str, pages: list[Document]) -> None:
    path = _path(document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    content = [{"page": p.metadata.get("page"), "text": p.page_content} for p in pages]
    temp.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def load(document_id: str) -> list[tuple[int | None, str]] | None:
    """The (page number, text) pairs of a document, or None if they were never saved."""
    try:
        content = json.loads(_path(document_id).read_text(encoding="utf-8"))
        return [(item["page"], item["text"]) for item in content]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def delete(document_id: str) -> None:
    _path(document_id).unlink(missing_ok=True)
