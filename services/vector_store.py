"""ChromaDB storage for document chunks.

We compute embeddings ourselves (with Gemini or Ollama) and hand them to Chroma, so the
collection is created without an embedding function.
"""

import math
import threading
from collections import Counter
from dataclasses import dataclass, replace

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document

from config import settings
from services.errors import VectorStoreError

COLLECTION_NAME = "documents"
ADD_BATCH_SIZE = 500

_lock = threading.Lock()
_client: chromadb.ClientAPI | None = None
# Goes up whenever the chunks of a document change, so caches know when to reload.
_revisions: Counter[str] = Counter()


def _collection_name() -> str:
    """Vectors from different embedding models cannot be mixed, so each has its own collection.
    Gemini keeps the original name, so existing indexes stay valid."""
    if not settings.embeds_with_ollama:
        return COLLECTION_NAME
    slug = "".join(c if c.isalnum() else "_" for c in settings.ollama_embedding_model)
    return f"{COLLECTION_NAME}_ollama_{slug}"[:63]


def revision(document_id: str) -> int:
    return _revisions[document_id]


def _get_collection() -> chromadb.Collection:
    global _client
    with _lock:
        if _client is None:
            settings.ensure_directories()
            _client = chromadb.PersistentClient(
                path=str(settings.chroma_dir),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        # Cosine distance is the standard choice for text embeddings.
        return _client.get_or_create_collection(
            name=_collection_name(),
            metadata={"hnsw:space": "cosine"},
        )


def _all_collections() -> list[chromadb.Collection]:
    """Those of every embedding model, also the ones not in use now."""
    _get_collection()  # opens the database
    return [c for c in _client.list_collections() if c.name.startswith(COLLECTION_NAME)]


def add_chunks(
    document_id: str,
    filename: str,
    chunks: list[Document],
    embeddings: list[list[float]],
) -> None:
    """Store chunks and their vectors. Page 0 means "no page" (TXT files)."""
    if len(chunks) != len(embeddings):
        raise VectorStoreError("Chunk and embedding counts do not match.")

    try:
        collection = _get_collection()
        for start in range(0, len(chunks), ADD_BATCH_SIZE):
            batch = chunks[start : start + ADD_BATCH_SIZE]
            collection.add(
                ids=[f"{document_id}:{chunk.metadata['chunk_index']}" for chunk in batch],
                embeddings=embeddings[start : start + ADD_BATCH_SIZE],
                documents=[chunk.page_content for chunk in batch],
                metadatas=[
                    {
                        "document_id": document_id,
                        "filename": filename,
                        "page": int(chunk.metadata.get("page") or 0),
                        "chunk_index": int(chunk.metadata["chunk_index"]),
                    }
                    for chunk in batch
                ],
            )
    except Exception as exc:
        raise VectorStoreError(
            "The vector database rejected the data. If you changed EMBEDDING_DIMENSIONS, "
            "delete backend/data and re-upload your documents."
        ) from exc
    finally:
        _revisions[document_id] += 1


@dataclass
class RetrievedChunk:
    """One search hit: a chunk of a document and how similar it is to the question."""

    document_id: str
    filename: str
    page: int | None  # None for files without pages
    chunk_index: int
    text: str
    score: float  # cosine similarity, 0 (unrelated) to 1 (identical meaning)


def query(
    embedding: list[float], top_k: int, document_ids: list[str] | None = None
) -> list[RetrievedChunk]:
    """Return the `top_k` chunks closest to the question, best first.

    With `document_ids`, only chunks of those documents are searched.
    """
    where = None
    if document_ids:
        where = (
            {"document_id": document_ids[0]}
            if len(document_ids) == 1
            else {"document_id": {"$in": document_ids}}
        )
    try:
        collection = _get_collection()
        available = collection.count()
        if available == 0:
            return []
        result = collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, available),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise VectorStoreError(
            "The vector database could not be searched. If you changed "
            "EMBEDDING_DIMENSIONS, delete backend/data and re-upload your documents."
        ) from exc

    hits: list[RetrievedChunk] = []
    texts = (result["documents"] or [[]])[0]
    metadatas = (result["metadatas"] or [[]])[0]
    distances = (result["distances"] or [[]])[0]
    for text, meta, distance in zip(texts, metadatas, distances):
        hits.append(_to_chunk(meta, text, max(0.0, min(1.0, 1.0 - float(distance)))))
    return hits


def _to_chunk(meta: dict, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=str(meta["document_id"]),
        filename=str(meta["filename"]),
        page=int(meta["page"]) or None,  # stored as 0 when there are no pages
        chunk_index=int(meta["chunk_index"]),
        text=text,
        score=score,
    )


def get_chunks(document_id: str) -> list[RetrievedChunk]:
    """Every chunk of a document in reading order (without a score)."""
    try:
        found = _get_collection().get(
            where={"document_id": document_id}, include=["documents", "metadatas"]
        )
    except Exception as exc:
        raise VectorStoreError("The vector database could not be read.") from exc
    chunks = [_to_chunk(m, t, 0.0) for m, t in zip(found["metadatas"], found["documents"])]
    return sorted(chunks, key=lambda chunk: chunk.chunk_index)


def with_scores(chunks: list[RetrievedChunk], embedding: list[float]) -> list[RetrievedChunk]:
    """Fill in the similarity of chunks that keyword search found."""
    ids = [f"{c.document_id}:{c.chunk_index}" for c in chunks if c.score == 0.0]
    if not ids:
        return chunks
    try:
        found = _get_collection().get(ids=ids, include=["embeddings"])
    except Exception as exc:
        raise VectorStoreError("The vector database could not be read.") from exc
    vectors = dict(zip(found["ids"], found["embeddings"]))
    result = []
    for chunk in chunks:
        vector = vectors.get(f"{chunk.document_id}:{chunk.chunk_index}")
        if vector is not None:
            dot = sum(float(a) * b for a, b in zip(vector, embedding))
            size = math.hypot(*map(float, vector)) * math.hypot(*embedding)
            chunk = replace(chunk, score=max(0.0, min(1.0, dot / size if size else 0.0)))
        result.append(chunk)
    return result


def delete_document(document_id: str) -> None:
    """Remove every chunk that belongs to a document, whichever model it was indexed with."""
    try:
        for collection in _all_collections():
            collection.delete(where={"document_id": document_id})
    except Exception as exc:
        raise VectorStoreError("Could not remove the document from the vector database.") from exc
    finally:
        _revisions[document_id] += 1


def reset() -> None:
    """Drop the whole collection. Needed when the vector size changes, which Chroma fixes
    the first time a vector is stored."""
    try:
        _get_collection()  # make sure there is something to delete
        _client.delete_collection(_collection_name())
    except Exception as exc:
        raise VectorStoreError("Could not reset the vector database.") from exc


def count_chunks(document_id: str | None = None) -> int:
    if document_id is None:
        return _get_collection().count()
    return sum(
        len(collection.get(where={"document_id": document_id}, include=[])["ids"])
        for collection in _all_collections()
    )
