"""The ingestion pipeline: file -> text -> chunks -> embeddings -> ChromaDB.

`process_document` runs in the background after an upload, and records its
progress in the registry so the frontend can show it.
"""

import logging

from config import settings
from services import app_settings, document_text, vector_store
from services.document_loader import load_document
from services.document_registry import registry
from services.embedding_service import embed_documents
from services.errors import DocumentProcessingError, GeminiServiceError, VectorStoreError
from services.text_splitter import INDEX_VERSION, split_documents

logger = logging.getLogger(__name__)

# Progress milestones (percent). Embedding is the slow part, so it gets the widest range.
LOADED, SPLIT, EMBED_START, EMBED_END = 10, 15, 15, 95


def process_document(document_id: str) -> None:
    record = registry.get(document_id)
    if record is None:
        return

    path = settings.upload_dir / record.stored_filename
    # When re-indexing, the old chunks stay usable until we start replacing them.
    old_index_intact = record.chunk_count > 0
    try:
        if not path.exists():
            raise DocumentProcessingError(
                "The saved file is missing. Delete this document and upload it again."
            )

        # Remember the chunk settings used, so Settings can tell when they have changed.
        chunk_settings = app_settings.get(record.owner_id)

        def report_reading(done: int, total: int) -> None:
            registry.update(document_id, progress=int(LOADED * done / total))

        loaded = load_document(path, record.file_type, report_reading)
        document_text.save(document_id, loaded.pages)
        registry.update(document_id, page_count=loaded.page_count, progress=LOADED)

        chunks = split_documents(
            loaded.pages, chunk_settings.chunk_size, chunk_settings.chunk_overlap
        )
        if not chunks:
            raise DocumentProcessingError("No readable text was found in this file.")
        registry.update(document_id, progress=SPLIT)

        def report(done: int, total: int) -> None:
            percent = EMBED_START + int((EMBED_END - EMBED_START) * done / total)
            registry.update(document_id, progress=percent)

        embeddings = embed_documents([chunk.page_content for chunk in chunks], report)

        # When re-indexing, drop the old chunks only now that the new ones are ready.
        old_index_intact = False
        vector_store.delete_document(document_id)
        vector_store.add_chunks(document_id, record.filename, chunks, embeddings)

        # The user may have deleted the document while it was processing.
        updated = registry.update(
            document_id,
            status="indexed",
            progress=100,
            chunk_count=len(chunks),
            error=loaded.warning,
            indexed_chunk_size=chunk_settings.chunk_size,
            indexed_chunk_overlap=chunk_settings.chunk_overlap,
            index_version=INDEX_VERSION,
            indexed_embedding_model=settings.active_embedding_model,
            indexed_embedding_dimensions=settings.active_embedding_dimensions,
        )
        if updated is None:
            vector_store.delete_document(document_id)
            document_text.delete(document_id)

    except (DocumentProcessingError, GeminiServiceError, VectorStoreError) as exc:
        _fail(document_id, str(exc), old_index_intact)
    except Exception:
        logger.exception("Unexpected error while processing document %s", document_id)
        _fail(document_id, "Something went wrong while processing this file.", old_index_intact)


def reindex_documents(document_ids: list[str]) -> None:
    """Process several documents one after another (used by the re-index button)."""
    for document_id in document_ids:
        process_document(document_id)


def recover_interrupted() -> None:
    """Clean up documents left in 'processing' by a crash or restart (runs at startup).

    A re-index that had not replaced the old chunks yet goes back to 'indexed'.
    Everything else is marked failed, without leaving searchable chunks behind.
    """
    for record in registry.list():
        if record.status != "processing":
            continue
        try:
            if record.chunk_count and vector_store.count_chunks(record.id) == record.chunk_count:
                _keep_old_index(record.id, "It was interrupted by a restart.")
            else:
                vector_store.delete_document(record.id)
        except Exception:  # a vector database problem should not stop the app from starting
            logger.exception("Could not check the chunks of %s", record.id)
    registry.fail_stale_processing()


def _keep_old_index(document_id: str, reason: str) -> None:
    registry.update(
        document_id,
        status="indexed",
        progress=100,
        error=f"Re-indexing failed, so the previous index is still in use. {reason}",
    )


def _fail(document_id: str, message: str, old_index_intact: bool = False) -> None:
    """Record a failure. Keeps a working old index; otherwise removes partial chunks."""
    if old_index_intact:
        _keep_old_index(document_id, message)
        return
    try:
        vector_store.delete_document(document_id)
    except VectorStoreError:
        logger.exception("Could not clean up chunks for %s", document_id)
    registry.update(document_id, status="failed", progress=0, chunk_count=0, error=message)
