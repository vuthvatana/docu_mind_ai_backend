"""Find the document chunks most relevant to a question."""

from config import on_backup, settings
from services import app_settings, keyword_search, reranker, vector_store
from services.document_registry import SHARED, registry
from services.embedding_service import embed_query
from services.errors import NoDocumentsError
from services.vector_store import RetrievedChunk

BACKUP_PASSAGES = 8  # at least: words alone find less, and Gemini reads more than a local model
CANDIDATES = 20  # taken from each search before they are combined
RANK_OFFSET = 60  # the usual constant for reciprocal rank fusion


def retrieve(
    question: str,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    owner_id: str = "local",
) -> list[RetrievedChunk]:
    """Return the best chunks for a question, using its meaning and its exact words.
    With RERANK, the model then picks from the best candidates those that answer it.

    `top_k` defaults to the value saved in Settings. `document_ids` limits the
    search to those documents. Only documents of `owner_id` and shared ones that the
    registry lists as usable are searched, so leftover chunks of failed or unknown documents are never used.
    """
    indexed = [r for r in registry.readable(owner_id) if r.status != "failed" and r.chunk_count > 0]
    if document_ids:
        indexed = [r for r in indexed if r.id in document_ids]
    if not indexed:
        return []
    searchable = [r.id for r in indexed if r.searchable_now]
    if not searchable and all(r.owner_id == SHARED for r in indexed):
        raise NoDocumentsError(
            "The shared documents cannot be searched now. Ask the admin to re-index them."
        )
    if not searchable:
        raise NoDocumentsError(
            "Your documents were indexed with a different embedding model, so they cannot be "
            "searched now. Open Settings and re-index them."
        )

    limit = top_k or app_settings.get(owner_id).top_k
    # With reranking, more passages are kept for the model to choose from.
    pool = max(settings.rerank_candidates, limit) if settings.rerank else limit
    if on_backup.get():
        return _without_vectors(question, searchable, limit)
    question_vector = embed_query(question)
    if not settings.hybrid_search:
        found = vector_store.query(question_vector, pool, document_ids=searchable)
        return _rerank(question, found, limit)

    candidates = max(CANDIDATES, pool)
    by_meaning = vector_store.query(question_vector, candidates, document_ids=searchable)
    by_words = keyword_search.search(question, searchable, candidates)
    best = _rerank(question, combine(by_meaning, by_words)[:pool], limit)
    return vector_store.with_scores(best, question_vector)


def _without_vectors(question: str, document_ids: list[str], limit: int) -> list[RetrievedChunk]:
    """While Ollama is away, its index cannot be searched by meaning, only by words."""
    limit = max(limit, BACKUP_PASSAGES)
    found = keyword_search.search(question, document_ids, max(CANDIDATES, limit))
    if found:
        return _rerank(question, found, limit)
    # No word in common, such as "what is this about?": use how the documents begin.
    each = max(1, limit // len(document_ids))
    return [c for i in document_ids[:limit] for c in vector_store.get_chunks(i)[:each]]


def _rerank(question: str, chunks: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
    if not settings.rerank:
        return chunks[:limit]
    return reranker.rerank(question, chunks, limit)


def combine(*rankings: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Merge rankings: a chunk that is high in several of them comes first.

    Only the positions count, because similarity and BM25 scores cannot be compared.
    """
    points: dict[tuple[str, int], float] = {}
    chunks: dict[tuple[str, int], RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = (chunk.document_id, chunk.chunk_index)
            points[key] = points.get(key, 0.0) + 1 / (RANK_OFFSET + rank)
            chunks.setdefault(key, chunk)
    return [chunks[key] for key in sorted(points, key=points.__getitem__, reverse=True)]
