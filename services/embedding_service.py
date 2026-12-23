"""Turn text into vectors with the Gemini embedding model."""

import math
import time
from collections.abc import Callable

from google.genai import types

from config import settings
from services import ollama_client
from services.errors import EmbeddingError
from services.gemini_client import call_with_retry, get_client, quick_http_options

DOCUMENT_ATTEMPTS = 6  # indexing runs in the background, so it can wait out rate limits
QUERY_TIMEOUT_SECONDS = 30  # per attempt, for the question of a waiting user (Ollama)
FULL_DIMENSIONS = 3072  # the model's native size; smaller sizes must be normalized


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else vector


def _embed_batch(texts: list[str], task_type: str, background: bool) -> list[list[float]]:
    """Embed one batch, retrying temporary failures (rate limits, outages).

    `background` work waits longer for a rate limit to reset than a user's question does.
    """
    if settings.embeds_with_ollama:
        vectors = ollama_client.embed(texts, EmbeddingError, timeout=None if background else QUERY_TIMEOUT_SECONDS)
        if len(vectors) != len(texts) or any(not vector for vector in vectors):
            raise EmbeddingError("Ollama returned an unexpected number of embeddings.")
        return [_normalize(vector) for vector in vectors]

    client = get_client()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=settings.embedding_dimensions,
        http_options=None if background else quick_http_options(),
    )

    response = call_with_retry(
        lambda: client.models.embed_content(
            model=settings.embedding_model,
            contents=texts,
            config=config,
        ),
        EmbeddingError,
        "create embeddings",
        max_attempts=DOCUMENT_ATTEMPTS if background else 4,
        patient=background,
    )

    vectors = [list(item.values or []) for item in (response.embeddings or [])]
    if len(vectors) != len(texts) or any(not vector for vector in vectors):
        raise EmbeddingError("Gemini returned an unexpected number of embeddings.")

    if settings.embedding_dimensions != FULL_DIMENSIONS:
        vectors = [_normalize(vector) for vector in vectors]
    return vectors


def embed_documents(
    texts: list[str],
    on_progress: Callable[[int, int], None] | None = None,
) -> list[list[float]]:
    """Embed document chunks. `on_progress(done, total)` is called after each batch."""
    vectors: list[list[float]] = []
    size = settings.embedding_batch_size
    for start in range(0, len(texts), size):
        if start and settings.embedding_batch_delay and not settings.embeds_with_ollama:
            time.sleep(settings.embedding_batch_delay)  # spread the load over the minute
        vectors.extend(
            _embed_batch(texts[start : start + size], "RETRIEVAL_DOCUMENT", background=True)
        )
        if on_progress:
            on_progress(len(vectors), len(texts))
    return vectors


def embed_query(text: str) -> list[float]:
    """Embed a user question for retrieval."""
    return _embed_batch([text], "RETRIEVAL_QUERY", background=False)[0]
