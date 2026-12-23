"""Exceptions whose messages are safe to show to the user."""


class DocumentProcessingError(Exception):
    """The file could not be read or contains no usable text."""


class GeminiServiceError(Exception):
    """A Gemini API call failed. `status_code` is the HTTP status the API should return."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class EmbeddingError(GeminiServiceError):
    """Gemini could not create embeddings (bad key, quota, outage, ...)."""


class GenerationError(GeminiServiceError):
    """Gemini could not generate an answer."""


class VectorStoreError(Exception):
    """ChromaDB could not store, search or remove data."""


class NoDocumentsError(Exception):
    """A question was asked but no document has been indexed yet."""


class ChatStopped(Exception):
    """The user pressed Stop. Deliberately not a GeminiServiceError: nothing on the way may
    turn it into an error message or retry the request."""
