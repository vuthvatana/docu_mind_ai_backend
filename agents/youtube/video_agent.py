"""Lets Gemini watch YouTube videos and answer a message from them.

Gemini can open public YouTube videos by their address. A local Ollama model cannot, so with
LLM_PROVIDER=ollama this is only used when YOUTUBE_WITH_GEMINI is on.
"""

import logging
from collections.abc import Callable

from google.genai import types

from config import settings
from services import continuation
from services.errors import GeminiServiceError, GenerationError
from services.gemini_client import call_with_retry, get_client

logger = logging.getLogger(__name__)

DEFAULT_REQUEST = "What is this video about? Summarize it."  # for a message with only a link
TIMEOUT_SECONDS = 150  # watching a video takes longer than reading a page
DETAILS_ONLY_NOTE = (
    "\n\n*I could not watch the video, so this is based only on its title, channel and description.*"
)


def watch(
    prompt: str,
    videos: list[str],
    system: str,
    on_text: Callable[[str | None], None] | None = None,
    prefix: str | None = None,
) -> str:
    """Answer the prompt from the videos. With `prefix`, a stopped answer, only what comes
    after it is returned. Returns "" if Gemini cannot watch them (too long,
    not public, ...), so the caller can answer from their details instead."""
    parts = [types.Part(file_data=types.FileData(file_uri=url)) for url in videos]
    parts.append(types.Part(text=prompt))
    request = {
        "model": settings.web_agent_model,
        "contents": (
            continuation.gemini_contents(parts, prefix)
            if prefix
            else types.Content(role="user", parts=parts)
        ),
        "config": types.GenerateContentConfig(
            system_instruction=system,
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_LOW,  # fewer tokens
            http_options=types.HttpOptions(timeout=TIMEOUT_SECONDS * 1000),
        ),
    }

    def ask() -> str:
        models = get_client().models
        if on_text is None:
            return models.generate_content(**request).text or ""
        pieces: list[str] = []
        for part in models.generate_content_stream(**request):
            if part.text:
                pieces.append(part.text)
                on_text(part.text)
        return "".join(pieces)

    try:
        return call_with_retry(ask, GenerationError, "watch the video", max_attempts=1).rstrip()
    except GeminiServiceError as exc:
        logger.info("Gemini could not watch the video, using its details instead: %s", exc)
        if on_text:
            on_text(None)  # clear what was written before it failed
        return ""
