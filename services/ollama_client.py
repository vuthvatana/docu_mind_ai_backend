"""Calls to a local Ollama server (LLM_PROVIDER=ollama), with retry and friendly errors.

Uses Ollama's own HTTP API: /api/chat for text, JSON, images and tool calls, and
/api/embed for embeddings. Errors are raised as the same GeminiServiceError subclasses
the Gemini code uses, so routes handle both providers the same way.
"""

import json
import logging
import time
from collections.abc import Callable

import httpx

from config import settings
from services.errors import GeminiServiceError

logger = logging.getLogger(__name__)

RETRY_DELAY_SECONDS = 2.0


def text_limit() -> int:
    """How many characters of document text fit in the model's context, with room to reply."""
    return max(4_000, int(settings.ollama_context_tokens * 2) - 2_000)


def _url(path: str) -> str:
    return settings.ollama_url.rstrip("/") + path


def _proxy() -> str | None:
    """The proxy that reaches an Ollama on another computer (see start.sh), if there is one."""
    return settings.ollama_proxy.strip() or None


def version() -> str:
    """The version of Ollama. Raises httpx.HTTPError if it cannot be reached."""
    reply = httpx.get(_url("/api/version"), timeout=4, proxy=_proxy()).raise_for_status()
    return str(reply.json().get("version", ""))


def installed_models() -> set[str]:
    reply = httpx.get(_url("/api/tags"), timeout=4, proxy=_proxy()).raise_for_status()
    return {str(model.get("name", "")) for model in reply.json().get("models") or []}


def _model_missing(response: httpx.Response) -> str | None:
    """The model name, if Ollama says it has not been downloaded."""
    if response.status_code != 404:
        return None
    try:
        message = str(response.json().get("error", ""))
    except ValueError:
        message = response.text
    return message if "not found" in message.lower() else None


def _post(
    path: str,
    body: dict,
    error_cls: type[GeminiServiceError],
    action: str,
    timeout: float | None,
    max_attempts: int,
    on_line: Callable[[dict], None] | None = None,
    retry_timeouts: bool = False,
) -> dict:
    """POST to Ollama. With `on_line`, the reply is streamed and each JSON line passed on;
    the last line is returned. `retry_timeouts` is for short requests that may be repeated."""
    seconds = timeout or settings.ollama_timeout_seconds
    for attempt in range(1, max_attempts + 1):
        try:
            with httpx.Client(timeout=httpx.Timeout(seconds, connect=5), proxy=_proxy()) as client:
                with client.stream("POST", _url(path), json=body) as response:
                    if response.status_code >= 400:
                        response.read()
                        missing = _model_missing(response)
                        if missing:
                            raise error_cls(
                                f"Ollama does not have this model ({missing}). Run "
                                f"`ollama pull {body.get('model')}` and try again.",
                                status_code=503,
                            )
                        if response.status_code >= 500 and attempt < max_attempts:
                            logger.warning("Ollama error %s, retrying", response.status_code)
                            time.sleep(RETRY_DELAY_SECONDS * attempt)
                            continue
                        raise error_cls(
                            f"Ollama could not {action}: {response.text[:300]}", status_code=502
                        )
                    if on_line is None:
                        response.read()
                        return response.json()
                    last: dict = {}
                    for line in response.iter_lines():
                        if line.strip():
                            last = json.loads(line)
                            if last.get("error"):
                                raise error_cls(f"Ollama could not {action}: {last['error']}")
                            on_line(last)
                    return last
        except GeminiServiceError:
            raise
        except httpx.ConnectError as exc:
            raise error_cls(
                f"Could not reach Ollama at {settings.ollama_url}. Start Ollama (run "
                "`ollama serve` or open the Ollama app) and try again.",
                status_code=503,
            ) from exc
        except httpx.TimeoutException as exc:
            if retry_timeouts and attempt < max_attempts:
                logger.warning("Ollama did not reply in %s seconds, retrying", seconds)
                continue
            raise error_cls(
                "The local model took too long to respond. Try again, or raise "
                "OLLAMA_TIMEOUT_SECONDS in backend/.env.",
                status_code=504,
            ) from exc
        except (httpx.HTTPError, ValueError) as exc:
            if attempt < max_attempts:
                time.sleep(RETRY_DELAY_SECONDS * attempt)
                continue
            logger.exception("Ollama request failed")
            raise error_cls(f"Ollama could not {action}.", status_code=502) from exc
    raise AssertionError("unreachable")


_thinking_models: dict[str, bool] = {}


def _can_think(model: str) -> bool:
    """Whether the model supports `think` (Ollama rejects it for the others). Asked once."""
    if model not in _thinking_models:
        try:
            reply = httpx.post(_url("/api/show"), json={"model": model}, timeout=10, proxy=_proxy())
            _thinking_models[model] = "thinking" in (reply.json().get("capabilities") or [])
        except (httpx.HTTPError, ValueError):
            return False  # do not remember: Ollama may simply not be running yet
    return _thinking_models[model]


def chat(
    messages: list[dict],
    error_cls: type[GeminiServiceError],
    action: str,
    *,
    model: str | None = None,
    json_schema: dict | None = None,
    tools: list[dict] | None = None,
    on_text: Callable[[str], None] | None = None,
    timeout: float | None = None,
    max_attempts: int = 2,
) -> dict:
    """Send a conversation to the model and return its reply message
    ({"role", "content", "tool_calls"?}). With `on_text`, the text is streamed."""
    body: dict = {
        "model": model or settings.ollama_model,
        "messages": messages,
        "stream": on_text is not None,
        "keep_alive": settings.ollama_keep_alive,
        "options": {"num_ctx": settings.ollama_context_tokens},
    }
    if _can_think(body["model"]):
        body["think"] = settings.ollama_think
    if json_schema is not None:
        body["format"] = json_schema
        body["options"]["temperature"] = 0
    if tools:
        body["tools"] = tools

    if on_text is None:
        reply = _post("/api/chat", body, error_cls, action, timeout, max_attempts)
        return reply.get("message") or {}

    pieces: list[str] = []

    def take(line: dict) -> None:
        text = (line.get("message") or {}).get("content") or ""
        if text:
            pieces.append(text)
            on_text(text)

    # A stream that failed halfway is not repeated: the user has already seen part of it.
    _post("/api/chat", body, error_cls, action, timeout, 1, on_line=take)
    return {"role": "assistant", "content": "".join(pieces)}


def ask(
    system: str,
    prompt: str,
    error_cls: type[GeminiServiceError],
    action: str,
    prefix: str | None = None,
    **kwargs: object,
) -> str:
    """One question with a system instruction; returns the reply text.

    With `prefix`, the reply is taken to start with that text and only what follows it is
    returned (used to continue a stopped answer)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    if prefix:
        messages.append({"role": "assistant", "content": prefix})
    return str(chat(messages, error_cls, action, **kwargs).get("content") or "")


def embed(texts: list[str], error_cls: type[GeminiServiceError], timeout: float | None = None) -> list[list[float]]:
    body = {
        "model": settings.ollama_embedding_model,
        "input": texts,
        "keep_alive": settings.ollama_keep_alive,
    }
    # With a time limit, a user is waiting. The reply can get lost on the way from another
    # computer; by then the model is loaded, so asking again is quick.
    reply = _post(
        "/api/embed", body, error_cls, "create embeddings", timeout, 3,
        retry_timeouts=timeout is not None,
    )
    return [list(vector) for vector in reply.get("embeddings") or []]
