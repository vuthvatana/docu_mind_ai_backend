"""One shared Gemini client, plus retry and friendly error handling.

Both embedding and answer generation go through `call_with_retry`, so rate
limits and temporary outages are handled the same way everywhere.
"""

import logging
import re
import time
from collections.abc import Callable
from typing import TypeVar

from google import genai
from google.genai import errors, types

from config import settings
from services.errors import ChatStopped, GeminiServiceError

logger = logging.getLogger(__name__)

T = TypeVar("T")

BASE_DELAY_SECONDS = 2.0
# Rate limits are counted per minute, so background work waits long enough for a reset.
RATE_LIMIT_DELAY_SECONDS = 15.0
MAX_RATE_LIMIT_DELAY_SECONDS = 60.0
# Small helper calls made while the user waits (rewriting, embedding a question).
QUICK_TIMEOUT_SECONDS = 15

_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if not settings.gemini_configured:
        raise GeminiServiceError(
            "The Gemini API key is not configured. Add GEMINI_API_KEY to backend/.env "
            "and restart the backend.",
            status_code=503,
        )
    if _client is None:
        # Without a timeout, a hung connection would block its thread forever.
        _client = genai.Client(
            api_key=settings.gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=settings.gemini_timeout_seconds * 1000),
        )
    return _client


def quick_http_options() -> types.HttpOptions:
    """A shorter timeout for helper calls, so a chat reply is not held up by them."""
    seconds = min(QUICK_TIMEOUT_SECONDS, settings.gemini_timeout_seconds)
    return types.HttpOptions(timeout=seconds * 1000)


def _error_details(exc: errors.APIError) -> list[dict]:
    """The structured `details` list of a Gemini error, or [] if there is none."""
    body = exc.details
    error = body.get("error", body) if isinstance(body, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    return [d for d in details if isinstance(d, dict)] if isinstance(details, list) else []


def _is_daily_quota(exc: errors.APIError) -> bool:
    """True if the quota that ran out only resets the next day, so waiting is pointless."""
    return exc.code == 429 and any(
        "PerDay" in str(violation.get("quotaId", ""))
        for detail in _error_details(exc)
        for violation in detail.get("violations") or []
        if isinstance(violation, dict)
    )


def _suggested_delay(exc: errors.APIError) -> float:
    """The wait Gemini asks for (such as "37s"), or 0 if it does not say."""
    for detail in _error_details(exc):
        match = re.fullmatch(r"(\d+(?:\.\d+)?)s", str(detail.get("retryDelay", "")))
        if match:
            return float(match.group(1))
    return 0.0


def _is_retryable(exc: errors.APIError) -> bool:
    if exc.code == 429:
        return not _is_daily_quota(exc)
    return exc.code is not None and exc.code >= 500


def _retry_delay(exc: Exception, attempt: int, patient: bool) -> float:
    backoff = 2 ** (attempt - 1)
    if patient and isinstance(exc, errors.APIError) and exc.code == 429:
        wanted = max(RATE_LIMIT_DELAY_SECONDS * backoff, _suggested_delay(exc) + 1)
        return min(wanted, MAX_RATE_LIMIT_DELAY_SECONDS)
    return BASE_DELAY_SECONDS * backoff


def _is_timeout(exc: Exception) -> bool:
    # The SDK may use httpx or its fork httpx2, whose timeout classes are unrelated.
    return isinstance(exc, TimeoutError) or any(
        cls.__name__ == "TimeoutException" for cls in type(exc).__mro__
    )


def friendly_error(
    exc: errors.APIError, error_cls: type[GeminiServiceError], action: str
) -> GeminiServiceError:
    code = exc.code
    message = str(getattr(exc, "message", "") or "")
    if code in (401, 403) or (code == 400 and "api key" in message.lower()):
        return error_cls(
            "Gemini rejected the API key. Check GEMINI_API_KEY in backend/.env and restart.",
            status_code=503,
        )
    if _is_daily_quota(exc):
        return error_cls(
            "The daily Gemini quota is used up. Try again tomorrow, or use a key with a "
            "higher quota.",
            status_code=429,
        )
    if code == 429:
        return error_cls(
            "The Gemini rate limit or quota was reached. Wait a minute and try again.",
            status_code=429,
        )
    if code is not None and code >= 500:
        return error_cls(
            "The Gemini service is temporarily unavailable. Try again shortly.", status_code=503
        )
    return error_cls(
        f"Gemini could not {action}: {message or 'unknown error'}", status_code=502
    )


def call_with_retry(
    fn: Callable[[], T],
    error_cls: type[GeminiServiceError],
    action: str,
    max_attempts: int = 4,
    patient: bool = False,
) -> T:
    """Run `fn`, retrying rate limits, outages and network problems with backoff.

    `patient` is for background work: it waits out per-minute rate limits and retries
    timeouts. Without it (a user is waiting for a reply) waits are short, and a request
    that timed out is not repeated.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except errors.APIError as exc:
            if _is_retryable(exc) and attempt < max_attempts:
                delay = _retry_delay(exc, attempt, patient)
                logger.warning("Gemini error %s, retrying in %.0fs", exc.code, delay)
                time.sleep(delay)
                continue
            raise friendly_error(exc, error_cls, action) from exc
        except (GeminiServiceError, ChatStopped):
            raise
        except Exception as exc:  # network problems, timeouts, ...
            timed_out = _is_timeout(exc)
            if attempt < max_attempts and (patient or not timed_out):
                time.sleep(_retry_delay(exc, attempt, patient))
                continue
            logger.exception("Gemini request failed")
            if timed_out:
                raise error_cls(
                    "Gemini took too long to respond. Please try again.", status_code=504
                ) from exc
            raise error_cls(
                "Could not reach the Gemini API. Check your internet connection and try again.",
                status_code=503,
            ) from exc
    raise AssertionError("unreachable")  # the loop always returns or raises
