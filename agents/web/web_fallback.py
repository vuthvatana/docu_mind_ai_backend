"""The hand-off from the documents to the web agent.

Runs the agent on a question the documents could not answer, and turns its reply into an
answer plus the pages it cites. Problems with the model or the search are returned as an
error message, never raised: a web failure must not turn a normal refusal into an error.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from agents.tools.web_search import WebSearchError
from agents.web.web_agent import WebSource, answer_from_web
from services.errors import GeminiServiceError
from services.reply_parsing import cited_numbers, parse_reply

logger = logging.getLogger(__name__)


@dataclass
class WebFallback:
    answer: str | None  # None: the web had no answer either
    sources: list[WebSource] = field(default_factory=list)  # only the pages the answer cites
    error: str | None = None  # the agent or the search failed
    found: list[WebSource] = field(default_factory=list)  # every page the search turned up


def try_web(
    question: str,
    on_status: Callable[[str], None] | None = None,
    must_search: bool = False,
) -> WebFallback:
    """Ask the web agent. `on_status` is told what it is doing, in words for the user.
    `must_search`: the user asked for a web search, so the agent may not skip it."""
    kwargs: dict = {}
    if on_status:
        kwargs["on_status"] = on_status
    if must_search:
        kwargs["must_search"] = True
    try:
        reply, found = answer_from_web(question, **kwargs)
    except (GeminiServiceError, WebSearchError) as exc:
        logger.warning("The web agent failed: %s", exc)
        return WebFallback(None, error=str(exc))

    answer = parse_reply(_links_to_citations(reply, found))
    if answer is None:
        return WebFallback(None, found=found)
    cited = cited_numbers(answer, len(found))
    return WebFallback(answer, [source for source in found if source.index in cited], found=found)


_MARKDOWN_LINK = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
_BARE_URL = re.compile(r"<?(https?://[^\s<>()\]]+)>?")


def _links_to_citations(reply: str, found: list[WebSource]) -> str:
    """Small models often paste links instead of citing [n]. A link to a page the agent
    found becomes its [n]; links to anything else are left alone (and get no source)."""
    numbers = {source.url.rstrip("/"): source.index for source in found}

    def markdown(match: re.Match) -> str:
        number = numbers.get(match.group(2).rstrip("/"))
        return f"{match.group(1)} [{number}]" if number else match.group(0)

    def bare(match: re.Match) -> str:
        number = numbers.get(match.group(1).rstrip("/.,;"))
        return f"[{number}]" if number else match.group(0)

    return _BARE_URL.sub(bare, _MARKDOWN_LINK.sub(markdown, reply))
