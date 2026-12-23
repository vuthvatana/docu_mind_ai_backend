"""Reading a model's reply: the NOT_FOUND refusal token and [n] citations.

Used both for answers from the documents and for answers from the web agent.
"""

import re

from services.gemini_service import NOT_FOUND_TOKEN

# Matches [1], [2][3] and [1, 2] style citations.
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


# The whole reply is "not found", in any spelling or markdown.
_ONLY_NOT_FOUND = re.compile(r"[\W_]*not[\s_]*found[\W_]*", re.IGNORECASE)
# The exact token as its own opening sentence ("NOT_FOUND. The excerpts ...").
_LEADING_TOKEN = re.compile(rf"\W*{NOT_FOUND_TOKEN}[*`\"']*[ \t]*(?:[.:!,;\n-]|\u2013|\u2014)")
# The exact token first, with the explanation following directly ("NOT_FOUND The excerpts ...").
_STARTS_WITH_TOKEN = re.compile(rf"\W*{NOT_FOUND_TOKEN}\b")
# The exact token as its own closing sentence ("... do not cover this. NOT_FOUND").
_TRAILING_TOKEN = re.compile(rf"(?:(?<=[.!?:\])])\s+|\n\s*)[*`\"'(]*{NOT_FOUND_TOKEN}[*`\"').!]*\s*$")


def parse_reply(reply: str) -> str | None:
    """Return the answer text, or None if the model said the answer is not in the excerpts.

    Only the NOT_FOUND token standing on its own counts. Ordinary sentences such as
    "Not found in the 2023 report, but ..." are real answers. A reply that merely starts
    with the token ("NOT_FOUND is the status for ... [1]") is an answer only if it cites
    an excerpt.
    """
    if _ONLY_NOT_FOUND.fullmatch(reply) or _LEADING_TOKEN.match(reply):
        return None
    if _STARTS_WITH_TOKEN.match(reply) and not CITATION.search(reply):
        return None
    reply = plain_citations(reply)
    trailing = _TRAILING_TOKEN.search(reply)
    if trailing:
        answer = reply[: trailing.start()].strip()
        # A cited partial answer is still useful; without citations it is a refusal.
        return answer if CITATION.search(answer) else None
    return reply


def plain_citations(answer: str) -> str:
    """Write citations in ordinary digits: a Khmer answer may cite [១] instead of [1]."""
    return CITATION.sub(lambda m: re.sub(r"\d", lambda d: str(int(d.group())), m.group()), answer)


def cited_numbers(answer: str, limit: int) -> set[int]:
    numbers: set[int] = set()
    for group in CITATION.findall(answer):
        for part in group.split(","):
            number = int(part)
            if 1 <= number <= limit:
                numbers.add(number)
    return numbers


# Text at the end that is, or may still become, the NOT_FOUND token.
