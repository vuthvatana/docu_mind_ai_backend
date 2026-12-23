"""Continuing an answer that the user stopped.

Ollama is given the stopped text as the start of the model's own reply ("prefill"), so it
carries on mid-sentence. Gemini does not reliably accept a conversation that ends with its
own turn, so it gets the text as its earlier turn plus CONTINUE_INSTRUCTION, and `join`
repairs the seam.
"""

import re

from google.genai import types

CONTINUE_INSTRUCTION = (
    "Your answer above was cut off. Continue it exactly where it stopped, as if you had never "
    "been interrupted. Do not repeat anything you already wrote and do not comment on the "
    "interruption. Start with exactly what comes next, including a space or line break if needed."
)

_STARTS_BLOCK = re.compile(r"(?:\d+[.)]|[-*+]|#{1,6}|>|\|)\s")


def gemini_contents(parts: list[types.Part], prefix: str) -> list[types.Content]:
    """A request (`parts`) whose answer was stopped at `prefix`, asking Gemini to go on."""
    return [
        types.Content(role="user", parts=parts),
        types.Content(role="model", parts=[types.Part(text=prefix)]),
        types.Content(role="user", parts=[types.Part(text=CONTINUE_INSTRUCTION)]),
    ]


def join(prefix: str, continuation: str) -> str:
    """The stopped text plus what was written after it, with a sensible seam."""
    if not continuation:
        return prefix
    if not prefix or prefix[-1].isspace() or continuation[0].isspace():
        return prefix + continuation
    if continuation[0] in ".,;:!?)]}'\"”’…":
        return prefix + continuation
    # A new list item, heading, quote or table row goes on its own line.
    if _STARTS_BLOCK.match(continuation):
        return prefix + "\n" + continuation
    return prefix + " " + continuation
