"""Gemini as a judge for context relevance and answer faithfulness.

These two metrics are about meaning, so simple string matching cannot score them.
A second Gemini call grades the output. The judge is itself a model and can make
mistakes: treat small differences between runs as noise.
"""

import json
import re

from google.genai import types

from config import settings
from services.errors import GenerationError
from services.gemini_client import call_with_retry, get_client

CONTEXT_INSTRUCTION = """You grade search results for a question-answering system.
You receive a question and numbered excerpts. For each excerpt decide whether it
contains information that helps answer the question, even partially. Excerpts that are
only on a similar topic but do not help answer it are NOT relevant.
Reply with JSON only, in exactly this shape:
{"excerpts": [{"index": 1, "relevant": true}, {"index": 2, "relevant": false}]}
Include every excerpt number."""

FAITHFULNESS_INSTRUCTION = """You check whether an answer is grounded in the excerpts it was given.
Split the answer into its separate factual claims. For each claim decide whether the
excerpts directly support it. A claim that needs outside knowledge, or that adds details
the excerpts do not state, is NOT supported. Ignore citation markers such as [1], greetings,
and statements about what is missing from the excerpts.
Reply with JSON only, in exactly this shape:
{"claims": [{"claim": "short restatement", "supported": true}]}
If the answer contains no factual claims, reply {"claims": []}."""


class JudgeError(Exception):
    """The judge reply could not be used."""


def _ask(system_instruction: str, prompt: str, model: str | None) -> dict:
    client = get_client()
    config = types.GenerateContentConfig(
        system_instruction=system_instruction, response_mime_type="application/json"
    )
    response = call_with_retry(
        lambda: client.models.generate_content(
            model=model or settings.gemini_model, contents=prompt, config=config
        ),
        GenerationError,
        "grade an answer",
        max_attempts=3,
    )
    return parse_json_reply(response.text or "")


def parse_json_reply(text: str) -> dict:
    """Parse a JSON object from the model, tolerating a ```json fence around it."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise JudgeError(f"The judge did not return valid JSON: {text[:120]!r}") from exc
    if not isinstance(data, dict):
        raise JudgeError("The judge reply was not a JSON object.")
    return data


def _excerpt_block(passages: list[tuple[int, str]]) -> str:
    return "\n\n".join(f"[{index}]\n{text}" for index, text in passages)


def judge_context_relevance(
    question: str, passages: list[tuple[int, str]], model: str | None = None
) -> list[int]:
    """Return the numbers of the passages the judge considers relevant."""
    prompt = f"Question: {question}\n\nExcerpts:\n{_excerpt_block(passages)}"
    data = _ask(CONTEXT_INSTRUCTION, prompt, model)
    valid = {index for index, _ in passages}
    relevant: list[int] = []
    for item in data.get("excerpts", []):
        if isinstance(item, dict) and item.get("relevant") is True and item.get("index") in valid:
            relevant.append(int(item["index"]))
    return sorted(set(relevant))


def judge_faithfulness(
    answer: str, passages: list[tuple[int, str]], model: str | None = None
) -> tuple[float, list[str]]:
    """Return (share of supported claims, the unsupported claims)."""
    prompt = f"Excerpts:\n{_excerpt_block(passages)}\n\nAnswer to check:\n{answer}"
    data = _ask(FAITHFULNESS_INSTRUCTION, prompt, model)
    claims = [c for c in data.get("claims", []) if isinstance(c, dict)]
    if not claims:
        return 1.0, []
    unsupported = [str(c.get("claim", "")).strip() for c in claims if c.get("supported") is not True]
    return (len(claims) - len(unsupported)) / len(claims), unsupported
