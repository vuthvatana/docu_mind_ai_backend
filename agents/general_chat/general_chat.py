"""General chat: talk to the model directly, without the user's documents or the web.

Used when the user picks "General" mode in the chat. The conversation so far is sent along,
so follow-ups work, but older messages are left out when they would not fit.
"""

import json
import logging
import re
from collections.abc import Callable
from datetime import datetime, timezone

from google.genai import types
from pydantic import BaseModel, ValidationError

from agents.memory import chat_memory
from config import settings
from schemas.chat import ChatMessageOut
from services import continuation, ollama_client, user_profile
from services.errors import GeminiServiceError, GenerationError
from services.gemini_client import call_with_retry, get_client, quick_http_options

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 12  # the last six questions and answers
MAX_MESSAGE_CHARS = 4_000  # one long earlier answer must not push out everything else
GEMINI_HISTORY_CHARS = 60_000

SYSTEM_INSTRUCTION = """You are DocuMind AI in general chat mode: a helpful, friendly assistant.

Rules:
1. Help with any request: questions, explanations, writing, translation, brainstorming, code and maths.
2. In this mode you cannot see the user's uploaded documents. If the user asks about them, say that they can switch the chat to Documents mode. You cannot browse the web yourself: when the user asks for a web search or for sources, the app searches for them. If they want current information or sources, suggest asking "search the web for ...".
3. If you are not sure about a fact, say so. Never make up sources, quotes, links or figures, and do not write citation numbers such as [1].
4. Write clear answers in Markdown, in the same language and script as the user's latest message."""

# Only sent when the user asks for a file or picture: in every chat, the small model began to
# offer downloads under answers that have nothing to do with files.
FILE_INSTRUCTION = """The user may be asking for a file or a picture. You can only write text: you cannot create, attach or link to files or pictures.
- If they ask whether you can create files: say that you write the text, and that the Download button under each answer saves it as a Word, PDF or Markdown file.
- If they ask for a document, Word or PDF file: write only the full content of the document. Do not mention a file or a download in it, and never write a download link.
- If they ask for an Excel or PowerPoint file or a picture: first say in one sentence that you cannot make that, then give a table, an outline or a description as text.
- If they ask for code: answer as usual."""

_FILE_REQUEST = re.compile(
    r"""
    \b(create|make|generate|write|design|export|save|convert|turn|give|send|build|produce|prepare|need|want|download)\b
        [^.?!\n]{0,80}?
        \b(files?|documents?|docx?|pdfs?|excel|xlsx|spreadsheets?|power\s?points?|pptx?|slides?|pictures?|images?|photos?|drawings?|logos?)\b
    | \bdraw\b
    | ឯកសារ | រូបភាព | គូរ
    """,
    re.IGNORECASE | re.VERBOSE,
)

# An offer of a file that does not exist, such as "[Download](https://example.com/a.pdf)".
_FAKE_DOWNLOAD = re.compile(
    r"""^\W*(download|ទាញយក)\W*$
    | (download|ទាញយក).*\bexample\.(com|org)\b
    | \bdownload\b.{0,60}\b(files?|documents?|pdf|word|excel|spreadsheet|letter|version|below)\b""",
    re.IGNORECASE | re.VERBOSE,
)
_STRUCTURE = re.compile(r"\s*([-*+]\s|\d+[.)]\s|\#|\||```|~~~)")  # list, heading, table, code

_CITATIONS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")

# The user explicitly asks for a web search or for sources. Then general chat hands the
# question to the web agent instead of answering from the model's memory. A list of
# phrases, not the model's own judgement: small local models often answer from memory.
_WEB_REQUEST = re.compile(
    r"""
    \b(search|google|look\s*(it\s*)?up|browse|check|find)\b[^.?!\n]{0,60}?
        \b(web|internet|online|websites?|sites?|google|wikipedia|news)\b
    | \b(search|look\s*(it\s*)?up|find|give|show|provide|list|include|cite|with|add)\b[^.?!\n]{0,60}?
        \b(sources?|links?|references?|citations?|urls?)\b(?!\s*code)
    | \b(from|via|using|through|off)\s+(the\s+|a\s+)?(web|internet|websites?|google|wikipedia)\b
    | \b(on|in)\s+the\s+(web|internet)\b(?!\s+of\b)
    | \bwikipedia\b
    | \b(from|via|using)\s+online\b
    | \b(web|internet|online)\s+search\b
    | \bgoogle\s+(it|this|that|for)\b
    | \b(search|look\s*up)\s+(for\s+)?(it|this|that)\b
    | ស្វែងរក | អ៊ីនធឺណិត | គេហទំព័រ | វេបសាយ | ប្រភព
    """,
    re.IGNORECASE | re.VERBOSE,
)


# The model's reply says it cannot browse: then the user wanted a web search after all.
_CANNOT_BROWSE = re.compile(
    r"""\b(can(?:no|['’])t|unable\s+to|not\s+able\s+to|(?:do\s+not|don['’]t)\s+have\s+(?:the\s+ability|access))\b
        [^.!?\n]{0,80}?
        \b(search|brows|access|retriev|look\s+up|connect)\w*
        [^.!?\n]{0,60}?
        \b(web|internet|websites?|online|real[\s-]time)\b""",
    re.IGNORECASE | re.VERBOSE,
)


def says_cannot_browse(reply: str) -> bool:
    """True if the reply says the model cannot search or browse the web."""
    return bool(_CANNOT_BROWSE.search(reply[:600]))


def wants_web(message: str) -> bool:
    """True if the user asks to search the web or for sources, e.g. "search the web for
    ...", "give me the sources", "look it up online"."""
    return bool(_WEB_REQUEST.search(message))


def wants_file(message: str) -> bool:
    """True if the user seems to ask for a file or a picture."""
    return bool(_FILE_REQUEST.search(message))


def drop_fake_download(text: str) -> str:
    """Remove offers of files that do not exist from the last lines of a reply. The real
    Download button, lists, tables and code are left alone."""
    lines = text.rstrip().split("\n")
    seen, dropped = 0, False
    for i in range(len(lines) - 1, -1, -1):
        line = lines[i]
        if not line.strip() or line.strip() == "---":
            continue
        if seen == 3 or _STRUCTURE.match(line):
            break
        seen += 1
        if _FAKE_DOWNLOAD.search(line) and not re.search(r"button|ប៊ូតុង", line, re.IGNORECASE):
            del lines[i]
            dropped = True
    if not dropped:
        return text
    return re.sub(r"(\s*\n---)?\s*$", "", "\n".join(lines)) or text


INTENT_INSTRUCTION = """You decide how a chat assistant should handle the user's latest message. The assistant can answer from its own knowledge, or search the web.

needs_web is true when the user asks to search or look something up, to use websites, the internet, Google or Wikipedia, or wants sources, links or references, or when the answer depends on recent or changing information (news, prices, weather, releases, scores, "latest", "today", "this month").
needs_web is false for explanations, writing, translation, coding, maths, advice, opinions, small talk and general knowledge that does not change. "Source" meaning an origin (the source of a river) or source code is not a request for sources.

search_query: when needs_web is true, a short keyword query for the topic, in the language of the message, with spelling mistakes corrected. Leave out the request words ("search", "website", "source", "tell me about") and do not add words such as "latest" that the user did not ask for. If the message only refers to the topic ("summarize it from the web"), take the topic from the conversation. When needs_web is false, an empty string.

Examples:
"tell me about agricultre from website" -> {"needs_web": true, "search_query": "agriculture"}
"give me sources on human evoulution" -> {"needs_web": true, "search_query": "human evolution"}
"summarize it from the web" (after a talk about Angkor Wat) -> {"needs_web": true, "search_query": "Angkor Wat"}
"what's the weather in Phnom Penh today" -> {"needs_web": true, "search_query": "Phnom Penh weather today"}
"What is the source of the Mekong river?" -> {"needs_web": false, "search_query": ""}
"where is the source code of Python?" -> {"needs_web": false, "search_query": ""}
"explain photosynthesis" -> {"needs_web": false, "search_query": ""}"""

INTENT_HISTORY_MESSAGES = 4
INTENT_MESSAGE_CHARS = 400
INTENT_TIMEOUT_SECONDS = 30


class Intent(BaseModel):
    """What the intent check decided about a general-chat message."""

    needs_web: bool
    search_query: str = ""


def check_intent(message: str, history: list[ChatMessageOut], memory: str = "") -> Intent | None:
    """Ask the model whether the message needs the web, and what to search for (spelling
    corrected, "it" resolved from the conversation). One short call of about a second.
    None if the check is turned off or fails: the caller then relies on the phrase list."""
    if not settings.intent_check:
        return None
    recent = [
        f"{'User' if m.role == 'user' else 'Assistant'}: "
        f"{_CITATIONS.sub('', m.content).strip()[:INTENT_MESSAGE_CHARS]}"
        for m in history[-INTENT_HISTORY_MESSAGES:]
    ]
    earlier = chat_memory.as_context(chat_memory.for_prompt(memory, history, INTENT_HISTORY_MESSAGES))
    prompt = (
        (f"{earlier}\n\n" if earlier else "")
        + ("Conversation so far:\n" + "\n".join(recent) + "\n\n" if recent else "")
        + f"Latest message: {message[:MAX_MESSAGE_CHARS]}"
    )
    try:
        if settings.use_ollama:
            reply = ollama_client.chat(
                [{"role": "system", "content": INTENT_INSTRUCTION}, {"role": "user", "content": prompt}],
                GenerationError,
                "check the request",
                json_schema=Intent.model_json_schema(),
                timeout=INTENT_TIMEOUT_SECONDS,
                max_attempts=1,
            ).get("content")
        else:
            client = get_client()
            reply = call_with_retry(
                lambda: client.models.generate_content(
                    model=settings.gemini_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=INTENT_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=Intent,
                        http_options=quick_http_options(),
                    ),
                ),
                GenerationError,
                "check the request",
                max_attempts=1,
            ).text
        intent = Intent.model_validate_json(str(reply or ""))
    except (GeminiServiceError, ValidationError, json.JSONDecodeError) as exc:
        logger.warning("Intent check failed, using the phrase list: %s", exc)
        return None
    query = re.sub(r"\s+", " ", intent.search_query).strip().strip('"“”')[:200]
    return Intent(needs_web=intent.needs_web, search_query=query if intent.needs_web else "")


def _system(about_user: str = "", file: bool = False, earlier: str = "") -> str:
    today = datetime.now(timezone.utc).strftime("%d %B %Y")
    rules = f"{SYSTEM_INSTRUCTION}\n\n{FILE_INSTRUCTION}" if file else SYSTEM_INSTRUCTION
    rules += f"\n\nToday is {today}."
    if earlier:  # the summary of older messages that are no longer sent
        rules += f"\n\n{chat_memory.as_context(earlier)}"
    return user_profile.add_to(rules, about_user)


def _history(history: list[ChatMessageOut]) -> list[tuple[str, str]]:
    """The recent messages as (role, text), newest last, within the model's budget.

    Answers from Documents mode keep their text but lose their [n] citations, which mean
    nothing here. Refusals ("not in your documents") are left out.
    """
    budget = ollama_client.text_limit() // 2 if settings.use_ollama else GEMINI_HISTORY_CHARS
    turns: list[tuple[str, str]] = []
    for message in reversed(history[-HISTORY_MESSAGES:]):
        if message.role == "assistant" and not message.answered:
            continue
        text = _CITATIONS.sub("", message.content).strip()
        if len(text) > MAX_MESSAGE_CHARS:
            text = text[:MAX_MESSAGE_CHARS].rstrip() + " ..."
        if len(text) > budget:
            break
        budget -= len(text)
        turns.append((message.role, text))
    turns.reverse()
    while turns and turns[0][0] != "user":  # a conversation starts with the user
        turns.pop(0)
    return turns


def reply(
    message: str,
    history: list[ChatMessageOut],
    on_text: Callable[[str | None], None] | None = None,
    prefix: str | None = None,
    about_user: str = "",
    memory: str = "",
) -> str:
    """Return the model's reply. With `on_text`, it is also passed on piece by piece;
    None means "forget the pieces so far" (the request failed halfway and starts again).

    With `prefix` (a stopped reply), the model continues that text: only the new part goes
    to `on_text`, and the whole reply is returned. `about_user` is the saved summary of the
    user, which fits the reply to them. `memory` is the summary of the chat's older messages."""
    earlier_turns = _history(history)
    turns = [*earlier_turns, ("user", message)]
    file = wants_file(message)
    # The summary is only needed when older messages were left out.
    earlier = chat_memory.for_prompt(memory, history, len(earlier_turns))
    if settings.use_ollama:
        messages = [{"role": "system", "content": _system(about_user, file, earlier)}]
        messages += [{"role": role, "content": text} for role, text in turns]
        if prefix:
            messages.append({"role": "assistant", "content": prefix})
        text = str(
            ollama_client.chat(messages, GenerationError, "reply", on_text=on_text).get("content")
            or ""
        )
    else:
        if prefix:
            turns += [("assistant", prefix), ("user", continuation.CONTINUE_INSTRUCTION)]
        text = _gemini_reply(turns, on_text, _system(about_user, file, earlier))
    if prefix:
        text = continuation.join(prefix, text.rstrip())
        return drop_fake_download(text) if file else text
    text = text.strip()
    if not text:
        raise GenerationError("The model returned an empty reply. Please try again.")
    return drop_fake_download(text) if file else text


def _gemini_reply(
    turns: list[tuple[str, str]], on_text: Callable[[str | None], None] | None, system: str
) -> str:
    client = get_client()
    contents = [
        types.Content(role="model" if role == "assistant" else "user", parts=[types.Part(text=text)])
        for role, text in turns
    ]
    request = {
        "model": settings.gemini_model,
        "contents": contents,
        "config": types.GenerateContentConfig(system_instruction=system),
    }
    pieces: list[str] = []

    def ask() -> str:
        if on_text is None:
            return client.models.generate_content(**request).text or ""
        if pieces:
            pieces.clear()
            on_text(None)
        for part in client.models.generate_content_stream(**request):
            if part.text:
                pieces.append(part.text)
                on_text(part.text)
        return "".join(pieces)

    return call_with_retry(ask, GenerationError, "reply", max_attempts=3)
