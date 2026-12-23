"""The RAG pipeline: retrieve relevant chunks, then generate a grounded answer.

If the documents do not contain the answer, the web agent can try to find it online.
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from config import settings
from schemas.chat import ChatMessageOut
from services.errors import ChatStopped, NoDocumentsError
from services.gemini_service import NOT_FOUND_TOKEN, generate_answer
from agents.rewriter.question_rewriter import rewrite_question
from services.retrieval_service import retrieve
from services.vector_store import RetrievedChunk
from agents.web.web_agent import WebSource
from agents.web.web_fallback import try_web
from services.reply_parsing import CITATION, cited_numbers, parse_reply

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = (
    "I couldn't find the answer to that in your uploaded documents. "
    "Try rephrasing the question, or upload a document that covers it."
)

WEB_NOT_FOUND_MESSAGE = (
    "I couldn't find the answer to that in your uploaded documents or on the web. "
    "Try rephrasing the question."
)

@dataclass
class Source:
    index: int  # the [n] number used in the prompt and in the answer text
    chunk: RetrievedChunk


@dataclass
class RagResult:
    answer: str
    answered: bool  # False when the documents did not contain the answer
    sources: list[Source]  # the excerpts the answer cites (empty if it cites none)
    retrieved: list[Source]  # everything that was retrieved, for evaluation and debugging
    # The complete question that was searched, when a follow-up had to be rewritten.
    search_query: str | None = None
    question: str | None = None  # general chat: the message with its mistakes corrected
    origin: Literal["documents", "web", "general"] = "documents"  # where the answer comes from
    web_sources: list[WebSource] = field(default_factory=list)  # pages a web answer cites
    stopped: bool = False  # the user pressed Stop; `answer` is what was written until then
    model: str | None = None  # the model that answered, when it is not the usual one


_TOKEN_AT_END = re.compile(
    r"[\s*`\"'(]*(?:"
    + "|".join(NOT_FOUND_TOKEN[:n] for n in range(1, len(NOT_FOUND_TOKEN)))
    + rf"|{NOT_FOUND_TOKEN}\W*)$"
)
HELD_CHARS = 200  # a refusal in words is usually shorter than this


class AnswerStream:
    """Passes an answer on while it is written, as events for the browser.

    The start is held back until it cites an excerpt or is too long for a typical refusal, so
    that a refusal does not flash up on the screen. The NOT_FOUND token is never passed on.
    The finished answer is always sent separately, so text that stays held back is not lost.
    """

    def __init__(
        self, send: Callable[[dict], None], stopped: Callable[[], bool] = lambda: False
    ) -> None:
        self._send = send
        self._stopped = stopped  # True once the user pressed Stop
        self._held = ""
        self._started = False  # True once text has been passed on
        self.shown = ""  # the text passed on so far: what the user has seen
        self._base = ""  # a stopped answer being continued
        self.web_sources: list[WebSource] = []  # the linked pages the answer is based on

    def _check(self) -> None:
        """Raise ChatStopped if the user pressed Stop. Every event checks, so a stream that
        is being written ends at the next piece, and the model request is closed."""
        if self._stopped():
            raise ChatStopped()

    def _delta(self, text: str) -> None:
        self._started = True
        self.shown += text
        self._send({"type": "delta", "text": text})

    def status(self, text: str) -> None:
        self._check()
        self._send({"type": "status", "text": text})

    def restart(self) -> None:
        """Forget the text so far, and clear it from the screen if any was shown.
        When continuing a stopped answer, its text stays."""
        if self._started:
            self._send({"type": "reset", "text": self._base})
        self._held, self.shown = "", self._base
        self._started = bool(self._base)

    def resume(self, prefix: str) -> None:
        """Continue a stopped answer: `prefix` is already on the screen, so new text is passed
        on at once (it cannot be a refusal any more)."""
        self._base = self.shown = prefix
        self._held, self._started = "", True

    def plain_text(self, piece: str | None) -> None:
        """Pass a piece on right away: for replies that cannot be a NOT_FOUND refusal."""
        self._check()
        if piece is None:
            self.restart()
        elif piece:
            self._delta(piece)

    def text(self, piece: str | None) -> None:
        self._check()
        if piece is None:  # the request starts again
            self.restart()
            return
        self._held += piece
        if not self._started:
            start = re.sub(r"[\s_]+", "_", self._held.lstrip("*`\"'( \n").upper())
            if NOT_FOUND_TOKEN.startswith(start) or start.startswith(NOT_FOUND_TOKEN):
                return
            if len(self._held) < HELD_CHARS and not CITATION.search(self._held):
                return
        token = _TOKEN_AT_END.search(self._held)
        end = token.start() if token else len(self._held)
        ready, self._held = self._held[:end], self._held[end:]
        if ready:
            self._delta(ready)


def _ask_web(question: str, result: RagResult, stream: AnswerStream | None = None) -> RagResult:
    """Let the web agent try a question the documents do not cover (see agents/web/web_fallback.py).

    `result` is the refusal so far. If the web does not help either, it is returned with a
    message that says so: a web problem must not turn a normal refusal into an error.
    """
    if stream:
        stream.status("Not in your documents. Searching the web")
    web = try_web(question, stream.status if stream else None)
    if web.error:
        result.answer = f"{NOT_FOUND_MESSAGE} I also tried the web, but that failed: {web.error}"
    elif web.answer is None:
        result.answer = WEB_NOT_FOUND_MESSAGE
    else:
        result.answer, result.answered, result.origin = web.answer, True, "web"
        result.web_sources = web.sources
    return result


def answer_question(
    question: str,
    top_k: int | None = None,
    document_ids: list[str] | None = None,
    history: list[ChatMessageOut] | None = None,
    use_web: bool = False,
    owner_id: str = "local",
    stream: AnswerStream | None = None,
    continue_from: str | None = None,
    memory: str = "",
) -> RagResult:
    """Answer a question. `history` holds the earlier messages, so follow-ups make sense,
    and `memory` the summary of the older ones.

    `continue_from` is an answer the user stopped: the same passages are found again and
    the model carries on writing it. The web is not used for that.

    With `use_web`, the web agent takes over when the documents do not contain the answer.
    It is off by default, so the evaluation measures the documents only. Only documents of
    `owner_id` are searched. With `stream`, progress and text are passed on as they come.
    """
    original = question
    if stream:
        stream.status("Searching your documents")
    question = rewrite_question(original, history or [], memory)
    search_query = question if question != original else None

    chunks = retrieve(question, top_k, document_ids, owner_id)
    if not chunks:
        if document_ids:
            raise NoDocumentsError(
                "None of the selected documents are indexed. Choose other documents or "
                "search all documents."
            )
        raise NoDocumentsError("No documents are indexed yet. Upload a file first.")

    retrieved = [Source(index=i, chunk=chunk) for i, chunk in enumerate(chunks, start=1)]
    if stream:
        stream.status(f"Reading {len(chunks)} passage{'s' if len(chunks) > 1 else ''}")
        if continue_from:
            stream.resume(continue_from)
            raw_answer = generate_answer(
                question, chunks, on_text=stream.text, prefix=continue_from
            )
        else:
            raw_answer = generate_answer(question, chunks, on_text=stream.text)
    elif continue_from:
        raw_answer = generate_answer(question, chunks, prefix=continue_from)
    else:
        raw_answer = generate_answer(question, chunks)

    answer = parse_reply(raw_answer)
    if answer is None and continue_from:
        # It was answering before it was stopped; a refusal now would throw that away.
        answer = continue_from
    # Visible in the backend terminal. What people ask is private, so it needs LOG_QUESTIONS.
    logger.info(
        "Question: %s, best scores %s",
        "answered from the documents" if answer is not None else "not covered by the documents",
        ", ".join(f"{s.chunk.score:.2f}" for s in retrieved),
    )
    if settings.log_questions:
        logger.info(
            "Asked: %r | searched as: %r | retrieved: %s | model reply: %r",
            original,
            question,
            ", ".join(f"[{s.index}] {s.chunk.filename} p.{s.chunk.page or '-'}" for s in retrieved),
            raw_answer[:300],
        )

    if answer is None:
        if stream:
            stream.restart()
        refusal = RagResult(
            answer=NOT_FOUND_MESSAGE,
            answered=False,
            sources=[],
            retrieved=retrieved,
            search_query=search_query,
        )
        return _ask_web(question, refusal, stream) if use_web else refusal

    cited = cited_numbers(answer, len(chunks))
    # Only cited excerpts count as sources. If the model cited none, `sources` stays empty
    # and the UI offers `retrieved` as "passages that were checked" instead.
    sources = [source for source in retrieved if source.index in cited]
    return RagResult(
        answer=answer,
        answered=True,
        sources=sources,
        retrieved=retrieved,
        search_query=search_query,
    )
