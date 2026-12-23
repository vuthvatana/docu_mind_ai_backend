"""Chat endpoints: ask questions, and manage saved conversations."""

import contextvars
import json
import logging
import queue
import re
import threading
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict, replace
from datetime import datetime, timezone
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response, StreamingResponse

from config import on_backup, settings
from schemas.chat import (
    ChatMessageOut,
    ChatRequest,
    ChatResponse,
    ClearHistoryResponse,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdate,
    Feedback,
    FileOffer,
    DeleteConversationResponse,
    HistoryResponse,
    SourceReference,
    StopResponse,
    Suggestions,
    WebSourceReference,
)
from routes.auth import CurrentUser
from agents.suggester import suggester
from services import answer_export, app_settings, backup, problems, usage, user_profile
from services.auth_service import User
from services.conversation_store import StoredConversation, store
from services.errors import ChatStopped, GeminiServiceError, NoDocumentsError, VectorStoreError
from services.rag_service import AnswerStream, RagResult, Source, answer_question
from agents.file_maker import file_agent
from agents.memory import chat_memory
from agents.general_chat import general_chat
from agents.link_reader import link_reader
from agents.rewriter.question_rewriter import accept_correction, rewrite_question
from agents.web.web_agent import WebSource
from agents.web.web_fallback import try_web

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

KEEP_ALIVE_SECONDS = 15

# Answers being streamed right now, so POST /chat/stop can stop them: "user id:stream id" -> flag.
_running: dict[str, threading.Event] = {}
_running_lock = threading.Lock()


def _to_reference(source: Source) -> SourceReference:
    return SourceReference(
        index=source.index,
        document_id=source.chunk.document_id,
        filename=source.chunk.filename,
        page=source.chunk.page,
        excerpt=source.chunk.text,
        score=round(source.chunk.score, 4),
    )


def _summary(conversation: StoredConversation) -> ConversationSummary:
    return ConversationSummary(
        id=conversation.id,
        title=conversation.title,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        message_count=len(conversation.messages),
        pinned=conversation.pinned,
    )


def _stopped_answer(request: ChatRequest, user: User) -> ChatMessageOut:
    """For `resume`: the stopped answer to continue. 409 if there is none."""
    conversation = store.get(request.conversation_id, user.id) if request.conversation_id else None
    messages = conversation.messages if conversation else []
    if (
        len(messages) < 2
        or messages[-1].role != "assistant"
        or not messages[-1].stopped
        or not messages[-1].content.strip()
        or messages[-2].role != "user"
        or messages[-2].content != request.message
    ):
        raise HTTPException(status_code=409, detail="There is no stopped answer to continue.")
    return messages[-1]


def _answer(request: ChatRequest, user: User, stream: AnswerStream | None = None) -> ChatResponse:
    """Answer a question and save it. Shared by the plain and the streaming endpoint."""
    try:
        with usage.counted(user), backup.when_needed():
            return _answer_and_save(request, user, stream)
    except usage.DailyLimitError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def _answer_and_save(request: ChatRequest, user: User, stream: AnswerStream | None) -> ChatResponse:
    prefix = None
    if request.resume:
        stopped = _stopped_answer(request, user)
        prefix = stopped.content.strip()
        # Continue in the mode it was written in, and replace it when saving.
        mode = "general" if stopped.origin == "general" else "documents"
        request = request.model_copy(update={"mode": mode, "regenerate": True})
        if stream:
            stream.resume(prefix)
            stream.web_sources = [WebSource(**s.model_dump()) for s in stopped.web_sources]
    history = file_agent.without_notes(
        store.messages_before(request.conversation_id, request.message, request.regenerate)
    )
    memory = store.summary_of(request.conversation_id)  # the older messages of a long chat
    # "... as a pdf": the other agents get the question without the words about the file.
    wanted = file_agent.read_request(request.message)
    question = wanted.question if wanted and not wanted.only_file else request.message
    offer: FileOffer | None = None
    try:
        if wanted and wanted.only_file and prefix is None:
            # "make it into pdf": point to the file of the previous answer.
            text, offer = file_agent.offer_previous(request.message, wanted, history)
            if stream:
                stream.plain_text(text)
            result = RagResult(answer=text, answered=True, sources=[], retrieved=[], origin="general")
        elif link_reader.find_links(request.message):
            # A pasted link: answer from that page, in either mode.
            result = _link_answer(
                question, stream, app_settings.get(user.id).web_search, prefix
            )
        elif request.mode == "general":
            result = _general_answer(
                question,
                history,
                stream,
                prefix,
                app_settings.get(user.id).web_search,
                user_profile.for_answers(user.id),
                memory,
            )
        else:
            result = answer_question(
                question,
                request.top_k,
                document_ids=request.document_ids or None,
                history=history,
                use_web=app_settings.get(user.id).web_search,
                owner_id=user.id,
                stream=stream,
                continue_from=prefix,
                memory=memory,
            )
    except ChatStopped:
        # Keep what the user already saw. Stopped before anything was written: save nothing.
        if not stream or not stream.shown.strip():
            raise
        result = RagResult(
            answer=stream.shown.strip(),
            answered=True,
            sources=[],
            retrieved=[],
            origin=(
                "web"
                if stream.web_sources
                else "general" if request.mode == "general" else "documents"
            ),
            web_sources=stream.web_sources,
            stopped=True,
        )
    except NoDocumentsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except GeminiServiceError as exc:
        backup.forget()  # Ollama may have just gone away: check before the next question
        problems.add("Chat", str(exc)[:300])
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    by_backup = on_backup.get() and not (wanted and wanted.only_file)  # no model made that
    # The message as a correct sentence: shown above the answer, and the title of its file.
    understood = result.question or (result.search_query if request.mode == "documents" else None)

    if wanted and not wanted.only_file and result.answered and not result.stopped:
        offer = FileOffer(format=wanted.format)
        result = replace(result, answer=file_agent.unwrap(result.answer))

    sources = [_to_reference(source) for source in result.sources]
    retrieved = [_to_reference(source) for source in result.retrieved]
    web_sources = [WebSourceReference(**asdict(source)) for source in result.web_sources]
    assistant = ChatMessageOut(
        id=uuid.uuid4().hex,
        role="assistant",
        content=result.answer,
        answered=result.answered,
        sources=sources,
        retrieved=retrieved,
        search_query=result.search_query,
        question=understood,
        origin=result.origin,
        web_sources=web_sources,
        stopped=result.stopped,
        file=offer,
        backup=by_backup,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    try:
        conversation = store.save_exchange(
            request.conversation_id,
            request.message,
            assistant,
            regenerate=request.regenerate,
            owner_id=user.id,
        )
    except KeyError as exc:  # deleted while Gemini was answering
        raise HTTPException(status_code=404, detail="This conversation no longer exists.") from exc
    # After the answer is saved, so it is never slower: summarize what fell out of view.
    chat_memory.update_in_background(conversation.id)

    return ChatResponse(
        conversation_id=conversation.id,
        message_id=assistant.id,
        created_at=assistant.created_at,
        answer=result.answer,
        answered=result.answered,
        sources=sources,
        retrieved=retrieved,
        search_query=result.search_query,
        question=understood,
        origin=result.origin,
        web_sources=web_sources,
        stopped=result.stopped,
        file=offer,
        backup=by_backup,
        model=result.model or _model_name(result.origin),
    )


CORRECTION_SECONDS = 15


def _correct_in_background(
    message: str, history: list[ChatMessageOut], memory: str = ""
) -> Callable[[], str | None]:
    """Let the question rewriter write the message as a correct sentence while the answer is
    prepared. The returned function waits for it: None if there was nothing to correct."""
    if not settings.intent_check:
        return lambda: None
    # Only a message such as "explain it" needs the conversation; others could pick up its topic.
    earlier = history if _REFERS_BACK.search(message) else []
    corrected: list[str | None] = []

    def work() -> None:
        try:
            rewritten = rewrite_question(message, earlier, memory if earlier else "")
            corrected.append(accept_correction(message, rewritten, bool(earlier)))
        except Exception:
            logger.exception("Could not correct the message")

    # A new thread does not know by itself that Gemini stands in for Ollama.
    context = contextvars.copy_context()
    thread = threading.Thread(target=context.run, args=(work,), daemon=True)
    thread.start()

    def result() -> str | None:
        thread.join(CORRECTION_SECONDS)
        return corrected[0] if corrected else None

    return result


def _general_answer(
    message: str,
    history: list[ChatMessageOut],
    stream: AnswerStream | None,
    prefix: str | None = None,
    use_web: bool = False,
    about_user: str = "",
    memory: str = "",
) -> RagResult:
    """General chat mode: the model answers directly, without documents. If the user asks
    for a web search or sources, the web agent answers instead (when web search is on).
    With `prefix`, it continues a stopped answer."""
    if stream:
        stream.status("Continuing" if prefix else "Thinking")
    correction = _correct_in_background(message, history, memory)
    if not prefix:
        # The model reads the message for its meaning (and fixes spelling in the search
        # topic); the phrase list is the instant backup if that check fails or misses.
        intent = general_chat.check_intent(message, history, memory)
        if general_chat.wants_web(message) or (intent and intent.needs_web):
            topic = intent.search_query if intent else ""
            corrected = correction()
            found = _general_web_answer(corrected or message, history, stream, use_web, topic, memory)
            return replace(found, question=corrected)
    answer = general_chat.reply(
        message, history, stream.plain_text if stream else None, prefix, about_user, memory
    )
    if not prefix and general_chat.says_cannot_browse(answer):
        # The model says it cannot look at the web, so the user wanted a web search after
        # all, in words the phrase list did not catch. Clear that reply and search.
        if stream:
            stream.restart()
        corrected = correction()
        found = _general_web_answer(corrected or message, history, stream, use_web, memory=memory)
        return replace(found, question=corrected)
    # The reply itself gets the message as typed: "correct this: he go home" needs the mistakes.
    return RagResult(
        answer=answer,
        answered=True,
        sources=[],
        retrieved=[],
        question=correction(),
        origin="general",
    )


# "that", "it", "this", "them" ... (and Khmer "this"/"that"): the message refers to earlier ones.
_REFERS_BACK = re.compile(r"\b(that|it|this|these|those|them|they|its|same)\b|នេះ|នោះ", re.IGNORECASE)

WEB_SEARCH_OFF = (
    "Web search is turned off, so I can't look this up. Turn it on under **Settings > Web "
    "search** and ask again, or switch off the request for sources and I'll answer from what "
    "I know."
)


def _general_web_answer(
    message: str,
    history: list[ChatMessageOut],
    stream: AnswerStream | None,
    use_web: bool,
    topic: str = "",
    memory: str = "",
) -> RagResult:
    """A general-chat message that asks for a web search or sources: the web agent answers.
    `topic` is the search topic from the intent check, if it gave one."""
    if not use_web:
        if stream:
            stream.plain_text(WEB_SEARCH_OFF)
        return RagResult(
            answer=WEB_SEARCH_OFF, answered=True, sources=[], retrieved=[], origin="general"
        )
    if stream:
        stream.status("Searching the web")
    if topic:
        # The intent check already resolved "that" and fixed the spelling: the agent gets
        # the request as typed (for what to do and the language) and the clean topic.
        question = f"{message}\n\nTopic to search for: {topic}"
    else:
        # "search that on the web" needs the topic from the conversation.
        question = rewrite_question(message, history, memory)
    if not topic and question == message and (_REFERS_BACK.search(message) or len(message.split()) <= 6):
        # The rewrite did not resolve "that" (small models often cannot), or the message is
        # only a request such as "summarize it from the web": give the agent the previous
        # question as well, so it knows what to search for.
        previous = next((m.content for m in reversed(history) if m.role == "user"), None)
        if previous:
            question = f"{previous}\n\n{message}"
    web = try_web(question, stream.status if stream else None, must_search=True)
    if web.error:
        answer = f"I tried to search the web, but that failed: {web.error}"
    elif web.answer is None and web.found:
        # The user asked for sources and the search found pages, but the model gave up
        # writing an answer: the pages are still what was asked for.
        pages = web.found[:5]
        listed = "\n".join(f"- {source.title} [{source.index}]" for source in pages)
        return RagResult(
            answer=(
                "I couldn't write a reliable answer from the search results, but these pages "
                f"look relevant to your request:\n\n{listed}"
            ),
            answered=True,
            sources=[],
            retrieved=[],
            search_query=topic or (question if question != message else None),
            origin="web",
            web_sources=pages,
        )
    elif web.answer is None:
        answer = "I searched the web but couldn't find a reliable answer. Try other words."
    else:
        return RagResult(
            answer=web.answer,
            answered=True,
            sources=[],
            retrieved=[],
            search_query=topic or (question if question != message else None),
            origin="web",
            web_sources=web.sources,
        )
    return RagResult(answer=answer, answered=False, sources=[], retrieved=[], origin="general")


LINKS_OFF = (
    "Opening links uses web search, which is turned off. Turn it on under **Settings > Web "
    "search** and send the link again."
)


def _link_answer(
    message: str, stream: AnswerStream | None, use_web: bool, prefix: str | None = None
) -> RagResult:
    """A message with links: the link reader opens them and answers from those pages.
    With `prefix`, it continues a stopped answer; if that fails, the stopped answer is kept."""
    if not use_web:
        if prefix:
            raise HTTPException(status_code=409, detail=LINKS_OFF.replace("**", ""))
        if stream:
            stream.plain_text(LINKS_OFF)
        return RagResult(answer=LINKS_OFF, answered=False, sources=[], retrieved=[], origin="general")

    def remember(pages: list[WebSource]) -> None:
        if stream:
            stream.web_sources = pages  # so an answer that is stopped keeps its sources

    read = link_reader.answer_from_links(
        message,
        stream.status if stream else None,
        stream.plain_text if stream else None,
        remember,
        prefix,
    )
    problems = "\n".join(f"- {link}: {why}" for link, why in read.failed)
    if read.answer is None and prefix:
        raise HTTPException(
            status_code=409,
            detail=f"The answer could not be continued. {read.failed[0][1]}",
        )
    if read.answer is None:
        answer = f"I couldn't open the link:\n\n{problems}" if len(read.failed) == 1 else (
            f"I couldn't open any of the links:\n\n{problems}"
        )
        if stream:
            stream.plain_text(answer)
        return RagResult(answer=answer, answered=False, sources=[], retrieved=[], origin="general")
    answer = read.answer
    if problems:
        note = f"\n\n*Some links could not be opened:*\n{problems}"
        if stream:
            stream.plain_text(note)
        answer += note
    return RagResult(
        answer=answer,
        answered=True,
        sources=[],
        retrieved=[],
        origin="web",
        web_sources=read.sources,
        model=settings.web_agent_model if read.watched else None,
    )


def _model_name(origin: str) -> str:
    return settings.model_for(settings.web_agent_model if origin == "web" else settings.gemini_model)


def _check_conversation(request: ChatRequest, user: User) -> None:
    """Fail fast, before spending a Gemini call, if the conversation is not there."""
    if request.conversation_id and store.get(request.conversation_id, user.id) is None:
        raise HTTPException(status_code=404, detail="This conversation no longer exists.")
    if request.resume:
        _stopped_answer(request, user)


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, user: CurrentUser) -> ChatResponse:
    _check_conversation(request, user)
    return _answer(request, user)


@router.post("/chat/stream")
def chat_stream(request: ChatRequest, user: CurrentUser) -> StreamingResponse:
    """Like POST /chat, but sends events while the answer is being made.

    Every line is a JSON object: {"type": "status", "text"}, {"type": "delta", "text"} (a piece
    of the answer), {"type": "reset"} (forget the pieces so far), and at the end either
    {"type": "done", "response": <the same as POST /chat>} or {"type": "error", "detail"}.

    With a `stream_id`, POST /chat/stop/{stream_id} stops the answer. What was written until
    then is saved and sent as "done" with `stopped: true`; if nothing was written yet, nothing
    is saved and the last event is {"type": "stopped"}.
    """
    _check_conversation(request, user)
    events: queue.Queue[dict | None] = queue.Queue()
    stop = threading.Event()
    key = f"{user.id}:{request.stream_id}" if request.stream_id else None
    if key:
        with _running_lock:
            _running[key] = stop

    def work() -> None:
        # In its own thread: if the browser leaves, the answer is still finished and saved.
        # Only an explicit stop ends it early.
        try:
            response = _answer(request, user, AnswerStream(events.put, stop.is_set))
            events.put({"type": "done", "response": response.model_dump()})
        except ChatStopped:
            events.put({"type": "stopped"})
        except HTTPException as exc:
            events.put({"type": "error", "detail": exc.detail})
        except Exception:
            logger.exception("Could not answer a question")
            events.put({"type": "error", "detail": "Something went wrong. Please try again."})
        finally:
            if key:
                with _running_lock:
                    if _running.get(key) is stop:
                        del _running[key]
            events.put(None)

    def lines() -> Iterator[str]:
        while True:
            try:
                event = events.get(timeout=KEEP_ALIVE_SECONDS)
            except queue.Empty:
                yield "\n"  # keeps the connection open while Gemini is thinking
                continue
            if event is None:
                return
            yield json.dumps(event, ensure_ascii=False) + "\n"

    threading.Thread(target=work, daemon=True).start()
    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.post("/chat/stop/{stream_id}", response_model=StopResponse)
def stop_chat(stream_id: str, user: CurrentUser) -> StopResponse:
    """Stop an answer that is being streamed. Only the user who asked can stop it."""
    with _running_lock:
        running = _running.get(f"{user.id}:{stream_id}")
    if running is not None:
        running.set()
    return StopResponse(stopped=running is not None)


@router.get("/chat/history", response_model=HistoryResponse)
def list_history(
    user: CurrentUser, q: Annotated[str, Query(max_length=200)] = ""
) -> HistoryResponse:
    """The saved conversations. With `q`, only those with these words in the title or messages."""
    return HistoryResponse(conversations=[_summary(c) for c in store.search(q, user.id)])


@router.get("/chat/history/{conversation_id}", response_model=ConversationDetail)
def get_conversation(conversation_id: str, user: CurrentUser) -> ConversationDetail:
    conversation = store.get(conversation_id, user.id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return ConversationDetail(**_summary(conversation).model_dump(), messages=conversation.messages)


@router.patch("/chat/history/{conversation_id}", response_model=ConversationSummary)
def update_conversation(
    conversation_id: str, change: ConversationUpdate, user: CurrentUser
) -> ConversationSummary:
    """Rename or pin a chat."""
    conversation = store.update(conversation_id, user.id, change.title, change.pinned)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return _summary(conversation)


_suggesting: set[str] = set()  # answers that questions are being made for


@router.post(
    "/chat/history/{conversation_id}/messages/{message_id}/suggestions", response_model=Suggestions
)
def suggest_questions(conversation_id: str, message_id: str, user: CurrentUser) -> Suggestions:
    """What the user could ask next. Made once per answer, so it does not count as a request.
    A failure gives no questions: they are only a help."""
    conversation = store.get(conversation_id, user.id)
    messages = conversation.messages if conversation else []
    place = next((i for i, m in enumerate(messages) if m.id == message_id), 0)
    if place == 0 or messages[place].role != "assistant":
        raise HTTPException(status_code=404, detail="This answer no longer exists.")
    answer, question = messages[place], messages[place - 1].content
    if answer.suggestions is not None:
        return Suggestions(questions=answer.suggestions)
    with _running_lock:
        if message_id in _suggesting or not answer.answered or answer.stopped:
            return Suggestions(questions=[])
        _suggesting.add(message_id)
    try:
        with backup.when_needed():
            questions = suggester.suggest(question, answer)
    except GeminiServiceError as exc:
        logger.warning("Could not suggest questions: %s", exc)
        questions = []
    finally:
        with _running_lock:
            _suggesting.discard(message_id)
    store.set_suggestions(conversation_id, message_id, questions)
    return Suggestions(questions=questions)


@router.put(
    "/chat/history/{conversation_id}/messages/{message_id}/feedback", response_model=Feedback
)
def rate_answer(
    conversation_id: str, message_id: str, rating: Feedback, user: CurrentUser
) -> Feedback:
    """Thumbs up or down on an answer; null takes the rating back."""
    if not store.set_feedback(conversation_id, message_id, rating.feedback, user.id):
        raise HTTPException(status_code=404, detail="This answer no longer exists.")
    return rating


@router.get("/chat/history/{conversation_id}/messages/{message_id}/export")
def export_answer(
    conversation_id: str,
    message_id: str,
    user: CurrentUser,
    format: answer_export.ExportFormat = "docx",
) -> Response:
    """Download a saved answer as a Word, PDF or Markdown file."""
    conversation = store.get(conversation_id, user.id)
    messages = list(conversation.messages) if conversation else []
    # A reply such as "your PDF is ready" stands for the answer it points to.
    message_id = next(
        (m.file.message_id for m in messages if m.id == message_id and m.file and m.file.message_id),
        message_id,
    )
    for question, answer in zip(messages, messages[1:]):
        if answer.id == message_id and answer.role == "assistant":
            title = file_agent.file_title(answer.question or question.content)
            name = answer_export.file_name(title, format)
            return Response(
                answer_export.export(title, answer, format),
                media_type=answer_export.MEDIA_TYPES[format],
                headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name, safe='')}"},
            )
    raise HTTPException(status_code=404, detail="This answer no longer exists.")


@router.delete("/chat/history/{conversation_id}", response_model=DeleteConversationResponse)
def delete_conversation(conversation_id: str, user: CurrentUser) -> DeleteConversationResponse:
    if not store.delete(conversation_id, user.id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return DeleteConversationResponse(id=conversation_id, deleted=True)


@router.delete("/chat/history", response_model=ClearHistoryResponse)
def clear_history(user: CurrentUser) -> ClearHistoryResponse:
    return ClearHistoryResponse(deleted=store.clear(user.id))
