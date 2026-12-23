"""Saved chat conversations, kept in backend/data/conversations.json.

Like the document registry, the file is written atomically. A conversation is
only saved after Gemini has answered, so failed requests leave nothing behind.
"""

import json
import os
import re
import threading
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from config import settings
from schemas.chat import ChatMessageOut
from services.json_backup import set_aside_damaged

TITLE_MAX_CHARS = 60


class StoredConversation(BaseModel):
    id: str
    owner_id: str = "local"  # the account it belongs to ("local": from before accounts)
    title: str
    created_at: str
    updated_at: str
    pinned: bool = False
    messages: list[ChatMessageOut] = []
    # Chat memory (agents/memory): a summary of messages[:summary_upto], for long chats.
    summary: str = ""
    summary_upto: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_title(question: str) -> str:
    """Use the first question as the conversation title, shortened."""
    title = re.sub(r"\s+", " ", question).strip()
    if len(title) > TITLE_MAX_CHARS:
        title = title[: TITLE_MAX_CHARS - 1].rstrip() + "…"
    return title or "New chat"


def _searchable(text: str) -> str:
    """The text without differences in case or in how characters are encoded."""
    return unicodedata.normalize("NFKC", text).casefold()


def _ends_with_answer_to(messages: list[ChatMessageOut], question: str) -> bool:
    """True if the last saved exchange is this same question and its answer."""
    return (
        len(messages) >= 2
        and messages[-1].role == "assistant"
        and messages[-2].role == "user"
        and messages[-2].content == question
    )


class ConversationStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._items: dict[str, StoredConversation] | None = None

    # --- persistence -------------------------------------------------------

    def _load(self) -> dict[str, StoredConversation]:
        if self._items is None:
            items: dict[str, StoredConversation] = {}
            if self._path.exists():
                try:
                    for raw in json.loads(self._path.read_text(encoding="utf-8")):
                        item = StoredConversation.model_validate(raw)
                        items[item.id] = item
                except (ValueError, ValidationError, TypeError):
                    # A damaged file should not stop the app, but keep it for recovery.
                    set_aside_damaged(self._path)
                    items = {}
            self._items = items
        return self._items

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temp = self._path.with_suffix(".tmp")
        temp.write_text(
            json.dumps([c.model_dump() for c in self._load().values()]), encoding="utf-8"
        )
        os.replace(temp, self._path)

    # --- queries -----------------------------------------------------------

    # With `owner_id`, only that user's conversations are seen. Routes must always pass it.

    def list(self, owner_id: str | None = None) -> list[StoredConversation]:
        """The conversations: pinned ones first, then the most recently active."""
        with self._lock:
            items = [c for c in self._load().values() if owner_id in (None, c.owner_id)]
            return sorted(items, key=lambda c: (c.pinned, c.updated_at), reverse=True)

    def search(self, query: str, owner_id: str | None = None) -> list[StoredConversation]:
        """The conversations with every word of `query` in the title or the messages."""
        words = _searchable(query).split()
        with self._lock:
            found = []
            for item in self.list(owner_id):
                text = _searchable("\n".join([item.title, *(m.content for m in item.messages)]))
                if all(word in text for word in words):
                    found.append(item)
            return found

    def get(self, conversation_id: str, owner_id: str | None = None) -> StoredConversation | None:
        with self._lock:
            item = self._load().get(conversation_id)
            return item if item and owner_id in (None, item.owner_id) else None

    def messages_before(
        self, conversation_id: str | None, question: str, regenerate: bool = False
    ) -> list[ChatMessageOut]:
        """The earlier messages that give `question` its context.

        When regenerating, the exchange being replaced is left out.
        """
        with self._lock:
            conversation = self._load().get(conversation_id) if conversation_id else None
            if conversation is None:
                return []
            messages = list(conversation.messages)
        if regenerate and _ends_with_answer_to(messages, question):
            messages = messages[:-2]
        return messages

    def summary_of(self, conversation_id: str | None) -> str:
        """The chat memory of a conversation: a summary of its older messages, or ""."""
        with self._lock:
            conversation = self._load().get(conversation_id) if conversation_id else None
            return conversation.summary if conversation else ""

    def memory_of(self, conversation_id: str) -> tuple[str, int, list[ChatMessageOut]] | None:
        """The summary, how many messages it covers, and the messages. None if missing."""
        with self._lock:
            conversation = self._load().get(conversation_id)
            if conversation is None:
                return None
            return conversation.summary, conversation.summary_upto, list(conversation.messages)

    # --- changes -----------------------------------------------------------

    def set_summary(self, conversation_id: str, summary: str, upto: int, based_on: int) -> bool:
        """Save a new chat memory, unless the conversation is gone or its memory changed
        since `based_on` was read. True if it was saved."""
        with self._lock:
            conversation = self._load().get(conversation_id)
            if conversation is None or conversation.summary_upto != based_on:
                return False
            conversation.summary = summary
            conversation.summary_upto = upto
            self._save()
            return True

    def save_exchange(
        self,
        conversation_id: str | None,
        question: str,
        assistant: ChatMessageOut,
        regenerate: bool = False,
        owner_id: str = "local",
    ) -> StoredConversation:
        """Save a question and its answer. Raises KeyError if the conversation is missing.

        With `regenerate`, the previous answer is replaced and the question is not repeated.
        That only applies if the last saved question is the same one: retrying a question
        that failed (and so was never saved) must not remove the answer before it.
        """
        with self._lock:
            items = self._load()
            if conversation_id is None:
                now = _now()
                conversation = StoredConversation(
                    id=uuid.uuid4().hex,
                    owner_id=owner_id,
                    title=make_title(question),
                    created_at=now,
                    updated_at=now,
                )
                items[conversation.id] = conversation
            else:
                conversation = items[conversation_id]
                if conversation.owner_id != owner_id:
                    raise KeyError(conversation_id)

            messages = conversation.messages
            if regenerate and _ends_with_answer_to(messages, question):
                messages.pop()
            if not (messages and messages[-1].role == "user" and messages[-1].content == question):
                messages.append(
                    ChatMessageOut(
                        id=uuid.uuid4().hex, role="user", content=question, created_at=_now()
                    )
                )
            messages.append(assistant)
            conversation.updated_at = _now()
            self._save()
            return conversation

    def update(
        self,
        conversation_id: str,
        owner_id: str | None = None,
        title: str | None = None,
        pinned: bool | None = None,
    ) -> StoredConversation | None:
        """Rename or pin a chat. This does not count as activity, so `updated_at` stays."""
        with self._lock:
            conversation = self.get(conversation_id, owner_id)
            if conversation is not None:
                if title is not None:
                    conversation.title = title
                if pinned is not None:
                    conversation.pinned = pinned
                self._save()
            return conversation

    def set_feedback(
        self,
        conversation_id: str,
        message_id: str,
        feedback: Literal["up", "down"] | None,
        owner_id: str | None = None,
    ) -> bool:
        """Rate an answer, or take the rating back with None. False if there is no such answer."""
        with self._lock:
            conversation = self.get(conversation_id, owner_id)
            for message in conversation.messages if conversation else []:
                if message.id == message_id and message.role == "assistant":
                    message.feedback = feedback
                    self._save()
                    return True
            return False

    def set_suggestions(self, conversation_id: str, message_id: str, questions: list[str]) -> None:
        with self._lock:
            conversation = self.get(conversation_id)
            for message in conversation.messages if conversation else []:
                if message.id == message_id:
                    message.suggestions = questions
                    self._save()

    def delete(self, conversation_id: str, owner_id: str | None = None) -> bool:
        with self._lock:
            if self.get(conversation_id, owner_id) is None:
                return False
            del self._load()[conversation_id]
            self._save()
            return True

    def clear(self, owner_id: str | None = None) -> int:
        with self._lock:
            items = self.list(owner_id)
            for item in items:
                del self._load()[item.id]
            self._save()
            return len(items)

    def change_owner(self, old: str, new: str) -> None:
        with self._lock:
            items = self.list(old)
            for item in items:
                item.owner_id = new
            if items:
                self._save()


store = ConversationStore(settings.conversations_file)
