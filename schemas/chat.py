from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(max_length=2000)
    # Optional override; defaults to the "top-k" value in Settings.
    top_k: int | None = Field(default=None, ge=1, le=10)
    # Continue an existing conversation. Omit to start a new one.
    conversation_id: str | None = Field(default=None, max_length=64)
    # Replace the last answer in the conversation instead of adding a new question.
    regenerate: bool = False
    # Only search these documents. Omit (or send an empty list) to search all of them.
    document_ids: list[str] | None = Field(default=None, max_length=200)
    # "documents": answer from the user's documents (and the web). "general": talk to the
    # model directly, without documents (agents/general_chat/general_chat.py).
    mode: Literal["documents", "general"] = "documents"
    # Continue the last answer of the conversation, which the user stopped. Send the question
    # it answers as `message`. The mode of the stopped answer is kept.
    resume: bool = False
    # Streaming only: an id chosen by the browser, so POST /chat/stop/{stream_id} can stop it.
    stream_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Please enter a question.")
        return value


class SourceReference(BaseModel):
    """A passage from a document that supports (or was used for) an answer."""

    index: int  # matches the [n] citation in the answer text
    document_id: str
    filename: str
    page: int | None = None  # None for TXT files
    excerpt: str
    score: float  # similarity to the question, 0-1


class WebSourceReference(BaseModel):
    """A web page that an answer from the web agent cites."""

    index: int  # matches the [n] citation in the answer text
    title: str
    url: str
    snippet: str


class FileOffer(BaseModel):
    """The user asked for an answer as a file: the app shows a button that downloads it."""

    format: Literal["docx", "pdf", "md"]
    message_id: str | None = None  # the answer to save; None: the answer that has this offer


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str  # id of the saved assistant message
    created_at: str
    answer: str
    answered: bool  # False when the documents do not contain the answer
    sources: list[SourceReference]  # passages the answer cites (empty if it cites none)
    retrieved: list[SourceReference]  # every passage that was searched and sent to Gemini
    search_query: str | None = None  # the complete question searched for a follow-up
    question: str | None = None  # the message as a correct sentence, if it had mistakes
    # "web": the web agent answered. "general": general chat mode, without the documents.
    origin: Literal["documents", "web", "general"] = "documents"
    web_sources: list[WebSourceReference] = []  # pages a web answer cites
    stopped: bool = False  # the user pressed Stop: `answer` is the part written until then
    file: FileOffer | None = None
    backup: bool = False  # Gemini answered, because Ollama could not be reached
    model: str


class ChatMessageOut(BaseModel):
    """One saved message in a conversation."""

    id: str
    role: Literal["user", "assistant"]
    content: str
    answered: bool = True
    sources: list[SourceReference] = []
    retrieved: list[SourceReference] = []
    search_query: str | None = None
    question: str | None = None
    origin: Literal["documents", "web", "general"] = "documents"
    web_sources: list[WebSourceReference] = []
    stopped: bool = False
    feedback: Literal["up", "down"] | None = None  # the user's rating of an answer
    suggestions: list[str] | None = None  # what to ask next; None: not made yet
    file: FileOffer | None = None
    backup: bool = False  # Gemini answered, because Ollama could not be reached
    created_at: str


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    pinned: bool = False  # kept at the top of the list


class ConversationDetail(ConversationSummary):
    messages: list[ChatMessageOut]


class HistoryResponse(BaseModel):
    conversations: list[ConversationSummary]


class ConversationUpdate(BaseModel):
    """What to change. Anything left out stays as it is."""

    title: str | None = Field(default=None, max_length=200)
    pinned: bool | None = None

    @field_validator("title")
    @classmethod
    def _clean(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        if not value:
            raise ValueError("Please enter a name.")
        if len(value) > 100:
            raise ValueError("The name can have at most 100 characters.")
        return value


class Feedback(BaseModel):
    """The rating of an answer. null takes it back."""

    feedback: Literal["up", "down"] | None


class Suggestions(BaseModel):
    questions: list[str]


class DeleteConversationResponse(BaseModel):
    id: str
    deleted: bool


class StopResponse(BaseModel):
    stopped: bool  # False: nothing with this id was running (it may have just finished)


class ClearHistoryResponse(BaseModel):
    deleted: int
