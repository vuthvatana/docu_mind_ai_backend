"""Central application configuration.

All settings come from environment variables (or the backend/.env file).
Business logic should import `settings` from here instead of reading
os.environ directly, so configuration stays in one place.
"""

from contextvars import ContextVar
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

# True while Gemini does the work of an Ollama that cannot be reached (services/backup.py).
on_backup: ContextVar[bool] = ContextVar("on_backup", default=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "DocuMind AI"
    app_version: str = "0.1.0"

    # Which LLM does the work: "ollama" (local, no key needed) or "gemini" (Google API)
    llm_provider: Literal["ollama", "gemini"] = "ollama"

    # Ollama (used when LLM_PROVIDER=ollama)
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_proxy: str = ""  # HTTP proxy for Ollama only; start.sh sets it when Tailscale is used
    ollama_model: str = "qwen3:4b-instruct"  # answers, tools, rewriting and the web agent
    ollama_embedding_model: str = "bge-m3"
    ollama_ocr_model: str = ""  # a vision model such as qwen2.5vl; empty: no OCR of scans
    ollama_context_tokens: int = 16384  # how much text the model reads at once
    ollama_timeout_seconds: int = 300  # local models on a laptop can be slow
    ollama_keep_alive: str = "30m"  # how long Ollama keeps the model in memory
    ollama_think: bool = False  # let "thinking" models reason first: better, but much slower

    # With LLM_PROVIDER=ollama: Gemini answers while Ollama cannot be reached. Questions and
    # passages then go to Google, so it must be switched on (needs GEMINI_API_KEY).
    gemini_backup: bool = False

    # Gemini (used when LLM_PROVIDER=gemini)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.6-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    embedding_batch_size: int = 50  # texts sent to Gemini per request (API max is 100)
    embedding_batch_delay: float = 1.0  # seconds to pause between those requests
    gemini_timeout_seconds: int = 60  # give up on a single Gemini request after this long

    # Web agent, used when the documents do not contain the answer
    web_search: bool = True
    web_agent_model: str = "gemini-3.5-flash-lite"  # it makes several calls, so a fast model
    # General chat: a quick model call decides whether a message needs the web (about 1s)
    intent_check: bool = True
    tavily_api_key: str = ""
    # Long chats: a background model call after each answer summarizes the older messages
    chat_memory: bool = True  # empty: search Wikipedia only

    # With LLM_PROVIDER=ollama: still let Gemini watch YouTube videos (needs GEMINI_API_KEY)
    youtube_with_gemini: bool = False

    # Retrieval and chunking
    top_k: int = 3
    chunk_size: int = 1000
    chunk_overlap: int = 200
    hybrid_search: bool = True  # combine keyword search with the vector search
    # A quick model call picks, from the best candidates of the search, those that answer
    rerank: bool = True
    rerank_candidates: int = 10  # passages the reranker reads per question
    rerank_model: str = "gemini-3.5-flash-lite"  # with Ollama, OLLAMA_MODEL does it

    tools_model: str = "gemini-3.5-flash-lite"  # summaries, quizzes and comparisons

    # Reading scanned PDF pages with Gemini (one call per page)
    ocr_enabled: bool = True
    ocr_model: str = "gemini-3.5-flash-lite"
    ocr_max_pages: int = 50  # per document

    # Uploads
    max_upload_mb: int = 20
    indexing_workers: int = 2  # documents indexed at the same time; the others wait their turn
    # Per account, 0: no limit. They do not apply to the admin, or when accounts are off.
    max_documents_per_user: int = 100
    max_storage_mb_per_user: int = 500
    daily_uploads: int = 100  # in 24 hours; re-indexing everything counts as one

    # CORS (comma-separated)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Accounts. Without them, everyone who can open the app shares the same data.
    auth_enabled: bool = True
    allow_signup: bool = True  # False: nobody can create another account
    daily_limit: int = 0  # requests per user in 24 hours; 0: no limit. The admin can change it
    signups_per_hour: int = 20  # from one address; the Vite proxy makes everyone one address
    # The account that may use the admin dashboard. Create it first: nobody can sign up with this name.
    admin_username: str = ""
    cookie_secure: bool = False  # True when the app is served over https

    # Write questions, answers and web searches to the backend terminal, to find problems
    log_questions: bool = False

    # Storage locations
    data_dir: Path = BASE_DIR / "data"

    @model_validator(mode="after")
    def _check_chunking(self) -> "Settings":
        if self.chunk_size < 100:
            raise ValueError("CHUNK_SIZE must be at least 100")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE")
        if not 1 <= self.embedding_batch_size <= 100:
            raise ValueError("EMBEDDING_BATCH_SIZE must be between 1 and 100")
        if self.embedding_batch_delay < 0:
            raise ValueError("EMBEDDING_BATCH_DELAY must be 0 or more")
        if self.signups_per_hour < 1:
            raise ValueError("SIGNUPS_PER_HOUR must be at least 1 (use ALLOW_SIGNUP=false to close)")
        if not 1 <= self.indexing_workers <= 16:
            raise ValueError("INDEXING_WORKERS must be between 1 and 16")
        if min(self.max_documents_per_user, self.max_storage_mb_per_user, self.daily_uploads) < 0:
            raise ValueError("The upload limits per user must be 0 (no limit) or more")
        if not 1 <= self.rerank_candidates <= 30:
            raise ValueError("RERANK_CANDIDATES must be between 1 and 30")
        if self.gemini_timeout_seconds < 10:  # the API rejects shorter deadlines
            raise ValueError("GEMINI_TIMEOUT_SECONDS must be at least 10")
        return self

    @property
    def registry_file(self) -> Path:
        return self.data_dir / "documents.json"

    @property
    def app_settings_file(self) -> Path:
        return self.data_dir / "app_settings.json"

    @property
    def conversations_file(self) -> Path:
        return self.data_dir / "conversations.json"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def gemini_configured(self) -> bool:
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    @property
    def use_ollama(self) -> bool:
        """Ollama writes the answers. False while Gemini stands in for it."""
        return self.llm_provider == "ollama" and not on_backup.get()

    @property
    def embeds_with_ollama(self) -> bool:
        """The search index is made with Ollama. This does not change during a backup."""
        return self.llm_provider == "ollama"

    @property
    def can_watch_videos(self) -> bool:
        """Only Gemini can watch a video; a local model gets its title and description."""
        return self.gemini_configured if self.use_ollama and self.youtube_with_gemini else not self.use_ollama

    @property
    def llm_configured(self) -> bool:
        """Ready to call the model. A local Ollama needs no key."""
        return True if self.use_ollama else self.gemini_configured

    @property
    def answer_model(self) -> str:
        return self.ollama_model if self.use_ollama else self.gemini_model

    @property
    def active_embedding_model(self) -> str:
        return self.ollama_embedding_model if self.embeds_with_ollama else self.embedding_model

    @property
    def active_embedding_dimensions(self) -> int:
        """0 means the model's own size (Ollama models cannot shorten their vectors)."""
        return 0 if self.embeds_with_ollama else self.embedding_dimensions

    @property
    def ocr_available(self) -> bool:
        return self.ocr_enabled and (bool(self.ollama_ocr_model) if self.use_ollama else True)

    def model_for(self, gemini_model: str) -> str:
        """The model to call: the given Gemini one, or the single local model."""
        return self.ollama_model if self.use_ollama else gemini_model

    def ensure_directories(self) -> None:
        """Create the folders used for uploaded files and the vector database."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
