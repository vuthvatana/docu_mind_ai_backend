from typing import Literal

from pydantic import BaseModel, Field, model_validator

from config import settings as env

# Allowed ranges. They are also sent to the frontend so both sides agree.
TOP_K_MIN, TOP_K_MAX = 1, 10
CHUNK_SIZE_MIN, CHUNK_SIZE_MAX = 200, 4000
MAX_OVERLAP_RATIO = 0.5


class AppSettings(BaseModel):
    """Settings the user can change from the Settings page."""

    top_k: int = Field(ge=TOP_K_MIN, le=TOP_K_MAX)
    chunk_size: int = Field(ge=CHUNK_SIZE_MIN, le=CHUNK_SIZE_MAX)
    chunk_overlap: int = Field(ge=0)
    # Let the web agent answer when the documents do not. Optional, so settings files
    # saved before this existed still load.
    web_search: bool = Field(default_factory=lambda: env.web_search)

    @model_validator(mode="after")
    def _check_overlap(self) -> "AppSettings":
        if self.chunk_overlap > int(self.chunk_size * MAX_OVERLAP_RATIO):
            raise ValueError("Chunk overlap can be at most half of the chunk size.")
        return self


class SettingsLimits(BaseModel):
    top_k_min: int = TOP_K_MIN
    top_k_max: int = TOP_K_MAX
    chunk_size_min: int = CHUNK_SIZE_MIN
    chunk_size_max: int = CHUNK_SIZE_MAX
    max_overlap_ratio: float = MAX_OVERLAP_RATIO


class SettingsResponse(BaseModel):
    top_k: int
    chunk_size: int
    chunk_overlap: int
    web_search: bool
    web_search_provider: Literal["tavily", "wikipedia"]
    limits: SettingsLimits
    # Indexed documents that were split with different chunk settings than the current ones.
    stale_documents: int
