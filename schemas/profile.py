from pydantic import BaseModel, Field, field_validator

SUMMARY_MAX_CHARS = 2000


class Profile(BaseModel):
    """What the chat knows about the user. Written by the profile agent or the user."""

    summary: str = Field(default="", max_length=SUMMARY_MAX_CHARS)
    enabled: bool = True  # False: keep the summary, but do not use it in answers

    @field_validator("summary")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()


class ProfileDraft(BaseModel):
    """A summary the agent wrote. It is not saved yet."""

    summary: str
