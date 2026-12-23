"""The summary of the user that general chat reads (Settings > About you)."""

from fastapi import APIRouter, HTTPException

from agents.profile import profile_agent
from routes.auth import CurrentUser
from schemas.profile import Profile, ProfileDraft
from services import backup, usage, user_profile
from services.conversation_store import store
from services.errors import GeminiServiceError

router = APIRouter(prefix="/profile", tags=["about the user"])


@router.get("", response_model=Profile)
def get_profile(user: CurrentUser) -> Profile:
    return user_profile.get(user.id)


@router.put("", response_model=Profile)
def save_profile(profile: Profile, user: CurrentUser) -> Profile:
    """Save the summary. An empty one deletes it."""
    return user_profile.save(profile, user.id)


@router.post("/draft", response_model=ProfileDraft)
def draft_profile(user: CurrentUser) -> ProfileDraft:
    """Let the profile agent write a summary from the user's chats. It is not saved."""
    try:
        with usage.counted(user), backup.when_needed():
            summary = profile_agent.write_summary(
                store.list(user.id), user_profile.get(user.id).summary
            )
    except GeminiServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return ProfileDraft(summary=summary)
