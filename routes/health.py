from datetime import datetime, timezone

from fastapi import APIRouter

from config import settings
from schemas.health import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Report that the backend is running and whether Gemini is configured."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        gemini_configured=settings.llm_configured,
        llm_provider=settings.llm_provider,
        gemini_model=settings.answer_model,
        embedding_model=settings.active_embedding_model,
        timestamp=datetime.now(timezone.utc),
    )
