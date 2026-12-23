"""Read and change the user-adjustable settings."""

from fastapi import APIRouter
from pydantic import BaseModel

from schemas.settings import AppSettings, SettingsLimits, SettingsResponse
from routes.auth import CurrentUser
from agents.tools import web_search
from services import app_settings, usage
from services.document_registry import registry
from services.text_splitter import INDEX_VERSION

router = APIRouter(tags=["settings"])


def _response(current: AppSettings, owner_id: str) -> SettingsResponse:
    stale = sum(
        1
        for record in registry.list(owner_id)
        if record.status == "indexed"
        and record.indexed_chunk_size is not None
        and (
            not record.searchable_now
            or (record.indexed_chunk_size, record.indexed_chunk_overlap, record.index_version)
            != (current.chunk_size, current.chunk_overlap, INDEX_VERSION)
        )
    )
    return SettingsResponse(
        top_k=current.top_k,
        chunk_size=current.chunk_size,
        chunk_overlap=current.chunk_overlap,
        web_search=current.web_search,
        web_search_provider=web_search.provider(),
        limits=SettingsLimits(),
        stale_documents=stale,
    )


@router.get("/settings", response_model=SettingsResponse)
def get_settings(user: CurrentUser) -> SettingsResponse:
    return _response(app_settings.get(user.id), user.id)


class Usage(BaseModel):
    limit: int  # requests in 24 hours; 0: no limit
    used: int


@router.get("/usage", response_model=Usage)
def get_usage(user: CurrentUser) -> Usage:
    return Usage(limit=usage.limit_for(user), used=usage.used(user.id))


@router.put("/settings", response_model=SettingsResponse)
def update_settings(new_settings: AppSettings, user: CurrentUser) -> SettingsResponse:
    """Top-k applies to the next question. Chunk settings apply to documents indexed
    from now on; use POST /api/documents/reindex to apply them to existing documents."""
    return _response(app_settings.update(new_settings, user.id), user.id)
