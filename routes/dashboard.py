"""The dashboard: counts of the user's documents, questions, answers and ratings."""

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from routes.auth import CurrentUser
from schemas.dashboard import DashboardResponse
from services import dashboard

router = APIRouter(tags=["dashboard"])

PERIODS = (7, 30, 90)  # the periods the page offers, in days


@router.get("/dashboard", response_model=DashboardResponse)
def get_dashboard(
    user: CurrentUser,
    days: int = 30,
    # The browser's offset from UTC in minutes (Cambodia: 420), so days start at local midnight.
    utc_offset: Annotated[int, Query(ge=-14 * 60, le=14 * 60)] = 0,
) -> DashboardResponse:
    if days not in PERIODS:
        raise HTTPException(status_code=422, detail="days must be 7, 30 or 90.")
    return dashboard.build(user.id, days, utc_offset)
