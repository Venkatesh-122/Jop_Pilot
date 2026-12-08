"""GET /users/{user_id}/saved-jobs: the user's shortlist, newest first."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query

from jobpilot.agent.service import UserNotFoundError
from jobpilot.api.deps import SessionDep
from jobpilot.api.errors import ErrorResponse
from jobpilot.api.schemas import SavedJobsResponse
from jobpilot.db.models import User
from jobpilot.repositories.saved_jobs import SavedJobRepository

router = APIRouter(tags=["users"])


@router.get(
    "/users/{user_id}/saved-jobs",
    response_model=SavedJobsResponse,
    responses={404: {"model": ErrorResponse, "description": "Unknown user."}},
)
async def list_saved_jobs(
    user_id: Annotated[int, Path(ge=1)],
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    offset: Annotated[int, Query(ge=0, le=10_000)] = 0,
) -> SavedJobsResponse:
    # Distinguish "no such user" (404) from "no saved jobs yet" (200, empty list).
    if await session.get(User, user_id) is None:
        raise UserNotFoundError(f"user {user_id} does not exist")
    page = await SavedJobRepository(session).list_for_user(user_id, limit=limit, offset=offset)
    return SavedJobsResponse(user_id=user_id, total=page.total, limit=limit, offset=offset, items=page.items)
