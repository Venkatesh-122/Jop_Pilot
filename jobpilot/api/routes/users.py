"""The demo user, and a user's saved jobs: list, save, remove."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.agent.service import UserNotFoundError
from jobpilot.api.deps import SessionDep
from jobpilot.api.errors import ErrorResponse, JobClosedError, JobNotFoundError
from jobpilot.api.schemas import DemoUserResponse, SavedJobsResponse, SaveJobResponse
from jobpilot.db.models import User
from jobpilot.ingest.loader import DEMO_USER_EMAIL
from jobpilot.repositories.jobs import JobRepository
from jobpilot.repositories.profiles import ProfileRepository
from jobpilot.repositories.saved_jobs import SavedJobRepository

router = APIRouter(tags=["users"])

UserId = Annotated[int, Path(ge=1)]
JobId = Annotated[int, Path(ge=1)]


async def _require_user(session: AsyncSession, user_id: int) -> None:
    if await session.get(User, user_id) is None:
        raise UserNotFoundError(f"user {user_id} does not exist")


@router.get(
    "/demo-user",
    response_model=DemoUserResponse,
    responses={404: {"model": ErrorResponse, "description": "The seed script has not been run."}},
)
async def get_demo_user(session: SessionDep) -> DemoUserResponse:
    """The user the web page acts as. Its id differs per database, so the page asks for it."""
    user = await session.scalar(select(User).where(func.lower(User.email) == DEMO_USER_EMAIL))
    if user is None:
        raise UserNotFoundError("the demo user does not exist; run scripts/seed.py")
    profile = await ProfileRepository(session).get(user.id)
    return DemoUserResponse(
        user_id=user.id, full_name=user.full_name, headline=profile.headline, skills=profile.skills
    )


@router.get(
    "/users/{user_id}/saved-jobs",
    response_model=SavedJobsResponse,
    responses={404: {"model": ErrorResponse, "description": "Unknown user."}},
)
async def list_saved_jobs(
    user_id: UserId,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
    offset: Annotated[int, Query(ge=0, le=10_000)] = 0,
) -> SavedJobsResponse:
    # Distinguish "no such user" (404) from "no saved jobs yet" (200, empty list).
    await _require_user(session, user_id)
    page = await SavedJobRepository(session).list_for_user(user_id, limit=limit, offset=offset)
    return SavedJobsResponse(user_id=user_id, total=page.total, limit=limit, offset=offset, items=page.items)


@router.put(
    "/users/{user_id}/saved-jobs/{job_id}",
    response_model=SaveJobResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Unknown user or job."},
        409: {"model": ErrorResponse, "description": "The job is closed."},
    },
)
async def save_job(user_id: UserId, job_id: JobId, session: SessionDep) -> SaveJobResponse:
    """Save a job. Saving it twice is harmless: the first saved date is kept."""
    await _require_user(session, user_id)
    job = await JobRepository(session).get_brief(job_id)
    if job is None:
        raise JobNotFoundError(f"job {job_id} does not exist")
    if not job.is_active:
        raise JobClosedError(f"job {job_id} is closed")
    outcome = await SavedJobRepository(session).save(user_id, job_id)
    await session.commit()
    return SaveJobResponse(job_id=job_id, already_saved=not outcome.created, saved_at=outcome.saved_at)


@router.delete(
    "/users/{user_id}/saved-jobs/{job_id}",
    status_code=204,
    responses={404: {"model": ErrorResponse, "description": "Unknown user."}},
)
async def remove_saved_job(user_id: UserId, job_id: JobId, session: SessionDep) -> None:
    """Remove a job from the saved list. Removing one that is not there also answers 204."""
    await _require_user(session, user_id)
    await SavedJobRepository(session).remove(user_id, job_id)
    await session.commit()
