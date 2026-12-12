"""GET /jobs/{job_id}: one job posting in full. The web page builds its job cards from it."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path

from jobpilot.api.deps import SessionDep
from jobpilot.api.errors import ErrorResponse, JobNotFoundError
from jobpilot.repositories.jobs import JobDetails, JobRepository

router = APIRouter(tags=["jobs"])


@router.get(
    "/jobs/{job_id}",
    response_model=JobDetails,
    responses={404: {"model": ErrorResponse, "description": "Unknown job."}},
)
async def get_job(job_id: Annotated[int, Path(ge=1)], session: SessionDep) -> JobDetails:
    details = await JobRepository(session).get_details(job_id)
    if details is None:
        raise JobNotFoundError(f"job {job_id} does not exist")
    return details
