"""A user's saved (bookmarked) jobs."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.db.models import Company, Job, SavedJob
from jobpilot.enums import ExperienceLevel, WorkMode


class SavedJobItem(BaseModel):
    job_id: int
    title: str
    company: str
    location_city: str | None
    location_country: str
    work_mode: WorkMode
    experience_level: ExperienceLevel
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    is_active: bool
    saved_at: datetime


class SavedJobPage(BaseModel):
    items: list[SavedJobItem]
    total: int


class SaveOutcome(BaseModel):
    created: bool  # False when the job was already saved
    saved_at: datetime


class SavedJobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def save(self, user_id: int, job_id: int) -> SaveOutcome:
        """Idempotent: saving twice keeps the original row and its timestamp."""
        stmt = (
            pg_insert(SavedJob)
            .values(user_id=user_id, job_id=job_id)
            .on_conflict_do_nothing(index_elements=[SavedJob.user_id, SavedJob.job_id])
            .returning(SavedJob.created_at)
        )
        created_at = (await self._session.execute(stmt)).scalar_one_or_none()
        if created_at is not None:
            return SaveOutcome(created=True, saved_at=created_at)
        existing = await self._session.scalar(
            select(SavedJob.created_at).where(SavedJob.user_id == user_id, SavedJob.job_id == job_id)
        )
        if existing is None:  # deleted between the two statements; vanishingly rare
            raise LookupError(f"saved job ({user_id}, {job_id}) disappeared during save")
        return SaveOutcome(created=False, saved_at=existing)

    async def remove(self, user_id: int, job_id: int) -> None:
        """Idempotent: removing a job that is not saved does nothing."""
        await self._session.execute(
            delete(SavedJob).where(SavedJob.user_id == user_id, SavedJob.job_id == job_id)
        )

    async def list_for_user(self, user_id: int, *, limit: int = 20, offset: int = 0) -> SavedJobPage:
        """Newest first; reads ix_saved_jobs_user_id_created_at in index order."""
        stmt = (
            select(
                Job.id.label("job_id"),
                Job.title,
                Company.name.label("company"),
                Job.location_city,
                Job.location_country,
                Job.work_mode,
                Job.experience_level,
                Job.salary_min,
                Job.salary_max,
                Job.salary_currency,
                Job.is_active,
                SavedJob.created_at.label("saved_at"),
                func.count().over().label("total"),
            )
            .join(Job, Job.id == SavedJob.job_id)
            .join(Company, Company.id == Job.company_id)
            .where(SavedJob.user_id == user_id)
            .order_by(SavedJob.created_at.desc(), Job.id.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self._session.execute(stmt)).mappings().all()
        items = [SavedJobItem(**{k: v for k, v in row.items() if k != "total"}) for row in rows]
        if rows:
            total = int(rows[0]["total"])
        else:
            count = select(func.count()).select_from(SavedJob).where(SavedJob.user_id == user_id)
            total = int(await self._session.scalar(count) or 0)
        return SavedJobPage(items=items, total=total)
