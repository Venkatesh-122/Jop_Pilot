"""Read access to single job postings (lists of jobs come from the SearchService)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload, selectinload

from jobpilot.db.models import Company, Job
from jobpilot.enums import EmploymentType, ExperienceLevel, WorkMode


class CompanyInfo(BaseModel):
    name: str
    industry: str | None
    size_range: str | None
    website: str | None


class JobBrief(BaseModel):
    id: int
    title: str
    company: str
    is_active: bool


class JobDetails(BaseModel):
    """Everything about one posting, including the full description."""

    id: int
    title: str
    company: CompanyInfo
    location_city: str | None
    location_country: str
    work_mode: WorkMode
    employment_type: EmploymentType
    experience_level: ExperienceLevel
    min_experience_years: int
    max_experience_years: int | None
    salary_min: int | None
    salary_max: int | None
    salary_currency: str | None
    skills: list[str]
    description: str
    apply_url: str | None
    posted_at: datetime
    is_active: bool

    def referenced_job_ids(self) -> list[int]:
        return [self.id]


class JobRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_details(self, job_id: int) -> JobDetails | None:
        """Load a job with its company (joined, many-to-one) and skills (second query, one-to-many)."""
        stmt = select(Job).options(joinedload(Job.company), selectinload(Job.skills)).where(Job.id == job_id)
        job = (await self._session.execute(stmt)).unique().scalar_one_or_none()
        if job is None:
            return None
        return JobDetails(
            id=job.id,
            title=job.title,
            company=CompanyInfo(
                name=job.company.name,
                industry=job.company.industry,
                size_range=job.company.size_range,
                website=job.company.website,
            ),
            location_city=job.location_city,
            location_country=job.location_country,
            work_mode=job.work_mode,
            employment_type=job.employment_type,
            experience_level=job.experience_level,
            min_experience_years=job.min_experience_years,
            max_experience_years=job.max_experience_years,
            salary_min=job.salary_min,
            salary_max=job.salary_max,
            salary_currency=job.salary_currency,
            skills=sorted(skill.name for skill in job.skills),
            description=job.description,
            apply_url=job.apply_url,
            posted_at=job.posted_at,
            is_active=job.is_active,
        )

    async def get_brief(self, job_id: int) -> JobBrief | None:
        """Title, company and open/closed state: enough to confirm an action on a job."""
        stmt = (
            select(Job.id, Job.title, Company.name.label("company"), Job.is_active)
            .join(Company, Company.id == Job.company_id)
            .where(Job.id == job_id)
        )
        row = (await self._session.execute(stmt)).mappings().one_or_none()
        return JobBrief(**row) if row else None
