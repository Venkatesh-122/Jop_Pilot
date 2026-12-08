"""Write cleaned job records to Postgres, idempotently.

Running the load twice with the same file leaves the database in the same state:
  * companies upsert on lower(name), skills on slug, jobs on external_id
    (INSERT ... ON CONFLICT DO UPDATE), so re-runs update rows instead of duplicating them;
  * each loaded job's skill links are replaced, so a skill removed from a posting disappears.

All functions run inside the caller's transaction: the seed script wraps the whole
load in one transaction, so a failure part-way leaves the database untouched.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Final, TypeVar

from sqlalchemy import Boolean, delete, func, insert, literal_column, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from jobpilot.db.models import Company, Job, Profile, Skill, User, job_skills
from jobpilot.enums import WorkMode
from jobpilot.ingest.job_csv import CompanyRecord, JobRecord, canonical_companies, canonical_skills
from jobpilot.text import normalize_key

# A multi-row INSERT sends one bind parameter per cell, and asyncpg allows at most
# 32,767 per statement. 500 rows x ~17 job columns stays well inside that limit.
JOB_BATCH_SIZE: Final = 500
LINK_BATCH_SIZE: Final = 5_000  # job_skills rows have 2 columns

# Arbitrary constant naming "the job loader" for pg_advisory_xact_lock: two loads started
# at once run one after the other instead of interleaving their deletes and inserts.
LOADER_LOCK_KEY: Final = 7_340_001

JOB_UPDATABLE_COLUMNS: Final = (
    "company_id",
    "title",
    "description",
    "location_city",
    "location_country",
    "work_mode",
    "employment_type",
    "experience_level",
    "min_experience_years",
    "max_experience_years",
    "salary_min",
    "salary_max",
    "salary_currency",
    "apply_url",
    "posted_at",
    "is_active",
)

DEMO_USER_EMAIL: Final = "demo@jobpilot.example"

T = TypeVar("T")


@dataclass(frozen=True)
class LoadStats:
    companies: int
    skills: int
    jobs_inserted: int
    jobs_updated: int
    job_skill_links: int


def _chunks(items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


async def _upsert_companies(session: AsyncSession, companies: dict[str, CompanyRecord]) -> dict[str, int]:
    """Return {normalised company name: company id}."""
    rows = [
        {"name": c.name, "industry": c.industry, "size_range": c.size_range, "website": c.website}
        for c in companies.values()
    ]
    ids: dict[str, int] = {}
    for batch in _chunks(rows, JOB_BATCH_SIZE):
        insert_stmt = pg_insert(Company).values(list(batch))
        excluded = insert_stmt.excluded
        upsert = insert_stmt.on_conflict_do_update(
            # Matches the unique expression index uq_companies_name_lower.
            index_elements=[func.lower(Company.name)],
            set_={
                "name": excluded["name"],
                # Keep what we already know when the new file leaves a field empty.
                "industry": func.coalesce(excluded["industry"], Company.industry),
                "size_range": func.coalesce(excluded["size_range"], Company.size_range),
                "website": func.coalesce(excluded["website"], Company.website),
                "updated_at": func.now(),
            },
        ).returning(Company.id, Company.name)
        for company_id, name in (await session.execute(upsert)).all():
            ids[normalize_key(name)] = company_id
    return ids


async def _upsert_skills(session: AsyncSession, skills: dict[str, str]) -> dict[str, int]:
    """Return {skill slug: skill id}. DO UPDATE (not DO NOTHING) so RETURNING includes existing rows."""
    rows = [{"slug": slug, "name": name} for slug, name in skills.items()]
    ids: dict[str, int] = {}
    for batch in _chunks(rows, LINK_BATCH_SIZE):
        insert_stmt = pg_insert(Skill).values(list(batch))
        upsert = insert_stmt.on_conflict_do_update(
            index_elements=[Skill.slug], set_={"name": insert_stmt.excluded["name"]}
        ).returning(Skill.id, Skill.slug)
        for skill_id, slug in (await session.execute(upsert)).all():
            ids[slug] = skill_id
    return ids


def _job_row(record: JobRecord, company_id: int) -> dict[str, Any]:
    return {
        "external_id": record.external_id,
        "company_id": company_id,
        "title": record.title,
        "description": record.description,
        "location_city": record.location_city,
        "location_country": record.location_country,
        "work_mode": record.work_mode,
        "employment_type": record.employment_type,
        "experience_level": record.experience_level,
        "min_experience_years": record.min_experience_years,
        "max_experience_years": record.max_experience_years,
        "salary_min": record.salary_min,
        "salary_max": record.salary_max,
        "salary_currency": record.salary_currency,
        "apply_url": record.apply_url,
        "posted_at": record.posted_at,
        "is_active": True,  # a posting present in the feed is open, even if it was closed before
    }


async def _upsert_jobs(
    session: AsyncSession, records: Sequence[JobRecord], company_ids: dict[str, int]
) -> tuple[dict[str, int], int]:
    """Return ({external_id: job id}, number of newly inserted jobs)."""
    rows = [_job_row(r, company_ids[normalize_key(r.company_name)]) for r in records]
    ids: dict[str, int] = {}
    inserted = 0
    for batch in _chunks(rows, JOB_BATCH_SIZE):
        insert_stmt = pg_insert(Job).values(list(batch))
        excluded = insert_stmt.excluded
        upsert = insert_stmt.on_conflict_do_update(
            index_elements=[Job.external_id],
            # ORM `onupdate` hooks do not run for ON CONFLICT, so updated_at is set explicitly.
            set_={**{column: excluded[column] for column in JOB_UPDATABLE_COLUMNS}, "updated_at": func.now()},
        ).returning(
            Job.id,
            Job.external_id,
            # xmax is 0 for a freshly inserted row version and non-zero for one written by
            # the DO UPDATE branch: the standard Postgres way to tell inserts from updates.
            literal_column("xmax = 0", type_=Boolean).label("was_inserted"),
        )
        for job_id, external_id, was_inserted in (await session.execute(upsert)).all():
            ids[external_id] = job_id
            inserted += int(was_inserted)
    return ids, inserted


async def _replace_job_skills(
    session: AsyncSession,
    records: Sequence[JobRecord],
    job_ids: dict[str, int],
    skill_ids: dict[str, int],
) -> int:
    loaded_job_ids = list(job_ids.values())
    for id_batch in _chunks(loaded_job_ids, LINK_BATCH_SIZE):
        await session.execute(delete(job_skills).where(job_skills.c.job_id.in_(id_batch)))
    links = [
        {"job_id": job_ids[record.external_id], "skill_id": skill_ids[normalize_key(skill)]}
        for record in records
        for skill in record.skills
    ]
    for link_batch in _chunks(links, LINK_BATCH_SIZE):
        await session.execute(insert(job_skills), list(link_batch))
    return len(links)


async def load_jobs(session: AsyncSession, records: Sequence[JobRecord]) -> LoadStats:
    """Upsert companies, skills, jobs and job-skill links for `records`."""
    await session.execute(select(func.pg_advisory_xact_lock(LOADER_LOCK_KEY)))
    company_ids = await _upsert_companies(session, canonical_companies(records))
    skill_ids = await _upsert_skills(session, canonical_skills(records))
    job_ids, inserted = await _upsert_jobs(session, records, company_ids)
    links = await _replace_job_skills(session, records, job_ids, skill_ids)
    return LoadStats(
        companies=len(company_ids),
        skills=len(skill_ids),
        jobs_inserted=inserted,
        jobs_updated=len(job_ids) - inserted,
        job_skill_links=links,
    )


async def ensure_demo_user(session: AsyncSession) -> int:
    """Create the demo user and a starter profile if missing, and return the user's id.

    An existing profile is never overwritten: it is the agent's long-term memory, and
    re-running the seed must not erase preferences learned in earlier conversations.
    """
    user_stmt = (
        pg_insert(User)
        .values(email=DEMO_USER_EMAIL, full_name="Demo User")
        .on_conflict_do_nothing(index_elements=[func.lower(User.email)])
        .returning(User.id)
    )
    user_id = (await session.execute(user_stmt)).scalar_one_or_none()
    if user_id is None:  # already existed: DO NOTHING returns no row
        user_id = (
            await session.execute(select(User.id).where(func.lower(User.email) == DEMO_USER_EMAIL))
        ).scalar_one()

    profile_stmt = (
        pg_insert(Profile)
        .values(
            user_id=user_id,
            headline="Backend developer with one year of Python experience",
            years_experience=1,
            desired_titles=["Backend Engineer", "AI Engineer"],
            preferred_locations=["Bengaluru", "Hyderabad"],
            preferred_work_modes=[WorkMode.HYBRID.value, WorkMode.REMOTE.value],
            skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
            min_salary=1_200_000,
            salary_currency="INR",
        )
        .on_conflict_do_nothing(index_elements=[Profile.user_id])
    )
    await session.execute(profile_stmt)
    return user_id
