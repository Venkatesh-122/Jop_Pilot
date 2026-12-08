"""The hand-made dataset the integration tests run against.

Eight jobs: few enough that every expected search result can be checked against this
table by eye. Loaded once per test run through the real loader (`load_jobs`), so the
seed path is exercised too. Dates are relative to NOW, the clock the tests give search.

| external id  | title                       | company     | where              | mode   | level      | years | annual salary   | posted     | skills                          |
|--------------|-----------------------------|-------------|--------------------|--------|------------|-------|-----------------|------------|---------------------------------|
| T-PY-BLR     | Python Backend Engineer     | Kitepay     | Bengaluru, India   | hybrid | entry      | 0-2   | 10-16 lakh INR  | 3 days ago | Python, FastAPI, PostgreSQL     |
| T-PY-REMOTE  | Backend Developer (Python)  | Nimbus Labs | India              | remote | mid        | 2-5   | 18-26 lakh INR  | 11 days    | Python, Django, AWS             |
| T-ML-HYD     | Machine Learning Engineer   | Cortex AI   | Hyderabad, India   | onsite | mid        | 2-4   | 20-30 lakh INR  | 6 days     | Python, PyTorch, Machine Learning |
| T-FE-PUNE    | Frontend Developer          | Pixelcraft  | Pune, India        | hybrid | entry      | 0-2   | 6-9 lakh INR    | 21 days    | JavaScript, React, TypeScript   |
| T-DEVOPS-BLR | DevOps Engineer             | Kitepay     | Bengaluru, India   | onsite | senior     | 5+    | not disclosed   | 2 days     | Kubernetes, Docker, AWS         |
| T-GO-BERLIN  | Go Backend Engineer         | Stackwise   | Berlin, Germany    | hybrid | mid        | 3-6   | 60-80k EUR      | 16 days    | Go, PostgreSQL, Kubernetes      |
| T-INTERN-BLR | Software Engineering Intern | Nimbus Labs | Bengaluru, India   | onsite | internship | 0-0   | 4.8 lakh INR    | 5 days     | Python, Git                     |
| T-CLOSED     | Senior Python Engineer      | Cortex AI   | Bengaluru, India   | hybrid | senior     | 5-8   | 30-40 lakh INR  | 4 days     | Python, FastAPI  (closed)       |

Each description is "<title> at <company>. You will work with <skills>.", so skills are
searchable as text too, with a lower weight than the title.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Final

from jobpilot.enums import EmploymentType, ExperienceLevel, WorkMode
from jobpilot.ingest.job_csv import JobRecord

NOW: Final = datetime(2026, 12, 1, tzinfo=UTC)
OTHER_USER_EMAIL: Final = "other@jobpilot.example"
CLOSED_JOBS: Final = ("T-CLOSED",)


def _job(
    external_id: str,
    title: str,
    company: str,
    *,
    city: str | None,
    mode: WorkMode,
    level: ExperienceLevel,
    years: tuple[int, int | None],
    salary: tuple[int, int, str] | None,
    skills: tuple[str, ...],
    days_ago: int,
    country: str = "India",
    employment: EmploymentType = EmploymentType.FULL_TIME,
) -> JobRecord:
    salary_min, salary_max, currency = salary if salary is not None else (None, None, None)
    return JobRecord(
        external_id=external_id,
        title=title,
        company_name=company,
        location_city=city,
        location_country=country,
        work_mode=mode,
        employment_type=employment,
        experience_level=level,
        min_experience_years=years[0],
        max_experience_years=years[1],
        salary_min=salary_min,
        salary_max=salary_max,
        salary_currency=currency,
        skills=skills,
        description=f"{title} at {company}. You will work with {', '.join(skills)}.",
        posted_at=NOW - timedelta(days=days_ago),
        apply_url=f"https://jobs.example/{external_id.lower()}",
    )


JOB_RECORDS: Final = (
    _job(
        "T-PY-BLR",
        "Python Backend Engineer",
        "Kitepay",
        city="Bengaluru",
        mode=WorkMode.HYBRID,
        level=ExperienceLevel.ENTRY,
        years=(0, 2),
        salary=(1_000_000, 1_600_000, "INR"),
        skills=("Python", "FastAPI", "PostgreSQL"),
        days_ago=3,
    ),
    _job(
        "T-PY-REMOTE",
        "Backend Developer (Python)",
        "Nimbus Labs",
        city=None,
        mode=WorkMode.REMOTE,
        level=ExperienceLevel.MID,
        years=(2, 5),
        salary=(1_800_000, 2_600_000, "INR"),
        skills=("Python", "Django", "AWS"),
        days_ago=11,
    ),
    _job(
        "T-ML-HYD",
        "Machine Learning Engineer",
        "Cortex AI",
        city="Hyderabad",
        mode=WorkMode.ONSITE,
        level=ExperienceLevel.MID,
        years=(2, 4),
        salary=(2_000_000, 3_000_000, "INR"),
        skills=("Python", "PyTorch", "Machine Learning"),
        days_ago=6,
    ),
    _job(
        "T-FE-PUNE",
        "Frontend Developer",
        "Pixelcraft",
        city="Pune",
        mode=WorkMode.HYBRID,
        level=ExperienceLevel.ENTRY,
        years=(0, 2),
        salary=(600_000, 900_000, "INR"),
        skills=("JavaScript", "React", "TypeScript"),
        days_ago=21,
    ),
    _job(
        "T-DEVOPS-BLR",
        "DevOps Engineer",
        "Kitepay",
        city="Bengaluru",
        mode=WorkMode.ONSITE,
        level=ExperienceLevel.SENIOR,
        years=(5, None),
        salary=None,
        skills=("Kubernetes", "Docker", "AWS"),
        days_ago=2,
    ),
    _job(
        "T-GO-BERLIN",
        "Go Backend Engineer",
        "Stackwise",
        city="Berlin",
        country="Germany",
        mode=WorkMode.HYBRID,
        level=ExperienceLevel.MID,
        years=(3, 6),
        salary=(60_000, 80_000, "EUR"),
        skills=("Go", "PostgreSQL", "Kubernetes"),
        days_ago=16,
    ),
    _job(
        "T-INTERN-BLR",
        "Software Engineering Intern",
        "Nimbus Labs",
        city="Bengaluru",
        mode=WorkMode.ONSITE,
        level=ExperienceLevel.INTERNSHIP,
        employment=EmploymentType.INTERNSHIP,
        years=(0, 0),
        salary=(480_000, 480_000, "INR"),
        skills=("Python", "Git"),
        days_ago=5,
    ),
    _job(
        "T-CLOSED",
        "Senior Python Engineer",
        "Cortex AI",
        city="Bengaluru",
        mode=WorkMode.HYBRID,
        level=ExperienceLevel.SENIOR,
        years=(5, 8),
        salary=(3_000_000, 4_000_000, "INR"),
        skills=("Python", "FastAPI"),
        days_ago=4,
    ),
)

ACTIVE_JOB_COUNT: Final = len(JOB_RECORDS) - len(CLOSED_JOBS)


@dataclass(frozen=True)
class Dataset:
    """The ids the database assigned while the dataset was loaded."""

    job_ids: dict[str, int]  # external id -> jobs.id
    user_id: int  # the demo user, with the starter profile from ensure_demo_user
    other_user_id: int  # a second user, without a profile

    def job_id(self, external_id: str) -> int:
        return self.job_ids[external_id]

    def names(self, job_ids: Iterable[int]) -> list[str]:
        """External ids for database ids, in the same order, for readable assertions."""
        by_id = {job_id: name for name, job_id in self.job_ids.items()}
        return [by_id[job_id] for job_id in job_ids]
