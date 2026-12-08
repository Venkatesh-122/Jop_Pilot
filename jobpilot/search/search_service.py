"""The search interface the rest of the application depends on.

Tools and API code import only this module. The Postgres full-text implementation
(`postgres_fts.py`) can later be replaced by hybrid vector search without changing any
caller, because every implementation satisfies the `SearchService` protocol and
accepts and returns these models.

The filter model doubles as the `search_jobs` tool's argument schema (step d), so its
field descriptions are written for the LLM as much as for developers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from jobpilot.enums import EmploymentType, ExperienceLevel, WorkMode

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class SearchFilters(BaseModel):
    """Structured constraints. Every filter narrows the results; an empty list means "any"."""

    model_config = ConfigDict(extra="forbid")

    locations: list[ShortText] = Field(
        default_factory=list,
        max_length=10,
        description=(
            "Cities or countries, e.g. ['Bengaluru', 'India']. A job matches if it is in any of them. "
            "Add 'remote' to also include remote jobs anywhere."
        ),
    )
    work_modes: list[WorkMode] = Field(default_factory=list, description="Allowed work modes.")
    employment_types: list[EmploymentType] = Field(
        default_factory=list, description="Allowed employment types."
    )
    experience_levels: list[ExperienceLevel] = Field(
        default_factory=list, description="Allowed seniority levels."
    )
    years_of_experience: int | None = Field(
        default=None,
        ge=0,
        le=60,
        description="The candidate's years of experience. Keeps jobs whose required range fits them.",
    )
    min_salary: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Minimum acceptable annual salary in salary_currency (e.g. 2000000 for 20 LPA). "
            "Jobs that do not disclose pay are excluded when this is set."
        ),
    )
    salary_currency: str | None = Field(
        default=None,
        pattern=r"^[A-Z]{3}$",
        description="ISO 4217 currency code such as INR, USD, GBP or EUR. Required when min_salary is set.",
    )
    skills: list[ShortText] = Field(
        default_factory=list,
        max_length=10,
        description="Skills the job must require; every listed skill must match.",
    )
    posted_within_days: int | None = Field(
        default=None, ge=1, le=365, description="Only jobs posted within this many days."
    )

    @field_validator("salary_currency", mode="before")
    @classmethod
    def _uppercase_currency(cls, value: Any) -> Any:
        return value.strip().upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _salary_needs_currency(self) -> SearchFilters:
        if self.min_salary is not None and self.salary_currency is None:
            raise ValueError("salary_currency is required when min_salary is set")
        return self


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(
        default=None,
        max_length=200,
        description="Free-text keywords such as job titles or skills, e.g. 'python backend'.",
    )
    filters: SearchFilters = Field(default_factory=SearchFilters)
    # Personalisation: set by the application from the user's profile, never by the LLM.
    # Jobs requiring these skills rank higher; they are not a filter.
    boost_skills: list[ShortText] = Field(default_factory=list, max_length=30)
    limit: int = Field(default=10, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=1000)


class JobSummary(BaseModel):
    """Compact view of a job for result lists (full text comes from get_job_details)."""

    id: int
    title: str
    company: str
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
    posted_at: datetime
    # Kept on the object for logging and debugging, but left out of serialised output:
    # an uncalibrated score would mislead the model and costs tokens in every tool result.
    score: float = Field(exclude=True, description="Relevance score; only comparable within one result set.")


class SearchResults(BaseModel):
    items: list[JobSummary]
    total: int = Field(description="Number of matching jobs across all pages.")
    interpreted_query: str | None = Field(
        default=None, description="How the free-text query was understood, for debugging relevance."
    )


class SearchService(Protocol):
    """Anything that can answer a `SearchRequest`: full-text today, hybrid vector search later."""

    async def search(self, request: SearchRequest) -> SearchResults: ...
