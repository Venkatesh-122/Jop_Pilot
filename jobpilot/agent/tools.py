"""The agent's five tools: argument models (= JSON schemas), handlers and descriptions.

Descriptions are instructions to the model: when to call the tool, what the fields mean,
and what the result contains. They are part of the prompt, so they are written with
the same care as the system prompt.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from jobpilot.agent.tool_registry import ToolContext, ToolError, ToolRegistry, ToolSpec, UserScopedArgs
from jobpilot.enums import ToolCallStatus, WorkMode
from jobpilot.repositories.jobs import JobDetails, JobRepository
from jobpilot.repositories.profiles import ProfileRepository, ProfileView
from jobpilot.repositories.saved_jobs import SavedJobItem, SavedJobRepository
from jobpilot.search.search_service import JobSummary, SearchFilters, SearchRequest, ShortText

MAX_BOOST_SKILLS: Final = 30

PreferenceValue = Annotated[str, StringConstraints(max_length=200)] | int | float | bool | None


# --------------------------------------------------------------------------- search_jobs


class SearchJobsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = Field(
        default=None,
        max_length=200,
        description=(
            "Keywords: job titles, skills or domains, e.g. 'python backend' or 'machine learning'. "
            "Omit to browse by filters only."
        ),
    )
    filters: SearchFilters = Field(
        default_factory=SearchFilters,
        description=(
            "Structured constraints. Only set filters the user asked for or that come from their profile."
        ),
    )
    limit: int = Field(default=5, ge=1, le=10, description="How many jobs to return.")

    @field_validator("filters", mode="before")
    @classmethod
    def _null_means_no_filters(cls, value: Any) -> Any:
        return {} if value is None else value


class SearchJobsResult(BaseModel):
    total: int = Field(description="Matching jobs in total; only `returned` of them are listed.")
    returned: int
    jobs: list[JobSummary]
    hint: str | None = None

    def referenced_job_ids(self) -> list[int]:
        return [job.id for job in self.jobs]


async def search_jobs(args: SearchJobsArgs, ctx: ToolContext) -> SearchJobsResult:
    profile = await ProfileRepository(ctx.session).get(ctx.user_id)
    request = SearchRequest(
        query=args.query,
        filters=args.filters,
        boost_skills=profile.skills[
            :MAX_BOOST_SKILLS
        ],  # personalisation comes from stored data, not the model
        limit=args.limit,
    )
    results = await ctx.search.search(request)
    hint = None
    if results.total == 0:
        hint = (
            "No jobs matched. Retry with fewer filters or broader keywords, "
            "or ask the user which constraint matters least."
        )
    return SearchJobsResult(total=results.total, returned=len(results.items), jobs=results.items, hint=hint)


# --------------------------------------------------------------------------- get_job_details


class GetJobDetailsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: int = Field(ge=1, description="A job id taken from search_jobs or list_saved_jobs results.")


async def get_job_details(args: GetJobDetailsArgs, ctx: ToolContext) -> JobDetails:
    details = await JobRepository(ctx.session).get_details(args.job_id)
    if details is None:
        raise ToolError("not_found", f"No job has id {args.job_id}. Use an id from search_jobs results.")
    return details


# --------------------------------------------------------------------------- save_job


class SaveJobArgs(UserScopedArgs):
    model_config = ConfigDict(extra="forbid")

    job_id: int = Field(ge=1, description="The id of the job to save.")


class SaveJobResult(BaseModel):
    job_id: int
    title: str
    company: str
    already_saved: bool
    saved_at: datetime

    def referenced_job_ids(self) -> list[int]:
        return [self.job_id]


async def save_job(args: SaveJobArgs, ctx: ToolContext) -> SaveJobResult:
    job = await JobRepository(ctx.session).get_brief(args.job_id)
    if job is None:
        raise ToolError("not_found", f"No job has id {args.job_id}. Use an id from search_jobs results.")
    if not job.is_active:
        raise ToolError("job_closed", f"Job {args.job_id} ({job.title}) is closed, so it cannot be saved.")
    outcome = await SavedJobRepository(ctx.session).save(ctx.user_id, args.job_id)
    return SaveJobResult(
        job_id=job.id,
        title=job.title,
        company=job.company,
        already_saved=not outcome.created,
        saved_at=outcome.saved_at,
    )


# --------------------------------------------------------------------------- list_saved_jobs


class ListSavedJobsArgs(UserScopedArgs):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=20, ge=1, le=50, description="How many saved jobs to return, newest first.")


class ListSavedJobsResult(BaseModel):
    total: int
    returned: int
    jobs: list[SavedJobItem]

    def referenced_job_ids(self) -> list[int]:
        return [job.job_id for job in self.jobs]


async def list_saved_jobs(args: ListSavedJobsArgs, ctx: ToolContext) -> ListSavedJobsResult:
    page = await SavedJobRepository(ctx.session).list_for_user(ctx.user_id, limit=args.limit)
    return ListSavedJobsResult(total=page.total, returned=len(page.items), jobs=page.items)


# --------------------------------------------------------------------------- update_profile


class ProfileFields(BaseModel):
    """Only the fields that change. A list replaces the stored list; null clears a field."""

    model_config = ConfigDict(extra="forbid")

    headline: str | None = Field(default=None, max_length=200, description="One-line summary of the user.")
    years_experience: int | None = Field(default=None, ge=0, le=60)
    desired_titles: list[ShortText] | None = Field(default=None, max_length=10)
    preferred_locations: list[ShortText] | None = Field(default=None, max_length=10)
    preferred_work_modes: list[WorkMode] | None = None
    skills: list[ShortText] | None = Field(default=None, max_length=50)
    min_salary: int | None = Field(default=None, ge=0, description="Minimum acceptable annual salary.")
    salary_currency: str | None = Field(
        default=None, pattern=r"^[A-Z]{3}$", description="ISO 4217 code, e.g. INR."
    )
    extra_preferences: dict[str, PreferenceValue] | None = Field(
        default=None,
        max_length=20,
        description=(
            "Other lasting preferences as short key/value pairs, e.g. "
            "{'company_size': 'startup', 'needs_visa_sponsorship': true}. Merged into the stored ones; "
            "a null value removes that key."
        ),
    )

    @model_validator(mode="after")
    def _at_least_one_field(self) -> ProfileFields:
        if not self.model_fields_set:
            raise ValueError("provide at least one field to update")
        return self


class UpdateProfileArgs(UserScopedArgs):
    model_config = ConfigDict(extra="forbid")

    fields: ProfileFields


class UpdateProfileResult(BaseModel):
    updated_fields: list[str]
    profile: ProfileView


async def update_profile(args: UpdateProfileArgs, ctx: ToolContext) -> UpdateProfileResult:
    # exclude_unset keeps "not mentioned" (leave alone) apart from an explicit null (clear).
    patch = args.fields.model_dump(mode="json", exclude_unset=True)
    repository = ProfileRepository(ctx.session)
    current = await repository.get(ctx.user_id)
    min_salary = patch.get("min_salary", current.min_salary)
    currency = patch.get("salary_currency", current.salary_currency)
    if min_salary is not None and currency is None:
        raise ToolError(
            "invalid_arguments",
            "min_salary needs a salary_currency. Ask the user for the currency or infer it from "
            "their location, then call update_profile again with both.",
            status=ToolCallStatus.INVALID_ARGUMENTS,
        )
    profile = await repository.apply_patch(ctx.user_id, patch)
    return UpdateProfileResult(updated_fields=sorted(patch), profile=profile)


# --------------------------------------------------------------------------- registry

SEARCH_JOBS = ToolSpec(
    name="search_jobs",
    description=(
        "Search open job postings. Use it whenever the user wants to find, browse or compare jobs. "
        "Put titles, skills or domains in `query` and hard constraints in `filters`. Results are ranked "
        "by relevance and personalised with the user's profile skills. Salaries are annual amounts in the "
        "job's currency (1,200,000 INR = 12 LPA); null salary means the posting does not disclose pay. "
        "Returns at most `limit` jobs plus `total`, the number of all matches."
    ),
    args_model=SearchJobsArgs,
    handler=search_jobs,
)

GET_JOB_DETAILS = ToolSpec(
    name="get_job_details",
    description=(
        "Get one job's full posting: description, responsibilities, requirements, perks, company details "
        "and apply link. Use it when the user asks about a specific job, or before making a detailed claim "
        "about a job you only know from search results."
    ),
    args_model=GetJobDetailsArgs,
    handler=get_job_details,
)

SAVE_JOB = ToolSpec(
    name="save_job",
    description=(
        "Save (bookmark) a job to the user's saved list. Only call it when the user asks to save, bookmark "
        "or shortlist a job. Saving a job that is already saved is harmless and reports already_saved=true."
    ),
    args_model=SaveJobArgs,
    handler=save_job,
)

LIST_SAVED_JOBS = ToolSpec(
    name="list_saved_jobs",
    description="List the jobs the user has saved, newest first, including whether each is still open.",
    args_model=ListSavedJobsArgs,
    handler=list_saved_jobs,
)

UPDATE_PROFILE = ToolSpec(
    name="update_profile",
    description=(
        "Store lasting facts and preferences the user states about themselves: skills, years of "
        "experience, target titles, preferred locations and work modes, minimum salary, or other "
        "preferences. Don't use it for one-off search criteria ('show me jobs in Pune this time'). "
        "Send only the fields that change. A list you send replaces the stored list, so include the "
        "existing items the user wants to keep (the current profile is in the system prompt). "
        "Null clears a field."
    ),
    args_model=UpdateProfileArgs,
    handler=update_profile,
)


def build_tool_registry() -> ToolRegistry:
    """The registry offered to the model. Order is fixed so the prompt prefix stays cacheable."""
    return ToolRegistry([SEARCH_JOBS, GET_JOB_DETAILS, SAVE_JOB, LIST_SAVED_JOBS, UPDATE_PROFILE])
