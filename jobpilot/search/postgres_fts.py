"""`SearchService` backed by Postgres full-text search.

Retrieval and ranking:
  * The free-text query is split into words, and the words are OR-ed together. An AND query
    (what websearch_to_tsquery builds) returned 29 of 400 jobs for "python backend";
    conversational queries are short and vague, so recall matters more than precision here.
  * Relevance is `ts_rank`. For an OR query it averages a weighted score per query word,
    so jobs matching more words rank higher, and a title hit (weight A = 1.0) outranks a
    description hit (weight C = 0.2). `ts_rank_cd` was rejected: it scores word proximity,
    which is meaningless across our title/description boundary.
  * Personalisation: each of the user's profile skills the job requires multiplies the
    score by a further 10% (capped at +30%), so between similar matches the better-fitting
    job wins. Multiplicative, because ts_rank's scale shrinks as the query gets more words
    (it averages over them); a fixed additive boost would swamp relevance for long queries.
    Without a text query the boost alone orders the results.
  * Ties break by recency, then id, so the order is stable across pages.

Filters become plain SQL predicates that use the indexes from migration 0001.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from functools import reduce
from typing import Any, Final

from sqlalchemy import ColumnElement, Float, Text, cast, func, literal, literal_column, or_, select
from sqlalchemy.dialects.postgresql import TSQUERY
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.sql.expression import ColumnClause

from jobpilot.db.models import Company, Job, Skill, job_skills
from jobpilot.enums import WorkMode
from jobpilot.search.normalization import (
    LocationKind,
    canonical_skill_slug,
    expand_query_terms,
    resolve_location,
)
from jobpilot.search.search_service import JobSummary, SearchFilters, SearchRequest, SearchResults

# Must match the text-search configuration of jobs.search_vector, or stems will not line up.
TS_CONFIG: Final[ColumnClause[Any]] = literal_column("'english'::regconfig")

# A candidate with N years still sees jobs asking for N + 1: postings overstate requirements.
EXPERIENCE_STRETCH_YEARS: Final = 1

# Profile-skill boost: +10% per matching skill, at most 3 skills. Small enough to reorder
# similar results rather than override relevance. Heuristic, to be tuned on click data.
SKILL_BOOST_PER_MATCH: Final = 0.10
SKILL_BOOST_MAX_MATCHES: Final = 3


def _utc_now() -> datetime:
    return datetime.now(UTC)


class PostgresFullTextSearch:
    """Full-text job search over `jobs.search_vector` with SQL filters."""

    def __init__(self, session: AsyncSession, *, clock: Callable[[], datetime] = _utc_now) -> None:
        self._session = session
        self._clock = clock  # injectable so "posted within N days" is testable

    async def search(self, request: SearchRequest) -> SearchResults:
        tsquery_text = await self._compile_text_query(request.query) if request.query else None

        conditions: list[ColumnElement[bool]] = [Job.is_active.is_(True)]
        conditions.extend(self._filter_conditions(request.filters))

        boost = self._skill_boost(request.boost_skills)
        score_expression: ColumnElement[float]
        if tsquery_text is not None:
            tsquery = cast(literal(tsquery_text), TSQUERY)
            conditions.append(Job.search_vector.op("@@")(tsquery))
            score_expression = func.ts_rank(Job.search_vector, tsquery) * (1 + boost)
        else:
            score_expression = boost
        score = score_expression.label("score")

        stmt = (
            select(
                Job.id,
                Job.title,
                Company.name.label("company"),
                Job.location_city,
                Job.location_country,
                Job.work_mode,
                Job.employment_type,
                Job.experience_level,
                Job.min_experience_years,
                Job.max_experience_years,
                Job.salary_min,
                Job.salary_max,
                Job.salary_currency,
                Job.posted_at,
                score,
                # Total matches across all pages, computed in the same scan as the page.
                func.count().over().label("total"),
            )
            .join(Company, Company.id == Job.company_id)
            .where(*conditions)
            .order_by(score.desc(), Job.posted_at.desc(), Job.id.desc())
            .limit(request.limit)
            .offset(request.offset)
        )
        rows = (await self._session.execute(stmt)).mappings().all()

        skills_by_job = await self._skills_for([row["id"] for row in rows])
        items = [
            JobSummary(
                **{key: value for key, value in row.items() if key not in ("score", "total")},
                skills=skills_by_job.get(row["id"], []),
                score=round(float(row["score"]), 4),
            )
            for row in rows
        ]
        # An empty page past the end still needs a total; fall back to a COUNT query then.
        total = rows[0]["total"] if rows else await self._count(conditions)
        return SearchResults(items=items, total=total, interpreted_query=tsquery_text)

    async def _compile_text_query(self, query: str) -> str | None:
        """Build `plainto_tsquery(w1) || plainto_tsquery(w2) || ...` and return its text form.

        Compiling in a separate round trip means the main query receives a constant
        tsquery, which the planner can match against the GIN index, and the result
        reports how the words were stemmed. Returns None if nothing searchable is left
        (for example, only stop words), so the search falls back to filters and recency.
        """
        terms = expand_query_terms(query)
        if not terms:
            return None
        parts: list[ColumnElement[Any]] = [func.plainto_tsquery(TS_CONFIG, term) for term in terms]
        combined = reduce(lambda left, right: left.op("||")(right), parts)
        compiled = await self._session.scalar(select(cast(combined, Text)))
        return compiled or None

    def _filter_conditions(self, filters: SearchFilters) -> list[ColumnElement[bool]]:
        conditions: list[ColumnElement[bool]] = []
        if filters.locations:
            conditions.append(self._location_condition(filters.locations))
        if filters.work_modes:
            conditions.append(Job.work_mode.in_(filters.work_modes))
        if filters.employment_types:
            conditions.append(Job.employment_type.in_(filters.employment_types))
        if filters.experience_levels:
            conditions.append(Job.experience_level.in_(filters.experience_levels))
        if filters.years_of_experience is not None:
            years = filters.years_of_experience
            conditions.append(Job.min_experience_years <= years + EXPERIENCE_STRETCH_YEARS)
            conditions.append(or_(Job.max_experience_years.is_(None), Job.max_experience_years >= years))
        if filters.min_salary is not None:
            # "Can pay at least X": the top of the band reaches X. Uses the
            # (salary_currency, salary_max) index: equality, then a range scan.
            conditions.append(Job.salary_currency == filters.salary_currency)
            conditions.append(Job.salary_max >= filters.min_salary)
        if filters.skills:
            conditions.append(Job.id.in_(self._jobs_with_all_skills(filters.skills)))
        if filters.posted_within_days is not None:
            cutoff = self._clock() - timedelta(days=filters.posted_within_days)
            conditions.append(Job.posted_at >= cutoff)
        return conditions

    @staticmethod
    def _location_condition(terms: Sequence[str]) -> ColumnElement[bool]:
        resolved = [resolve_location(term) for term in terms]
        cities = sorted({r.value for r in resolved if r.kind is LocationKind.CITY})
        countries = sorted({r.value for r in resolved if r.kind is LocationKind.COUNTRY})
        alternatives: list[ColumnElement[bool]] = []
        if cities:
            # lower(location_city) matches the expression index ix_jobs_location_city_lower.
            alternatives.append(func.lower(Job.location_city).in_(cities))
        if countries:
            alternatives.append(func.lower(Job.location_country).in_(countries))
        if any(r.kind is LocationKind.REMOTE for r in resolved):
            alternatives.append(Job.work_mode == WorkMode.REMOTE)
        return or_(*alternatives)

    @staticmethod
    def _jobs_with_all_skills(skills: Sequence[str]) -> Any:
        """Ids of jobs requiring every skill; served by ix_job_skills_skill_id_job_id."""
        slugs = sorted({canonical_skill_slug(skill) for skill in skills})
        return (
            select(job_skills.c.job_id)
            .join(Skill, Skill.id == job_skills.c.skill_id)
            .where(Skill.slug.in_(slugs))
            .group_by(job_skills.c.job_id)
            .having(func.count() == len(slugs))
        )

    @staticmethod
    def _skill_boost(boost_skills: Sequence[str]) -> ColumnElement[float]:
        """Fraction to add to the score: 0.1 per profile skill the job requires, at most 0.3."""
        if not boost_skills:
            return literal(0.0, Float)
        slugs = sorted({canonical_skill_slug(skill) for skill in boost_skills})
        matches = (
            select(func.count())
            .select_from(job_skills.join(Skill, Skill.id == job_skills.c.skill_id))
            .where(job_skills.c.job_id == Job.id, Skill.slug.in_(slugs))
            .correlate(Job)
            .scalar_subquery()
        )
        return cast(func.least(matches, SKILL_BOOST_MAX_MATCHES), Float) * SKILL_BOOST_PER_MATCH

    async def _skills_for(self, job_ids: list[int]) -> dict[int, list[str]]:
        if not job_ids:
            return {}
        stmt = (
            select(job_skills.c.job_id, Skill.name)
            .join(Skill, Skill.id == job_skills.c.skill_id)
            .where(job_skills.c.job_id.in_(job_ids))
            .order_by(job_skills.c.job_id, Skill.name)
        )
        skills: dict[int, list[str]] = {}
        for job_id, name in (await self._session.execute(stmt)).all():
            skills.setdefault(job_id, []).append(name)
        return skills

    async def _count(self, conditions: list[ColumnElement[bool]]) -> int:
        stmt = select(func.count()).select_from(Job).where(*conditions)
        return int(await self._session.scalar(stmt) or 0)
