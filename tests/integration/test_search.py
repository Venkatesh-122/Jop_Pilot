"""Postgres full-text search and filters, against the dataset in dataset.py."""

from __future__ import annotations

from typing import Any

import pytest

from jobpilot.search.postgres_fts import PostgresFullTextSearch
from jobpilot.search.search_service import SearchFilters, SearchRequest, SearchResults
from tests.integration.dataset import ACTIVE_JOB_COUNT, Dataset

pytestmark = pytest.mark.db


def scores_by_name(results: SearchResults, dataset: Dataset) -> dict[str, float]:
    names = dataset.names(job.id for job in results.items)
    return {name: job.score for name, job in zip(names, results.items, strict=True)}


async def test_text_search_ranks_title_matches_first_and_hides_closed_jobs(
    search: PostgresFullTextSearch, dataset: Dataset
) -> None:
    results = await search.search(SearchRequest(query="python"))

    names = dataset.names(job.id for job in results.items)
    # "python" is in two titles (weight A) and in two descriptions only (weight C).
    assert set(names[:2]) == {"T-PY-BLR", "T-PY-REMOTE"}
    assert set(names[2:]) == {"T-ML-HYD", "T-INTERN-BLR"}
    assert results.total == 4  # T-CLOSED also says Python, but is no longer open


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"locations": ["Bangalore"]}, {"T-PY-BLR", "T-DEVOPS-BLR", "T-INTERN-BLR"}),
        ({"locations": ["Bangalore", "remote"]}, {"T-PY-BLR", "T-DEVOPS-BLR", "T-INTERN-BLR", "T-PY-REMOTE"}),
        ({"locations": ["Germany"]}, {"T-GO-BERLIN"}),
        ({"work_modes": ["hybrid"]}, {"T-PY-BLR", "T-FE-PUNE", "T-GO-BERLIN"}),
        ({"min_salary": 1_500_000, "salary_currency": "INR"}, {"T-PY-BLR", "T-PY-REMOTE", "T-ML-HYD"}),
        ({"skills": ["postgres"]}, {"T-PY-BLR", "T-GO-BERLIN"}),
        ({"skills": ["Python", "FastAPI"]}, {"T-PY-BLR"}),
        ({"years_of_experience": 1}, {"T-PY-BLR", "T-PY-REMOTE", "T-ML-HYD", "T-FE-PUNE"}),
        ({"posted_within_days": 7}, {"T-PY-BLR", "T-ML-HYD", "T-DEVOPS-BLR", "T-INTERN-BLR"}),
        ({"experience_levels": ["internship"], "employment_types": ["internship"]}, {"T-INTERN-BLR"}),
    ],
    ids=[
        "city-alias",
        "city-or-remote",
        "country",
        "work-mode",
        "min-salary-excludes-undisclosed-and-other-currencies",
        "skill-alias",
        "all-skills-required",
        "experience-with-one-year-stretch",
        "posted-within",
        "level-and-type",
    ],
)
async def test_filters_narrow_the_results(
    search: PostgresFullTextSearch, dataset: Dataset, filters: dict[str, Any], expected: set[str]
) -> None:
    results = await search.search(SearchRequest(filters=SearchFilters.model_validate(filters), limit=50))

    assert set(dataset.names(job.id for job in results.items)) == expected
    assert results.total == len(expected)


async def test_profile_skills_raise_the_score_by_ten_percent_per_match(
    search: PostgresFullTextSearch, dataset: Dataset
) -> None:
    plain = await search.search(SearchRequest(query="backend"))
    boosted = await search.search(
        SearchRequest(query="backend", boost_skills=["Go", "Kubernetes", "PostgreSQL", "Docker"])
    )

    before, after = scores_by_name(plain, dataset), scores_by_name(boosted, dataset)
    assert after["T-GO-BERLIN"] == pytest.approx(before["T-GO-BERLIN"] * 1.3, abs=1e-3)  # 3 matches: capped
    assert after["T-PY-BLR"] == pytest.approx(before["T-PY-BLR"] * 1.1, abs=1e-3)  # PostgreSQL
    assert after["T-PY-REMOTE"] == pytest.approx(before["T-PY-REMOTE"], abs=1e-3)  # no match
    assert dataset.names(job.id for job in boosted.items)[0] == "T-GO-BERLIN"


async def test_pages_do_not_overlap_and_all_report_the_same_total(
    search: PostgresFullTextSearch, dataset: Dataset
) -> None:
    first = await search.search(SearchRequest(limit=3))
    second = await search.search(SearchRequest(limit=3, offset=3))
    past_the_end = await search.search(SearchRequest(limit=3, offset=50))

    # Without a text query or profile, newest first.
    assert dataset.names(job.id for job in first.items) == ["T-DEVOPS-BLR", "T-PY-BLR", "T-INTERN-BLR"]
    assert dataset.names(job.id for job in second.items) == ["T-ML-HYD", "T-PY-REMOTE", "T-GO-BERLIN"]
    assert past_the_end.items == []
    assert first.total == second.total == past_the_end.total == ACTIVE_JOB_COUNT


async def test_a_query_of_only_stop_words_falls_back_to_browsing(search: PostgresFullTextSearch) -> None:
    results = await search.search(SearchRequest(query="the and of"))

    assert results.interpreted_query is None
    assert results.total == ACTIVE_JOB_COUNT
