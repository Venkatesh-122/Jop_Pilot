"""CSV cleaning (seed path) and the mapping from what users type to what the data holds."""

from __future__ import annotations

import csv
import io

import pytest

from jobpilot.ingest.job_csv import CsvFormatError, ParseResult, parse_job_rows
from jobpilot.search.normalization import LocationKind, expand_query_terms, resolve_location

HEADER = (
    "external_id,title,company_name,location_city,location_country,work_mode,employment_type,"
    "experience_level,min_experience_years,max_experience_years,salary_min,salary_max,"
    "salary_currency,salary_period,skills,description,posted_at"
)


def parse(*rows: str) -> ParseResult:
    return parse_job_rows(csv.DictReader(io.StringIO("\n".join([HEADER, *rows]))))


def test_rows_are_cleaned_into_comparable_values() -> None:
    result = parse(
        "J-1,  Backend   Intern ,kitepay,Bengaluru,India,onsite,internship,internship,0,1,"
        "30000,40000,inr,month,Python| python |FastAPI,Build APIs.,2026-11-01"
    )

    assert result.errors == []
    record = result.records[0]
    assert record.title == "Backend Intern"
    # Monthly pay becomes annual, so one SQL filter compares every job in a currency.
    assert (record.salary_min, record.salary_max, record.salary_currency) == (360_000, 480_000, "INR")
    assert record.skills == ("Python", "FastAPI")  # split, trimmed, de-duplicated
    assert record.posted_at.tzinfo is not None  # naive timestamps are taken as UTC


def test_bad_rows_are_reported_and_skipped_not_fatal() -> None:
    result = parse(
        "J-1,Engineer,Acme,Pune,India,hybrid,full_time,mid,2,4,,,,,,Build things.,2026-11-01",
        "J-1,Engineer,Acme,Pune,India,hybrid,full_time,mid,2,4,,,,,,Duplicate.,2026-11-01",
        "J-2,Engineer,Acme,Pune,India,hybrid,full_time,mid,2,4,100,200,,,,No currency.,2026-11-01",
        "J-3,Engineer,Acme,Pune,India,teleport,full_time,mid,2,4,,,,,,Bad mode.,2026-11-01",
    )

    assert [record.external_id for record in result.records] == ["J-1"]
    problems = {error.row_number: error.message for error in result.errors}
    assert problems.keys() == {2, 3, 4}
    assert "duplicate external_id" in problems[2]
    assert "without salary_currency" in problems[3]
    assert problems[4].startswith("work_mode:")


def test_a_file_missing_required_columns_is_rejected_as_a_whole() -> None:
    with pytest.raises(CsvFormatError, match="description"):
        parse_job_rows(csv.DictReader(io.StringIO("external_id,title\nJ-1,Intern")))


@pytest.mark.parametrize(
    ("typed", "kind", "value"),
    [
        ("Bangalore", LocationKind.CITY, "bengaluru"),
        ("Kochi", LocationKind.CITY, "kochi"),  # unknown names are treated as cities
        ("USA", LocationKind.COUNTRY, "united states"),
        ("india", LocationKind.COUNTRY, "india"),
        ("WFH", LocationKind.REMOTE, ""),
    ],
)
def test_locations_resolve_to_canonical_places(typed: str, kind: LocationKind, value: str) -> None:
    resolved = resolve_location(typed)

    assert (resolved.kind, resolved.value) == (kind, value)


def test_query_terms_keep_what_was_typed_and_add_aliases() -> None:
    assert expand_query_terms("Golang  k8s golang") == ["golang", "go", "k8s", "kubernetes"]
