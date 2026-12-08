"""Parse and clean a job-postings CSV into validated records.

This module only reads and validates; it never touches the database. That split keeps
the cleaning rules unit-testable, and lets `seed.py --dry-run` report every problem in a
file before anything is written.

Cleaning rules (each exists because real job-board exports contain the problem):
  * Leading/trailing and repeated whitespace is removed; empty cells become NULL.
  * Skills arrive as one "A|B | c" cell. They are split, trimmed and de-duplicated
    case-insensitively within a row ("python|Python" becomes one skill).
  * Pay quoted per month (typical for internships) is converted to annual, so all
    salaries in one currency are directly comparable in SQL filters.
  * Companies and skills spelled differently across rows ("kitepay" / "Kitepay") are
    merged by a case-insensitive key; the most frequent spelling becomes the display name.
  * A row that still breaks a rule is reported with its row number and skipped, rather
    than aborting the whole file (`seed.py --strict` aborts instead).
"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from jobpilot.enums import EmploymentType, ExperienceLevel, WorkMode
from jobpilot.text import normalize_key, normalize_whitespace

REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "external_id",
        "title",
        "company_name",
        "location_country",
        "work_mode",
        "employment_type",
        "experience_level",
        "description",
        "posted_at",
    }
)
MONTHS_PER_YEAR: Final = 12
MAX_SKILL_NAME_LENGTH: Final = 80
# Postgres INTEGER tops out at 2,147,483,647; reject earlier with a readable message.
MAX_SALARY: Final = 2_000_000_000


class CsvFormatError(ValueError):
    """The file as a whole is unusable, for example because required columns are missing."""


def split_skills(cell: str) -> tuple[str, ...]:
    """Split a pipe-separated skills cell, keeping the first spelling of each skill."""
    seen: set[str] = set()
    skills: list[str] = []
    for part in cell.split("|"):
        name = normalize_whitespace(part)
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            skills.append(name)
    return tuple(skills)


def _parse_whole_number(value: Any, column: str) -> int:
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except ValueError:
        raise ValueError(f"{column} must be a whole number, got {value!r}") from None


class JobRecord(BaseModel):
    """One cleaned posting. Salary amounts are annual, in `salary_currency`."""

    model_config = ConfigDict(frozen=True)

    external_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=200)
    company_name: str = Field(min_length=1, max_length=200)
    company_industry: str | None = Field(default=None, max_length=100)
    company_size: str | None = Field(default=None, max_length=20)
    company_website: str | None = Field(default=None, max_length=500)
    location_city: str | None = Field(default=None, max_length=120)
    location_country: str = Field(min_length=1, max_length=80)
    work_mode: WorkMode
    employment_type: EmploymentType
    experience_level: ExperienceLevel
    min_experience_years: int = Field(default=0, ge=0, le=60)
    max_experience_years: int | None = Field(default=None, ge=0, le=60)
    salary_min: int | None = Field(default=None, ge=0, le=MAX_SALARY)
    salary_max: int | None = Field(default=None, ge=0, le=MAX_SALARY)
    salary_currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    skills: tuple[str, ...] = ()
    description: str = Field(min_length=1)
    posted_at: datetime
    apply_url: str | None = Field(default=None, max_length=500)

    @model_validator(mode="before")
    @classmethod
    def _from_csv_cells(cls, data: Any) -> Any:
        """Convert a raw CSV row (every value a string) into field values."""
        if not isinstance(data, dict):
            return data
        # Empty cells are dropped entirely, so optional fields fall back to their default
        # (None) and a blank required cell reports "Field required" instead of a type error.
        row: dict[str, Any] = {}
        for key, value in data.items():
            cleaned = value.strip() if isinstance(value, str) else value
            if cleaned not in ("", None):
                row[key] = cleaned

        period = row.pop("salary_period", None) or "year"
        if period not in ("year", "month"):
            raise ValueError(f"salary_period must be 'year' or 'month', got {period!r}")
        multiplier = MONTHS_PER_YEAR if period == "month" else 1
        for column in ("salary_min", "salary_max"):
            if row.get(column) is not None:
                row[column] = _parse_whole_number(row[column], column) * multiplier

        skills = row.get("skills")
        row["skills"] = split_skills(skills) if isinstance(skills, str) else (skills or ())
        currency = row.get("salary_currency")
        if isinstance(currency, str):
            row["salary_currency"] = currency.upper()
        return row

    @field_validator("title", "company_name", "company_industry", "location_city", "location_country")
    @classmethod
    def _collapse_whitespace(cls, value: str | None) -> str | None:
        return None if value is None else normalize_whitespace(value)

    @field_validator("company_website", "apply_url")
    @classmethod
    def _require_http_url(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith(("https://", "http://")):
            raise ValueError("must start with http:// or https://")
        return value

    @field_validator("skills")
    @classmethod
    def _check_skill_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        too_long = [name for name in value if len(name) > MAX_SKILL_NAME_LENGTH]
        if too_long:
            raise ValueError(f"skill names longer than {MAX_SKILL_NAME_LENGTH} characters: {too_long}")
        return value

    @field_validator("posted_at")
    @classmethod
    def _assume_utc_when_naive(cls, value: datetime) -> datetime:
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)

    @model_validator(mode="after")
    def _check_ranges(self) -> JobRecord:
        if self.max_experience_years is not None and self.max_experience_years < self.min_experience_years:
            raise ValueError("max_experience_years is lower than min_experience_years")
        if self.salary_min is not None and self.salary_max is not None and self.salary_max < self.salary_min:
            raise ValueError("salary_max is lower than salary_min")
        has_amount = self.salary_min is not None or self.salary_max is not None
        if has_amount and self.salary_currency is None:
            raise ValueError("salary amount given without salary_currency")
        return self


@dataclass(frozen=True)
class RowError:
    """A rejected row. `row_number` counts data rows from 1 (the header is not counted)."""

    row_number: int
    external_id: str | None
    message: str


@dataclass
class ParseResult:
    records: list[JobRecord] = field(default_factory=list)
    errors: list[RowError] = field(default_factory=list)


def _describe(error: ValidationError) -> str:
    parts = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"]) or "row"
        parts.append(f"{location}: {detail['msg'].removeprefix('Value error, ')}")
    return "; ".join(parts)


def parse_job_rows(reader: csv.DictReader[str]) -> ParseResult:
    """Validate every row of an open CSV reader. Raises CsvFormatError if columns are missing."""
    missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
    if missing:
        raise CsvFormatError(f"missing required column(s): {', '.join(sorted(missing))}")

    result = ParseResult()
    first_row_for_id: dict[str, int] = {}
    for row_number, raw in enumerate(reader, start=1):
        external_id = (raw.get("external_id") or "").strip() or None
        if None in raw:  # DictReader files surplus cells under the key None
            result.errors.append(RowError(row_number, external_id, "row has more cells than the header"))
            continue
        if external_id is not None and external_id in first_row_for_id:
            first = first_row_for_id[external_id]
            message = f"duplicate external_id (first seen on row {first}); row skipped"
            result.errors.append(RowError(row_number, external_id, message))
            continue
        try:
            record = JobRecord.model_validate(raw)
        except ValidationError as exc:
            result.errors.append(RowError(row_number, external_id, _describe(exc)))
            continue
        first_row_for_id[record.external_id] = row_number
        result.records.append(record)
    return result


def parse_jobs_csv(path: Path) -> ParseResult:
    """Read and validate a CSV file. `utf-8-sig` also accepts files saved by Excel (with a BOM)."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return parse_job_rows(csv.DictReader(handle))


# --------------------------------------------------------------------------- canonical entities


@dataclass(frozen=True)
class CompanyRecord:
    name: str
    industry: str | None
    size_range: str | None
    website: str | None


def canonical_companies(records: Iterable[JobRecord]) -> dict[str, CompanyRecord]:
    """One company per normalised name, keyed by `normalize_key(name)`.

    The display name is the most frequent spelling in the file; each other attribute
    is the first non-empty value seen for that company.
    """
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    attributes: dict[str, dict[str, str | None]] = {}
    for record in records:
        key = normalize_key(record.company_name)
        spellings[key][record.company_name] += 1
        known = attributes.setdefault(key, {"industry": None, "size_range": None, "website": None})
        for name, value in (
            ("industry", record.company_industry),
            ("size_range", record.company_size),
            ("website", record.company_website),
        ):
            if known[name] is None:
                known[name] = value
    return {
        key: CompanyRecord(name=counter.most_common(1)[0][0], **attributes[key])
        for key, counter in spellings.items()
    }


def canonical_skills(records: Iterable[JobRecord]) -> dict[str, str]:
    """Map each skill slug to its display name: the most frequent spelling in the file."""
    spellings: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        for skill in record.skills:
            spellings[normalize_key(skill)][skill] += 1
    return {slug: counter.most_common(1)[0][0] for slug, counter in spellings.items()}
