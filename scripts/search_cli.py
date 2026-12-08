"""Run a job search from the command line through the configured SearchService.

Examples:
    python scripts/search_cli.py "python backend" --location Bangalore
    python scripts/search_cli.py "machine learning" --location remote --work-mode remote
    python scripts/search_cli.py --employment-type internship --location Hyderabad
    python scripts/search_cli.py "backend" --years 1 --min-salary 1200000 --currency INR
    python scripts/search_cli.py "engineer" --skill fastapi --boost-skill python --boost-skill docker
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

from pydantic import ValidationError

from jobpilot.config import get_settings
from jobpilot.db.session import build_engine, build_session_factory
from jobpilot.enums import EmploymentType, ExperienceLevel, WorkMode
from jobpilot.search.factory import build_search_service
from jobpilot.search.search_service import SearchFilters, SearchRequest, SearchResults


def _format_salary(minimum: int | None, maximum: int | None, currency: str | None) -> str:
    if minimum is None or currency is None:
        return "not disclosed"
    if currency == "INR":
        return f"{minimum / 1e5:.1f}-{(maximum or minimum) / 1e5:.1f} LPA"
    return f"{currency} {minimum:,}-{(maximum or minimum):,}"


def _print(results: SearchResults, elapsed_ms: float) -> None:
    print(f"interpreted query: {results.interpreted_query or '(none: filters and recency only)'}")
    print(f"{results.total} matching jobs, showing {len(results.items)} ({elapsed_ms:.0f} ms)\n")
    for job in results.items:
        place = f"{job.location_city or 'Remote'}, {job.location_country}"
        if job.max_experience_years is None:
            years = f"{job.min_experience_years}+"
        else:
            years = f"{job.min_experience_years}-{job.max_experience_years}"
        salary = _format_salary(job.salary_min, job.salary_max, job.salary_currency)
        print(f"[{job.id:>3}] {job.score:6.4f}  {job.title} @ {job.company}")
        print(f"       {place} | {job.work_mode} | {job.experience_level} ({years} yrs) | {salary}")
        print(f"       skills: {', '.join(job.skills)}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("query", nargs="?", default=None, help="free-text keywords")
    parser.add_argument(
        "--location", action="append", default=[], help="city, country or 'remote' (repeatable)"
    )
    parser.add_argument("--work-mode", action="append", default=[], choices=[m.value for m in WorkMode])
    parser.add_argument(
        "--employment-type", action="append", default=[], choices=[t.value for t in EmploymentType]
    )
    parser.add_argument(
        "--level", action="append", default=[], choices=[lvl.value for lvl in ExperienceLevel]
    )
    parser.add_argument("--years", type=int, default=None, help="candidate's years of experience")
    parser.add_argument("--min-salary", type=int, default=None, help="minimum annual salary")
    parser.add_argument("--currency", default=None, help="ISO currency code for --min-salary")
    parser.add_argument("--skill", action="append", default=[], help="required skill (repeatable)")
    parser.add_argument(
        "--boost-skill", action="append", default=[], help="profile skill to boost (repeatable)"
    )
    parser.add_argument("--posted-within", type=int, default=None, help="days since posting")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    return parser.parse_args(argv)


async def run(args: argparse.Namespace) -> int:
    try:
        request = SearchRequest(
            query=args.query,
            filters=SearchFilters(
                locations=args.location,
                work_modes=args.work_mode,
                employment_types=args.employment_type,
                experience_levels=args.level,
                years_of_experience=args.years,
                min_salary=args.min_salary,
                salary_currency=args.currency,
                skills=args.skill,
                posted_within_days=args.posted_within,
            ),
            boost_skills=args.boost_skill,
            limit=args.limit,
            offset=args.offset,
        )
    except ValidationError as exc:
        print(f"invalid search: {exc}", file=sys.stderr)
        return 2

    settings = get_settings()
    engine = build_engine(settings)
    try:
        async with build_session_factory(engine)() as session:
            service = build_search_service(session, settings)
            started = time.perf_counter()
            results = await service.search(request)
            elapsed_ms = (time.perf_counter() - started) * 1000
    finally:
        await engine.dispose()
    _print(results, elapsed_ms)
    return 0


def main() -> None:
    sys.exit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
