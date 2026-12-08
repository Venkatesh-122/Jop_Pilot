"""Load a jobs CSV into Postgres. Idempotent: safe to run as often as you like.

Usage:
    python scripts/seed.py --csv data/jobs.csv              # load (creates the demo user too)
    python scripts/seed.py --csv data/jobs.csv --dry-run    # validate only, write nothing
    python scripts/seed.py --csv data/jobs.csv --strict     # abort if any row is invalid

Exit codes: 0 success, 1 invalid data (with --strict, or no valid rows), 2 unreadable file,
3 database error.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

from sqlalchemy.exc import SQLAlchemyError

from jobpilot.config import get_settings
from jobpilot.db.session import build_engine, build_session_factory
from jobpilot.ingest.job_csv import CsvFormatError, ParseResult, parse_jobs_csv
from jobpilot.ingest.loader import DEMO_USER_EMAIL, LoadStats, ensure_demo_user, load_jobs

logger = logging.getLogger("jobpilot.seed")

MAX_ERRORS_SHOWN = 20


def _report_parse(path: Path, parsed: ParseResult) -> None:
    logger.info("parsed %s: %d valid rows, %d rejected", path, len(parsed.records), len(parsed.errors))
    for error in parsed.errors[:MAX_ERRORS_SHOWN]:
        logger.warning("row %d (%s): %s", error.row_number, error.external_id or "no id", error.message)
    hidden = len(parsed.errors) - MAX_ERRORS_SHOWN
    if hidden > 0:
        logger.warning("... and %d more rejected rows", hidden)


async def _write(args: argparse.Namespace, parsed: ParseResult) -> tuple[LoadStats, int | None]:
    engine = build_engine(get_settings(), database_url=args.database_url)
    try:
        session_factory = build_session_factory(engine)
        # One transaction for the whole load: it either fully succeeds or changes nothing.
        async with session_factory() as session, session.begin():
            stats = await load_jobs(session, parsed.records)
            demo_user_id = await ensure_demo_user(session) if args.demo_user else None
        return stats, demo_user_id
    finally:
        await engine.dispose()


async def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    try:
        parsed = parse_jobs_csv(args.csv)
    except (OSError, UnicodeDecodeError, CsvFormatError) as exc:
        logger.error("cannot read %s: %s", args.csv, exc)
        return 2

    _report_parse(args.csv, parsed)
    if parsed.errors and args.strict:
        logger.error("--strict: aborting because of rejected rows; nothing was written")
        return 1
    if not parsed.records:
        logger.error("no valid rows to load")
        return 1
    if args.dry_run:
        logger.info("--dry-run: nothing was written")
        return 0

    try:
        stats, demo_user_id = await _write(args, parsed)
    except (SQLAlchemyError, OSError) as exc:
        logger.error("database error, nothing was written: %s", exc)
        return 3

    logger.info(
        "loaded in %.2fs: %d companies, %d skills, %d jobs inserted, %d jobs updated, %d job-skill links",
        time.perf_counter() - started,
        stats.companies,
        stats.skills,
        stats.jobs_inserted,
        stats.jobs_updated,
        stats.job_skill_links,
    )
    if demo_user_id is not None:
        logger.info("demo user: id=%d email=%s", demo_user_id, DEMO_USER_EMAIL)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, default=Path("data/jobs.csv"), help="path to the jobs CSV")
    parser.add_argument("--dry-run", action="store_true", help="validate the file without writing")
    parser.add_argument("--strict", action="store_true", help="abort if any row is invalid")
    parser.add_argument(
        "--no-demo-user", dest="demo_user", action="store_false", help="do not create the demo user"
    )
    parser.add_argument("--database-url", default=None, help="override DATABASE_URL")
    return parser.parse_args(argv)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    sys.exit(asyncio.run(run(parse_args())))


if __name__ == "__main__":
    main()
