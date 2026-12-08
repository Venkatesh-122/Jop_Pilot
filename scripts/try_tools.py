"""Exercise the agent's tools exactly as the agent loop will, against the dev database.

    python scripts/try_tools.py --schemas    # print the tool definitions the LLM receives
    python scripts/try_tools.py              # run a scenario of valid and invalid calls

The scenario runs as the demo user inside a transaction that is rolled back at the end,
so it leaves no saved jobs or profile changes behind.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from sqlalchemy import func, select

from jobpilot.agent.tool_registry import ToolContext, ToolRegistry
from jobpilot.agent.tools import build_tool_registry
from jobpilot.config import get_settings
from jobpilot.db.models import User
from jobpilot.db.session import build_engine, build_session_factory
from jobpilot.ingest.loader import DEMO_USER_EMAIL
from jobpilot.search.factory import build_search_service

MAX_PRINTED_CHARS = 700


def print_schemas(registry: ToolRegistry) -> None:
    definitions = [definition.model_dump() for definition in registry.definitions()]
    print(json.dumps(definitions, indent=2))


def _show(label: str, status: str, content: dict[str, Any]) -> None:
    text = json.dumps(content, ensure_ascii=False)
    if len(text) > MAX_PRINTED_CHARS:
        text = text[:MAX_PRINTED_CHARS] + " ...(truncated)"
    print(f"\n### {label}\nstatus={status}\n{text}")


async def run_scenario(registry: ToolRegistry) -> int:
    settings = get_settings()
    engine = build_engine(settings)
    try:
        async with build_session_factory(engine)() as session:
            # This first query autobegins the transaction that the final rollback() undoes.
            user_id = await session.scalar(select(User.id).where(func.lower(User.email) == DEMO_USER_EMAIL))
            if user_id is None:
                print("demo user not found: run scripts/seed.py first", file=sys.stderr)
                return 1
            context = ToolContext(
                user_id=user_id, session=session, search=build_search_service(session, settings)
            )

            async def call(label: str, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
                outcome = await registry.execute(tool, arguments, context)
                _show(f"{label}  ->  {tool}({json.dumps(arguments)})", outcome.status.value, outcome.content)
                return outcome.content

            found = await call(
                "1. valid search",
                "search_jobs",
                {"query": "python backend", "filters": {"locations": ["Bangalore", "remote"]}, "limit": 2},
            )
            job_id = found["jobs"][0]["id"]
            await call(
                "2. invalid search arguments (validation error goes back to the model)",
                "search_jobs",
                {"query": "python", "filters": {"work_modes": ["beach"], "min_salary": -5}, "colour": "blue"},
            )
            await call(
                "3. impossible search (zero results carry a hint)",
                "search_jobs",
                {"query": "python", "filters": {"min_salary": 900000000, "salary_currency": "INR"}},
            )
            await call("4. job details", "get_job_details", {"job_id": job_id})
            await call("5. unknown job", "get_job_details", {"job_id": 999999})
            await call("6. save", "save_job", {"user_id": user_id, "job_id": job_id})
            await call("7. save again (idempotent)", "save_job", {"user_id": user_id, "job_id": job_id})
            await call(
                "8. another user's id (never trusted)", "save_job", {"user_id": user_id + 1, "job_id": job_id}
            )
            await call("9. list saved", "list_saved_jobs", {"user_id": user_id})
            await call(
                "10. update profile (merge patch)",
                "update_profile",
                {
                    "user_id": user_id,
                    "fields": {
                        "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
                        "preferred_work_modes": ["remote"],
                        "extra_preferences": {"company_size": "startup"},
                    },
                },
            )
            await call("11. empty update", "update_profile", {"user_id": user_id, "fields": {}})
            await call(
                "12. salary without currency (cross-field rule)",
                "update_profile",
                {"user_id": user_id, "fields": {"min_salary": 2000000, "salary_currency": None}},
            )
            await call("13. unknown tool", "apply_to_job", {"job_id": job_id})

            await session.rollback()
            print("\n(rolled back: the database is unchanged)")
    finally:
        await engine.dispose()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--schemas", action="store_true", help="print tool definitions and exit")
    args = parser.parse_args()
    registry = build_tool_registry()
    if args.schemas:
        print_schemas(registry)
        sys.exit(0)
    sys.exit(asyncio.run(run_scenario(registry)))


if __name__ == "__main__":
    main()
