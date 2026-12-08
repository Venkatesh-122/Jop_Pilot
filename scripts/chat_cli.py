"""Chat with the JobPilot agent from a terminal, as the demo user (or another user).

    python scripts/chat_cli.py "find remote python jobs"            # one turn, new conversation
    python scripts/chat_cli.py --conversation <uuid> "save the first one"
    python scripts/chat_cli.py                                      # interactive; empty line quits
    python scripts/chat_cli.py --provider offline "data engineer"   # no API key needed

Every turn is persisted exactly as the API will persist it (messages, tool_calls).
After each reply the turn's tool calls are read back from the database and printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import uuid
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from jobpilot.agent.service import ChatError, ChatService, TurnResult
from jobpilot.agent.tools import build_tool_registry
from jobpilot.config import Settings, get_settings
from jobpilot.db.models import ToolCall, User
from jobpilot.db.session import build_engine, build_session_factory
from jobpilot.ingest.loader import DEMO_USER_EMAIL
from jobpilot.llm.factory import build_llm_client
from jobpilot.llm.llm_client import LLMError

MAX_ARGUMENT_CHARS = 160


async def _print_turn(session: AsyncSession, result: TurnResult) -> None:
    print(json.dumps(result.reply.model_dump(mode="json"), indent=2, ensure_ascii=False))
    usage = result.usage
    print(
        f"[outcome={result.outcome.value} steps={result.steps} tool_calls={result.tool_calls} "
        f"tokens in/out={usage.input_tokens}/{usage.output_tokens} cache_read={usage.cache_read_tokens}"
        f"{' fallback_model_used' if result.fallback_used else ''}]"
    )
    rows = await session.scalars(
        select(ToolCall).where(ToolCall.message_id == result.user_message_id).order_by(ToolCall.id)
    )
    for row in rows:
        arguments = json.dumps(row.arguments, ensure_ascii=False)
        if len(arguments) > MAX_ARGUMENT_CHARS:
            arguments = arguments[:MAX_ARGUMENT_CHARS] + "..."
        print(f"  step {row.step}: {row.tool_name} -> {row.status.value} ({row.latency_ms} ms) {arguments}")
    print(f"[conversation {result.conversation_id}]")


async def _run(settings: Settings, email: str, conversation_id: uuid.UUID | None, messages: list[str]) -> int:
    try:
        llm = build_llm_client(settings)
    except LLMError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    engine = build_engine(settings)
    service = ChatService.from_settings(settings, llm=llm, registry=build_tool_registry())
    sessions: async_sessionmaker[AsyncSession] = build_session_factory(engine)
    try:
        async with sessions() as session:
            user_id = await session.scalar(select(User.id).where(func.lower(User.email) == email.lower()))
            await session.rollback()
        if user_id is None:
            print(f"no user with email {email}: run scripts/seed.py first", file=sys.stderr)
            return 1

        interactive = not messages
        while True:
            if interactive:
                try:
                    text = (await asyncio.to_thread(input, "you> ")).strip()
                except EOFError:
                    text = ""
                if not text:
                    return 0
            elif messages:
                text = messages.pop(0)
            else:
                return 0
            async with sessions() as session:
                try:
                    result = await service.handle_turn(
                        session, user_id=user_id, text=text, conversation_id=conversation_id
                    )
                except (ChatError, LLMError) as exc:
                    print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
                    return 2
                conversation_id = result.conversation_id
                await _print_turn(session, result)
    finally:
        await llm.aclose()
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "message", nargs="*", help="message(s) to send, one turn each; omit for interactive mode"
    )
    parser.add_argument("--provider", choices=["anthropic", "offline"], help="override LLM_PROVIDER")
    parser.add_argument("--email", default=DEMO_USER_EMAIL, help="user to chat as (default: the demo user)")
    parser.add_argument("--conversation", type=uuid.UUID, help="continue an existing conversation")
    parser.add_argument("--verbose", action="store_true", help="log LLM and tool calls to stderr")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    settings = get_settings()
    overrides: dict[str, Any] = {"llm_provider": args.provider} if args.provider else {}
    settings = settings.model_copy(update=overrides)
    sys.exit(asyncio.run(_run(settings, args.email, args.conversation, list(args.message))))


if __name__ == "__main__":
    main()
