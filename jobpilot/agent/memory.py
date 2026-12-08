"""Short-term memory: the last N stored messages, turned back into chat history.

Two kinds of memory, with different owners:
  * short-term (here): the last `AGENT_MEMORY_MESSAGES` (default 10) user/assistant
    messages of this conversation, replayed as plain text every turn;
  * long-term: durable preferences in `profiles`, rendered into the system prompt.
A window of messages, not of tokens: simple to reason about, and a turn here is short.

Past assistant turns are replayed as the JSON reply they produced, so the model keeps
the job ids it cited ("save the second one" works) and sees its own reply format. Tool
traffic and thinking from past turns is not replayed: it is large, and the replies
already summarise it. Inside the current turn the loop replays everything verbatim.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from jobpilot.enums import MessageRole
from jobpilot.llm.llm_client import AssistantMessage, ChatMessage, UserMessage
from jobpilot.repositories.conversations import StoredMessage


def build_history(stored: Sequence[StoredMessage]) -> list[ChatMessage]:
    """Oldest first. A window that starts mid-exchange drops its leading assistant
    messages, because a conversation sent to the model must start with the user."""
    history: list[ChatMessage] = []
    for message in stored:
        if message.role is MessageRole.USER:
            history.append(UserMessage(text=message.content))
        elif history:
            history.append(AssistantMessage(text=_assistant_text(message)))
    return history


def remembered_job_ids(stored: Sequence[StoredMessage]) -> set[int]:
    """Job ids cited in the remembered replies the model is shown: it may cite them again.

    Mirrors `build_history`: replies before the window's first user message are not
    shown to the model, so their ids do not count as seen.
    """
    job_ids: set[int] = set()
    seen_user_message = False
    for message in stored:
        if message.role is MessageRole.USER:
            seen_user_message = True
        elif seen_user_message and message.structured_reply:
            job_ids.update(int(job_id) for job_id in message.structured_reply.get("job_ids", []))
    return job_ids


def _assistant_text(message: StoredMessage) -> str:
    if message.structured_reply is None:
        return message.content
    return json.dumps(message.structured_reply, ensure_ascii=False)
