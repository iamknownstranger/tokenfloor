"""A model that is not a model: canned replies with plausible token counts.

The agent loop has to be tested -- its parsing, its step budget, its context
trimming, its token aggregation -- and testing it against a real 1.5B model
would make every one of those tests slow, non-deterministic, and dependent on a
server that is not present on most machines. So the loop talks to this instead,
which replays a fixed script and reports counts derived from the text it was
given.

Its numbers are synthetic and it says so: ``kind`` is ``scripted`` and lands in
every result, so a row produced this way can never be mistaken for a
measurement.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from typing import ClassVar

from ..results import Usage
from .base import Message, ModelClient, ModelError, Reply

#: Roughly four characters to the token for English and code alike. Only used
#: here, where the point is that aggregation works, not what the total is.
CHARS_PER_TOKEN = 4


class ScriptedClient(ModelClient):
    kind: ClassVar[str] = "scripted"

    def __init__(self, replies: Iterable[str], *, model: str = "scripted") -> None:
        self.model = model
        self.replies = list(replies)
        self.calls: list[list[Message]] = []

    def chat(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.0,
        num_ctx: int | None = None,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        timeout: float = 300.0,
    ) -> Reply:
        started = time.monotonic()
        self.calls.append(list(messages))
        if len(self.calls) > len(self.replies):
            raise ModelError(
                f"the script has {len(self.replies)} replies and the agent asked for "
                f"{len(self.calls)}; either the loop is not stopping or the script is short"
            )
        content = self.replies[len(self.calls) - 1]

        prompt_chars = sum(len(message.content) for message in messages)
        return Reply(
            content=content,
            usage=Usage(
                prompt_tokens=prompt_chars // CHARS_PER_TOKEN,
                completion_tokens=len(content) // CHARS_PER_TOKEN,
                calls=1,
            ),
            done_reason="stop",
            duration_s=round(time.monotonic() - started, 4),
        )

    @property
    def exhausted(self) -> bool:
        return len(self.calls) >= len(self.replies)
