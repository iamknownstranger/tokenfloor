"""What an inference backend has to provide -- above all, its own token counts.

The measurement this project exists to make is token cost, so the interface is
built around it rather than around text. Every reply carries a
:class:`~tokenfloor.results.Usage`, and a backend that cannot say what a call
cost is required to fail rather than to report zero. A silent zero is worse
than an error: it makes the cheapest configuration in the report the one whose
accounting is broken.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..results import Usage


class ModelError(RuntimeError):
    """The inference backend could not answer."""


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Reply:
    content: str
    usage: Usage
    #: Why generation stopped, as the server put it. A configuration whose
    #: replies are always truncated at the length limit is failing for a
    #: reason that would otherwise be invisible in the aggregate numbers.
    done_reason: str = ""
    duration_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class ModelClient(ABC):
    kind: ClassVar[str] = ""

    #: The model identifier as the backend knows it, recorded in every result.
    model: str

    @abstractmethod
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
        """One completion. Must populate ``Reply.usage`` from the server."""

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "model": self.model}

    def close(self) -> None:
        """Release any connection. Safe to call more than once.

        Not abstract: most backends have nothing to release, and forcing an
        empty override on each of them is noise.
        """
        return None
