"""Ollama over HTTP, for the token counts it reports.

``/api/chat`` returns ``prompt_eval_count`` and ``eval_count`` alongside the
message, including with ``stream: false``. Those two numbers are the ground
truth this project optimises against, so they are read straight off the
response and never estimated from string lengths.

One quirk worth knowing before reading a report: Ollama omits
``prompt_eval_count`` when the prompt prefix was served entirely from its
cache. That is a genuine zero -- no prompt tokens were evaluated -- not a
missing measurement, and it is why a long conversation can show a call that
appears to cost only its output. A response missing *both* counts is a
different thing entirely and raises, because that means the shape of the
response is not what this code believes it is.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from typing import Any, ClassVar

import httpx

from ..results import Usage
from .base import Message, ModelClient, ModelError, Reply


def normalise_host(host: str) -> str:
    """Accept Ollama's own spelling of a host as well as a URL.

    ``OLLAMA_HOST`` is Ollama's variable and its documented form is
    ``127.0.0.1:11434`` -- no scheme, because ``ollama serve`` binds rather than
    fetches. httpx needs a URL, so setting that variable the way the Ollama docs
    say to would otherwise fail every request with "missing protocol", which
    reads as a model that answered nothing rather than a client that never
    asked.
    """
    host = host.strip().rstrip("/")
    if "://" not in host:
        host = f"http://{host}"
    return host


DEFAULT_HOST = normalise_host(os.environ.get("OLLAMA_HOST", "127.0.0.1:11434"))


class OllamaClient(ModelClient):
    kind: ClassVar[str] = "ollama"

    def __init__(
        self,
        model: str,
        *,
        host: str = DEFAULT_HOST,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.host = normalise_host(host)
        self._client = client or httpx.Client(timeout=httpx.Timeout(600.0))
        self._owns_client = client is None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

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
        options: dict[str, Any] = {"temperature": temperature}
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        if stop:
            # Generation halts the moment the action is closed. Everything the
            # model would have written afterwards is output tokens spent on text
            # nobody reads -- which is the metric this project is about.
            options["stop"] = list(stop)

        payload = {
            "model": self.model,
            "messages": [message.to_dict() for message in messages],
            # Streaming would give the same totals in the final chunk at the
            # cost of assembling them; there is no user watching a token
            # appear, so the simpler shape wins.
            "stream": False,
            "options": options,
        }

        started = time.monotonic()
        try:
            response = self._client.post(f"{self.host}/api/chat", json=payload, timeout=timeout)
        except httpx.HTTPError as exc:
            raise ModelError(f"ollama at {self.host} did not answer: {exc}") from exc
        if response.status_code != 200:
            raise ModelError(f"ollama returned {response.status_code}: {response.text[:400]}")
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise ModelError(f"ollama returned a non-JSON body: {response.text[:200]}") from exc

        return Reply(
            content=(body.get("message") or {}).get("content", ""),
            usage=_usage(body, self.model),
            done_reason=body.get("done_reason", ""),
            duration_s=round(time.monotonic() - started, 3),
            raw={key: body.get(key) for key in ("total_duration", "eval_duration", "done_reason")},
        )

    def pull(self, timeout: float = 3600.0) -> None:
        """Fetch the weights if they are not already local."""
        response = self._client.post(
            f"{self.host}/api/pull",
            json={"model": self.model, "stream": False},
            timeout=timeout,
        )
        if response.status_code != 200:
            raise ModelError(f"could not pull {self.model}: {response.text[:400]}")

    def available(self) -> bool:
        try:
            return self._client.get(f"{self.host}/api/tags", timeout=5.0).status_code == 200
        except httpx.HTTPError:
            return False


def _usage(body: dict[str, Any], model: str) -> Usage:
    prompt = body.get("prompt_eval_count")
    completion = body.get("eval_count")
    if prompt is None and completion is None:
        raise ModelError(
            f"ollama reported no token counts for {model}; refusing to record a run "
            "as free when its cost is unknown"
        )
    return Usage(
        prompt_tokens=int(prompt or 0),
        completion_tokens=int(completion or 0),
        calls=1,
    )
