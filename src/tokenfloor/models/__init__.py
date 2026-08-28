"""Inference backends, chosen by name."""

from __future__ import annotations

from .base import Message, ModelClient, ModelError, Reply
from .ollama import DEFAULT_HOST, OllamaClient, normalise_host
from .scripted import ScriptedClient

__all__ = [
    "DEFAULT_HOST",
    "Message",
    "ModelClient",
    "ModelError",
    "OllamaClient",
    "Reply",
    "ScriptedClient",
    "normalise_host",
    "open_model",
]


def open_model(kind: str, model: str, *, host: str = DEFAULT_HOST) -> ModelClient:
    if kind == "ollama":
        return OllamaClient(model, host=host)
    if kind == "scripted":
        raise ModelError(
            "the scripted backend replays a fixed script and has to be constructed "
            "with one; it is not something a sweep can select by name"
        )
    raise ModelError(f"unknown model backend {kind!r}")
