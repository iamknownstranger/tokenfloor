"""A minimal command-line argument parser.

Supports ``--name=value``, bare ``--flag`` switches, and positional arguments.
"""

from __future__ import annotations

__all__ = ["parse", "ParseError"]


class ParseError(ValueError):
    """The argument vector could not be parsed."""


def _is_flag(token: str) -> bool:
    return token.startswith("-")


def parse(argv: list[str]) -> tuple[dict[str, object], list[str]]:
    """Split ``argv`` into a mapping of flags and a list of positionals.

    ``--name=value`` yields ``{"name": "value"}``; a bare ``--flag`` yields
    ``{"flag": True}``. Everything else is positional, in order.
    """
    flags: dict[str, object] = {}
    positional: list[str] = []

    for token in argv:
        if _is_flag(token):
            body = token.lstrip("-")
            if not body:
                raise ParseError("a bare '-' is not an argument")
            name, sep, value = body.partition("=")
            flags[name] = value if sep else True
        else:
            positional.append(token)

    return flags, positional
