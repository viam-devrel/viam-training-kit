"""Helpers for Viam custom arguments (`--key=value`), which arrive with shell quotes still on."""

from __future__ import annotations

import shlex


def unquote(value: str) -> str:
    """Viam passes `--args=cameras="'a b'"` values through with the shell quotes still on."""
    value = value.strip()
    if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
        value = value[1:-1].strip()
    return value


def words(value: str) -> list[str]:
    """A space-separated list, e.g. cameras="'wrist scene'"."""
    return unquote(value).split()


def shell_words(value: str) -> list[str]:
    """A shell-quoted list, e.g. raw flags to pass through to another tool."""
    return shlex.split(unquote(value))
