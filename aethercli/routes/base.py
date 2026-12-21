"""Shared helpers for the local HTTP route modules."""
from __future__ import annotations

from typing import Any


class RequestError(Exception):
    """Client-facing HTTP error with a safe JSON message."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def parse_int_field(
    value: object,
    field: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Strictly parse a JSON integer / numeric string without unsafe casts."""
    if value is None or value == "":
        if default is not None:
            return default
        raise RequestError(400, f"{field} is required")
    if isinstance(value, bool):
        raise RequestError(400, f"{field} must be an integer")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise RequestError(400, f"{field} must be an integer")
        parsed = int(value)
    elif isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text[:1] in ("+", "-") else text
        if not (digits.isascii() and digits.isdigit()):
            raise RequestError(400, f"{field} must be an integer")
        parsed = int(text, 10)
    else:
        raise RequestError(400, f"{field} must be an integer")
    if minimum is not None and parsed < minimum:
        raise RequestError(400, f"{field} must be >= {minimum}")
    if maximum is not None and parsed > maximum:
        raise RequestError(400, f"{field} must be <= {maximum}")
    return parsed


def require_text(data: dict[str, Any], field: str, *, default: str | None = None) -> str:
    """Return a stripped string field, raising a validation error when missing."""
    raw = data.get(field)
    if raw is None:
        if default is not None:
            return default
        raise RequestError(400, f"{field} is required")
    if not isinstance(raw, str):
        raise RequestError(400, f"{field} must be a string")
    text = raw.strip()
    if not text and default is None:
        raise RequestError(400, f"{field} must not be empty")
    return text


def optional_text(data: dict[str, Any], field: str) -> str:
    raw = data.get(field)
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise RequestError(400, f"{field} must be a string")
    return raw.strip()


def optional_bool(data: dict[str, Any], field: str, *, default: bool = False) -> bool:
    raw = data.get(field)
    if raw is None:
        return default
    if not isinstance(raw, bool):
        raise RequestError(400, f"{field} must be a boolean")
    return raw
