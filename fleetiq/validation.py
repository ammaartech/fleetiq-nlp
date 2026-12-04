"""Input validation. Every value that arrives from a client passes through here first.

Limits keep requests small and fast, which protects against abuse and very large payloads.
"""
from __future__ import annotations

import re

MAX_TEXT_CHARS = 2_000      # one driver message / report
MAX_QUERY_CHARS = 300       # search box or question
MAX_BATCH_ITEMS = 50        # records per batch-analyze call
MAX_RESULTS = 50

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ApiError(Exception):
    """An error that is safe to show to the client (no internal details)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def require_text(value, field: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    if not isinstance(value, str):
        raise ApiError(400, f"'{field}' must be a string")
    cleaned = _CONTROL_CHARS.sub("", value).strip()
    if not cleaned:
        raise ApiError(400, f"'{field}' must not be empty")
    if len(cleaned) > max_chars:
        raise ApiError(413, f"'{field}' is too long (max {max_chars} characters)")
    return cleaned


def require_text_list(value, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ApiError(400, f"'{field}' must be a non-empty list of strings")
    if len(value) > MAX_BATCH_ITEMS:
        raise ApiError(413, f"'{field}' has too many items (max {MAX_BATCH_ITEMS})")
    return [require_text(item, f"{field}[{i}]") for i, item in enumerate(value)]


def optional_choice(value, field: str, allowed) -> str | None:
    """Accept only values from a known list (prevents arbitrary filter input)."""
    if value in (None, ""):
        return None
    if value not in allowed:
        raise ApiError(400, f"'{field}' must be one of: {', '.join(allowed)}")
    return value


def optional_int(value, field: str, default: int, low: int = 1, high: int = MAX_RESULTS) -> int:
    if value in (None, ""):
        return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"'{field}' must be a whole number") from None
    if not low <= number <= high:
        raise ApiError(400, f"'{field}' must be between {low} and {high}")
    return number


def optional_float(value, field: str, default: float, low: float, high: float) -> float:
    if value in (None, ""):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ApiError(400, f"'{field}' must be a number") from None
    if not low <= number <= high:
        raise ApiError(400, f"'{field}' must be between {low} and {high}")
    return number


def optional_object(value, field: str) -> dict:
    if value in (None, ""):
        return {}
    if not isinstance(value, dict):
        raise ApiError(400, f"'{field}' must be an object")
    return value
