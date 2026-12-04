"""URL-to-function mapping. Each route validates its input, then calls the NLP service.

Used both by the Vercel functions in /api and by the local dev_server.py, so the
behaviour is identical in development and production.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import service
from .validation import (MAX_QUERY_CHARS, ApiError, optional_choice, optional_int, require_text,
                         require_text_list)


@dataclass(frozen=True)
class Route:
    methods: tuple[str, ...]
    run: Callable[[dict], dict]


def _analyze(params: dict) -> dict:
    """POST {"text": "..."} for one record, or {"texts": ["...", ...]} for a batch."""
    if "texts" in params:
        return {"results": [service.analyze(t) for t in require_text_list(params["texts"], "texts")]}
    return service.analyze(require_text(params.get("text"), "text"))


def _search(params: dict) -> dict:
    """GET or POST {"q": "...", "city"?, "source"?, "category"?, "limit"?}."""
    meta = service.METADATA
    query = params.get("q") or ""
    if query:
        query = require_text(query, "q", MAX_QUERY_CHARS)
    return service.search(
        query,
        limit=optional_int(params.get("limit"), "limit", default=15),
        city=optional_choice(params.get("city"), "city", meta["cities"]),
        source=optional_choice(params.get("source"), "source", meta["sources"]),
        category=optional_choice(params.get("category"), "category", meta["categories"]),
    )


def _ask(params: dict) -> dict:
    """GET or POST {"question": "..."}."""
    return service.ask(require_text(params.get("question"), "question", MAX_QUERY_CHARS))


def _stats(_params: dict) -> dict:
    """GET: dashboard figures and filter options."""
    return service.stats()


ROUTES: dict[str, Route] = {
    "/api/analyze": Route(("POST",), _analyze),
    "/api/search": Route(("GET", "POST"), _search),
    "/api/ask": Route(("GET", "POST"), _ask),
    "/api/stats": Route(("GET",), _stats),
}


def resolve(path: str) -> Route:
    route = ROUTES.get(path.rstrip("/"))
    if route is None:
        raise ApiError(404, "Not found")
    return route
