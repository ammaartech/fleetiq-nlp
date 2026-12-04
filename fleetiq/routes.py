"""URL-to-function mapping. Each route validates its input, then calls the NLP service.

Used both by the Vercel functions in /api and by the local dev_server.py, so the
behaviour is identical in development and production.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import service
from .fsa import run as validate_plate
from .validation import (MAX_QUERY_CHARS, ApiError, optional_choice, optional_float, optional_int, optional_object,
                         require_text, require_text_list)

LAB_TOOLS = ("positional", "attention", "generate", "neighbours", "embeddings", "topics", "evaluation", "summarize", "fsa")
MAX_SUMMARY_CHARS = 6_000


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
        model=optional_choice(params.get("model"), "model", meta["searchModels"]) or "hybrid",
        limit=optional_int(params.get("limit"), "limit", default=15),
        city=optional_choice(params.get("city"), "city", meta["cities"]),
        source=optional_choice(params.get("source"), "source", meta["sources"]),
        category=optional_choice(params.get("category"), "category", meta["categories"]),
    )


def _ask(params: dict) -> dict:
    """POST {"question": "...", "context"?: {"city", "vehicle", "fault"}} (context = previous turn)."""
    meta = service.METADATA
    raw = optional_object(params.get("context"), "context")
    context = {
        "city": optional_choice(raw.get("city"), "context.city", meta["cities"]),
        "fault": optional_choice(raw.get("fault"), "context.fault", meta["faults"]),
        "vehicle": None,
    }
    vehicle = raw.get("vehicle")
    if vehicle not in (None, ""):
        if not isinstance(vehicle, str) or len(vehicle) > 20 or not validate_plate(vehicle)["accepted"]:
            raise ApiError(400, "'context.vehicle' must be a valid registration number")
        context["vehicle"] = vehicle
    return service.ask(require_text(params.get("question"), "question", MAX_QUERY_CHARS), context)


def _lab(params: dict) -> dict:
    """POST {"tool": one of LAB_TOOLS, ...tool parameters}."""
    tool = optional_choice(params.get("tool"), "tool", LAB_TOOLS)
    if not tool:
        raise ApiError(400, f"'tool' is required: one of {', '.join(LAB_TOOLS)}")
    args: dict = {}
    if tool == "positional":
        args = {"positions": optional_int(params.get("positions"), "positions", 32, 4, 64),
                "dims": optional_int(params.get("dims"), "dims", 64, 8, 128)}
    elif tool == "attention":
        args = {"text": require_text(params.get("text"), "text", MAX_QUERY_CHARS),
                "layer": optional_int(params.get("layer"), "layer", 5, 0, 5),
                "head": None if params.get("head") in (None, "", "avg") else optional_int(params.get("head"), "head", 0, 0, 11)}
    elif tool == "generate":
        args = {"prompt": "" if params.get("prompt") in (None, "") else require_text(params.get("prompt"), "prompt", 100),
                "temperature": optional_float(params.get("temperature"), "temperature", 1.0, 0.1, 3.0),
                "seed": None if params.get("seed") in (None, "") else optional_int(params.get("seed"), "seed", 0, 0, 10**6)}
    elif tool == "neighbours":
        args = {"word": require_text(params.get("word"), "word", 40).lower()}
    elif tool == "summarize":
        args = {"text": require_text(params.get("text"), "text", MAX_SUMMARY_CHARS),
                "sentences": optional_int(params.get("sentences"), "sentences", 3, 1, 10)}
    elif tool == "fsa":
        args = {"plate": require_text(params.get("plate"), "plate", 20)}
    return service.lab(tool, args)


def _records(params: dict) -> dict:
    """GET: every record, most urgent first. Optional filters: severity, city, category."""
    meta = service.METADATA
    return service.records(
        severity=optional_choice(params.get("severity"), "severity", meta["severities"]),
        city=optional_choice(params.get("city"), "city", meta["cities"]),
        category=optional_choice(params.get("category"), "category", meta["categories"]),
    )


def _stats(_params: dict) -> dict:
    """GET: dashboard figures and filter options."""
    return service.stats()


ROUTES: dict[str, Route] = {
    "/api/analyze": Route(("POST",), _analyze),
    "/api/search": Route(("GET", "POST"), _search),
    "/api/ask": Route(("POST",), _ask),
    "/api/lab": Route(("POST",), _lab),
    "/api/stats": Route(("GET",), _stats),
    "/api/records": Route(("GET",), _records),
}


def resolve(path: str) -> Route:
    route = ROUTES.get(path.rstrip("/"))
    if route is None:
        raise ApiError(404, "Not found")
    return route
