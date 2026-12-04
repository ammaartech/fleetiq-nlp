"""Named-entity extraction: pull structured fields out of free text.

Solves "manual extraction of vehicle details". Each entity has a type, the exact text
found, a normalised value and its character position (so the UI can highlight it).
"""
from __future__ import annotations

import re
from typing import Callable

from .taxonomy import CITY_ALIASES, COMPONENTS, REPAIR_ACTIONS


def _alternation(words) -> str:
    """Build a regex "a|b|c" with longest words first, so "brake pads" wins over "brake"."""
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


# (entity type, compiled pattern, function that turns a match into a normalised value)
_RULES: list[tuple[str, re.Pattern, Callable[[re.Match], str]]] = [
    ("VEHICLE_ID", re.compile(r"\b([A-Z]{2})[-\s]?(\d{1,2})[-\s]?([A-Z]{1,3})[-\s]?(\d{4})\b", re.I),
     lambda m: f"{m[1]}-{m[2].zfill(2)}-{m[3]}-{m[4]}".upper()),        # Indian registration, e.g. KA-01-AB-1234
    ("TEMPERATURE", re.compile(r"\b(\d{2,3})\s?(°\s?c|deg(?:rees)?\s?c?|celsius)\b", re.I), lambda m: f"{m[1]} °C"),
    ("VOLTAGE", re.compile(r"\b(\d{1,2}(?:\.\d)?)\s?v(?:olts?)?\b", re.I), lambda m: f"{m[1]} V"),
    ("DISTANCE", re.compile(r"\b(\d{1,4})\s?(km|kms|kilomet(?:er|re)s?)\b", re.I), lambda m: f"{m[1]} km"),
    ("DURATION", re.compile(r"\b(\d{1,3})\s?(hours?|hrs?|days?|minutes?|mins?)\b", re.I), lambda m: m[0]),
    ("DATE", re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|today|yesterday)\b", re.I), lambda m: m[0]),
    ("CITY", re.compile(rf"\b({_alternation(CITY_ALIASES)})\b", re.I), lambda m: CITY_ALIASES[m[0].lower()]),
    ("CARGO", re.compile(r"\b(pharma(?:ceutical)?s?|medicines?|automobile components?|auto parts|raw materials?|"
                         r"consumer goods|e-?commerce|parcels?)\b", re.I), lambda m: m[0]),
    ("COMPONENT", re.compile(rf"\b({_alternation(COMPONENTS)})s?\b", re.I), lambda m: m[1].lower()),
    ("ACTION", re.compile(rf"\b({_alternation(REPAIR_ACTIONS)})\b", re.I), lambda m: m[0].lower()),
]


def extract_entities(text: str) -> list[dict]:
    """Return all entities in reading order, with overlapping matches removed."""
    found = []
    for entity_type, pattern, normalise in _RULES:
        for m in pattern.finditer(text):
            found.append({"type": entity_type, "text": m[0], "value": normalise(m), "start": m.start(), "end": m.end()})

    # When two matches overlap, keep the one that starts first (and the longer one on a tie).
    found.sort(key=lambda e: (e["start"], -e["end"]))
    result: list[dict] = []
    for entity in found:
        if not result or entity["start"] >= result[-1]["end"]:
            result.append(entity)
    return result


def first_value(entities: list[dict], entity_type: str) -> str | None:
    """Convenience: the value of the first entity of a given type, or None."""
    return next((e["value"] for e in entities if e["type"] == entity_type), None)
