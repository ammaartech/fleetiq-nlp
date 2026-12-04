"""Public entry points of the NLP engine. The API layer calls only these functions."""
from __future__ import annotations

from .ambiguity import detect_ambiguity, says_not_a_fault
from .analytics import dashboard_stats
from .classifier import NO_FAULT, classify, triage
from .data import CARGO_TYPES, CITIES, SOURCES
from .entities import extract_entities
from .qa import ask
from .search import search
from .taxonomy import FAULTS
from .text_utils import stem, tokenize

__all__ = ["analyze", "search", "ask", "stats"]

SIMILAR_INCIDENTS = 4


def analyze(text: str) -> dict:
    """Run the full NLP pipeline on one piece of text."""
    classification = classify(text)
    primary, secondary = classification["primary"], classification["secondary"]
    ambiguity = detect_ambiguity(text)

    # A weak match that context shows is not a fault (e.g. "very hot outside") is overridden.
    if primary["score"] <= 2 and says_not_a_fault(ambiguity):
        primary = {**NO_FAULT, "evidence": [a["word"] for a in ambiguity]}
        secondary = []

    tokens = tokenize(text)
    return {
        "text": text,
        "normalized": {"tokens": tokens, "stems": [stem(t) for t in tokens]},
        "canonicalFault": primary["name"],
        "category": primary["category"],
        "confidence": primary["confidence"],
        "evidence": primary["evidence"],
        "secondary": [{"name": s["name"], "category": s["category"], "confidence": s["confidence"]} for s in secondary],
        "entities": extract_entities(text),
        "ambiguity": ambiguity,
        "severity": triage(text, primary["key"]),
        "similar": search(text, limit=SIMILAR_INCIDENTS)["results"],
    }


METADATA = {
    "cities": list(CITIES),
    "cargo": list(CARGO_TYPES),
    "sources": list(SOURCES),
    "categories": list(dict.fromkeys(f.category for f in FAULTS.values())),
}


def stats() -> dict:
    return {**dashboard_stats(), "meta": METADATA}
