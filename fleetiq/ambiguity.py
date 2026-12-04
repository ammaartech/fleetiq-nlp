"""Detect ambiguous words and pick the most likely meaning from the surrounding words.

Example: "hot" in "engine becomes hot" means a fault, but in "very hot outside" it does not.
"""
from __future__ import annotations

import re

from .taxonomy import AMBIGUOUS_TERMS
from .text_utils import tokenize


def detect_ambiguity(text: str) -> list[dict]:
    lowered = text.lower()
    words = set(tokenize(text))
    findings = []

    for term, senses in AMBIGUOUS_TERMS.items():
        if not re.search(rf"\b{re.escape(term)}\b", lowered):
            continue

        best_sense, best_score = None, 0
        for sense, cues in senses.items():
            score = sum(1 for cue in cues if (cue in lowered if " " in cue else cue in words))
            if score > best_score:
                best_sense, best_score = sense, score

        findings.append({
            "word": term,
            "options": list(senses),
            "resolved": best_sense,
            "note": f'Resolved from context as "{best_sense}"' if best_sense else "Vague term: ask the reporter for specifics",
        })
    return findings


def says_not_a_fault(findings: list[dict]) -> bool:
    """True when context shows the trigger word was not about a fault (e.g. hot weather)."""
    return any("not a fault" in (f["resolved"] or "") for f in findings)
