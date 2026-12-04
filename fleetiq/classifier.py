"""Map free text to a canonical fault, its category, a confidence score and a severity level.

This solves "different words describing the same fault": "Motor is getting heated",
"Coolant is boiling" and "Temperature crossed the red mark" all become Engine Overheating.
"""
from __future__ import annotations

import re

from .taxonomy import FAULTS, SEVERITY_ACTIONS, SEVERITY_LABELS
from .text_utils import stem, stems

PHRASE_WEIGHT = 3  # a full phrase match is strong evidence
WORD_WEIGHT = 1    # a single keyword is weak evidence
MIN_SECONDARY_SCORE = 2

_FAULT_WORD_STEMS = {key: {stem(w) for w in fault.words} for key, fault in FAULTS.items()}

UNCLASSIFIED = {"key": "unknown", "name": "Unclassified", "category": "General", "score": 0, "confidence": 0.0, "evidence": []}
NO_FAULT = {"key": "none", "name": "No fault detected", "category": "General", "score": 0, "confidence": 0.9, "evidence": []}


def classify(text: str) -> dict:
    """Score the text against every fault and return the best match plus runners-up.

    Returns {"primary": match, "secondary": [match, ...]}, where each match contains
    key, name, category, score, confidence (0-1) and evidence (the words that matched).
    """
    lowered = text.lower()
    text_stems = stems(text)
    matches = []

    for key, fault in FAULTS.items():
        score = 0
        evidence: list[str] = []
        for phrase in fault.phrases:
            if phrase in lowered:
                score += PHRASE_WEIGHT
                evidence.append(phrase)
        for s in text_stems:
            if s in _FAULT_WORD_STEMS[key]:
                score += WORD_WEIGHT
                if not any(s in e for e in evidence):
                    evidence.append(s)
        if score:
            matches.append({"key": key, "name": fault.name, "category": fault.category,
                            "score": score, "evidence": list(dict.fromkeys(evidence))})

    matches.sort(key=lambda m: m["score"], reverse=True)
    total = sum(m["score"] for m in matches) or 1
    for m in matches:
        m["confidence"] = round(m["score"] / total, 2)

    primary = matches[0] if matches else dict(UNCLASSIFIED)
    secondary = [m for m in matches[1:3] if m["score"] >= MIN_SECONDARY_SCORE]
    return {"primary": primary, "secondary": secondary}


_CRITICAL_PATTERN = re.compile(r"injur|fire|smoke from bonnet|brakes? (are )?not working|no brakes")
_SENSITIVE_CARGO_PATTERN = re.compile(r"pharma|medicine|cold chain")
_HIGH_PATTERN = re.compile(r"red mark|exceeds threshold|steam|boiling")


def triage(text: str, fault_key: str) -> dict:
    """Assign a severity level and the recommended next action.

    The fault's base severity is raised when the text contains danger signals
    (injury, fire, brakes not working) or sensitive cargo (pharmaceuticals).
    """
    if fault_key in FAULTS:
        level = FAULTS[fault_key].severity
    else:
        level = 0 if fault_key == "none" else 1

    lowered = text.lower()
    if _CRITICAL_PATTERN.search(lowered):
        level = 4
    if _SENSITIVE_CARGO_PATTERN.search(lowered) and level < 3:
        level = 3
    if _HIGH_PATTERN.search(lowered) and level < 3:
        level = 3

    return {"level": level, "label": SEVERITY_LABELS[level], "action": SEVERITY_ACTIONS[level]}
