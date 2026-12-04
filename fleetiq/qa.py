"""Answer plain-English questions from the records and the technical manuals.

Pipeline: understand the question (city, vehicle, fault, intent), then retrieve the
matching records, then build a short factual answer that cites its evidence, then
attach the most relevant manual procedure. Every statement comes from stored data,
so nothing is invented.
"""
from __future__ import annotations

import re
from collections import Counter

from .classifier import classify
from .data import MANUALS
from .entities import extract_entities, first_value
from .search import DOCUMENTS, search
from .taxonomy import FAULTS
from .text_utils import stem, stems

_PROCEDURE_INTENT = re.compile(r"how (to|do|should)|procedure|steps|inspect|troubleshoot|manual")
_REPAIR_WORDS = re.compile(r"replaced|repaired|flushed|cleaned|tensioned|topped up|changed", re.I)
_LEADING_VEHICLE_ID = re.compile(r"^[A-Z0-9-]+:\s*")
_CLAUSE_SPLIT = re.compile(r"[,.]| and ")
MAX_EVIDENCE = 6


def _find_manuals(question: str, fault_key: str | None) -> list[dict]:
    """Rank manual passages by overlap with the question and the detected fault."""
    question_stems = set(stems(question))
    fault_stems = {stem(w) for w in FAULTS[fault_key].words} if fault_key in FAULTS else set()
    ranked = []
    for manual in MANUALS:
        manual_stems = stems(f"{manual['title']} {manual['tags']}")
        score = 2 * sum(s in question_stems for s in manual_stems) + sum(s in fault_stems for s in manual_stems)
        if score:
            ranked.append((score, manual))
    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [m for _, m in ranked]


def _summarise_fixes(records: list[dict]) -> list[tuple[str, int]]:
    """Count repair actions such as "radiator replaced" in maintenance-type records."""
    actions: Counter = Counter()
    for record in records:
        body = _LEADING_VEHICLE_ID.sub("", record["text"])
        for clause in _CLAUSE_SPLIT.split(body):
            if _REPAIR_WORDS.search(clause):
                actions[clause.strip().lower()] += 1
    return actions.most_common(5)


def ask(question: str) -> dict:
    entities = extract_entities(question)
    city = first_value(entities, "CITY")
    vehicle = first_value(entities, "VEHICLE_ID")
    detected = classify(question)["primary"]
    fault = detected if detected["score"] > 0 else None
    wants_procedure = bool(_PROCEDURE_INTENT.search(question.lower()))

    # 1. Structured filtering is precise. Fall back to search by meaning when it finds nothing.
    pool = [d for d in DOCUMENTS
            if (not city or d["city"] == city)
            and (not vehicle or d["vehicleId"] == vehicle)
            and (not fault or d["fault"] == fault["key"] or d["category"] == fault["category"])]
    if not pool:
        pool = search(question, limit=30, city=city)["results"]

    # 2. Build the answer from facts in the retrieved records.
    scope = " ".join(filter(None, [
        fault["name"].lower() if fault else "all", "incidents",
        f"in {city}" if city else "across the fleet", f"for {vehicle}" if vehicle else "",
    ]))
    lines = [f"Found {len(pool)} record(s) of {scope}."]

    per_vehicle = Counter(d["vehicleId"] for d in pool)
    repeat = [(v, c) for v, c in per_vehicle.most_common() if c > 1]
    if not vehicle and repeat:
        lines.append("Vehicles with repeated reports: " + ", ".join(f"{v} ({c}×)" for v, c in repeat[:6]) + ".")
    elif not vehicle and pool:
        lines.append("Vehicles involved: " + ", ".join(list(per_vehicle)[:8]) + ".")

    if pool:
        per_source = Counter(d["source"] for d in pool)
        lines.append("By source: " + ", ".join(f"{s} {c}" for s, c in per_source.items()) + ".")

    fixes = _summarise_fixes([d for d in pool if _REPAIR_WORDS.search(d["text"])])
    if fixes:
        lines.append("Fixes applied historically: " + "; ".join(f"{a} ({c}×)" for a, c in fixes) + ".")

    manuals = _find_manuals(question, fault["key"] if fault else None)[: 2 if wants_procedure else 1]
    if manuals:
        lines.append(f"Recommended procedure ({manuals[0]['title']}): {manuals[0]['text']}")

    # 3. Cite the most recent supporting records.
    evidence_source = pool if (fault or city or vehicle) else search(question, limit=MAX_EVIDENCE)["results"]
    evidence = sorted(evidence_source, key=lambda d: d["date"], reverse=True)[:MAX_EVIDENCE]
    evidence_fields = ("id", "date", "source", "city", "vehicleId", "text", "faultName")

    return {
        "question": question,
        "understood": {"city": city, "vehicle": vehicle, "fault": fault["name"] if fault else None,
                       "intent": "procedure" if wants_procedure else "incident lookup"},
        "answer": "\n".join(lines),
        "evidence": [{k: d[k] for k in evidence_fields} for d in evidence],
        "manuals": [{k: m[k] for k in ("id", "title", "text")} for m in manuals],
    }
