"""Answer plain-English questions from the records and the technical manuals.

Pipeline: correct spelling, understand the question (city, vehicle, fault, intent), then
retrieve the matching records, then build a short factual answer that cites its evidence,
summarise the evidence with TextRank, and attach the most relevant manual procedure.
Every statement comes from stored data, so nothing is invented.

Conversation memory (chatbot behaviour): the client sends back the previous turn's
"understood" slots as context. A follow-up such as "what fixed them?" or "and in Pune?"
inherits whatever it does not say itself (dialogue-state tracking).
"""
from __future__ import annotations

import re
from collections import Counter

from .classifier import classify
from .data import MANUALS
from .entities import extract_entities, first_value
from .retrieval import retrieve
from .search import DOCUMENTS
from .spelling import correct_text
from .summarize import textrank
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


_FOLLOW_UP = re.compile(r"\b(they|them|those|these|it|its|their|that|same|also|what about|and in|how about)\b|^(and|what about|how about)\b")
_FAULT_BY_NAME = {f.name: key for key, f in FAULTS.items()}


_CITY_QUESTION = re.compile(r"\b(which|what)\s+(city|cities|location|depot)\b|\bwhere\b")


def ask(question: str, context: dict | None = None) -> dict:
    question = correct_text(question)["corrected"]
    entities = extract_entities(question)
    city = first_value(entities, "CITY")
    vehicle = first_value(entities, "VEHICLE_ID")
    detected = classify(question)["primary"]
    fault = detected if detected["score"] > 0 else None
    wants_procedure = bool(_PROCEDURE_INTENT.search(question.lower()))

    # Dialogue memory: a follow-up question inherits the slots it leaves out.
    inherited = []
    context = context or {}
    is_follow_up = bool(_FOLLOW_UP.search(question.lower())) or not (city or vehicle or fault)
    if context and is_follow_up:
        if not city and context.get("city"):
            city = context["city"]; inherited.append("city")
        if not vehicle and context.get("vehicle"):
            vehicle = context["vehicle"]; inherited.append("vehicle")
        if not fault and context.get("fault") in _FAULT_BY_NAME:
            key = _FAULT_BY_NAME[context["fault"]]
            fault = {"key": key, "name": FAULTS[key].name, "category": FAULTS[key].category}
            inherited.append("fault")

    # 1. Structured filtering is precise. Fall back to search by meaning when it finds nothing.
    pool = [d for d in DOCUMENTS
            if (not city or d["city"] == city)
            and (not vehicle or d["vehicleId"] == vehicle)
            and (not fault or d["fault"] == fault["key"] or d["category"] == fault["category"])]
    if not pool:
        pool = retrieve(question, "hybrid", limit=30, city=city)["results"]

    # 2. Build the answer from facts in the retrieved records.
    scope = " ".join(filter(None, [
        fault["name"].lower() if fault else "all", "incidents",
        f"in {city}" if city else "across the fleet", f"for {vehicle}" if vehicle else "",
    ]))
    lines = [f"Found {len(pool)} record(s) of {scope}."]

    if not city and pool:
        # "Which city ...?" gets the direct answer first; otherwise the breakdown is still useful.
        per_city = Counter(d["city"] for d in pool).most_common()
        breakdown = ", ".join(f"{c} {n}" for c, n in per_city)
        if _CITY_QUESTION.search(question.lower()):
            top = per_city[0][1]
            leaders = [c for c, n in per_city if n == top]
            who = leaders[0] if len(leaders) == 1 else " and ".join([", ".join(leaders[:-1]), leaders[-1]])
            each = " each" if len(leaders) > 1 else ""
            lines.append(f"Most affected: {who} ({top} records{each}). By city: {breakdown}.")
        else:
            lines.append(f"By city: {breakdown}.")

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
    evidence_source = pool if (fault or city or vehicle) else retrieve(question, "hybrid", limit=MAX_EVIDENCE)["results"]
    evidence = sorted(evidence_source, key=lambda d: d["date"], reverse=True)[:MAX_EVIDENCE]
    evidence_fields = ("id", "date", "source", "city", "vehicleId", "text", "faultName")
    distinct_texts = list(dict.fromkeys(d["text"] for d in pool))[:40]

    return {
        "question": question,
        "understood": {"city": city, "vehicle": vehicle, "fault": fault["name"] if fault else None,
                       "intent": "procedure" if wants_procedure else "incident lookup", "inherited": inherited},
        "answer": "\n".join(lines),
        "summary": textrank(distinct_texts, top_k=3)["summary"],
        "evidence": [{k: d[k] for k in evidence_fields} for d in evidence],
        "manuals": [{k: m[k] for k in ("id", "title", "text")} for m in manuals],
    }
