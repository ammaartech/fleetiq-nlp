"""Dashboard figures, the triage queue and duplicate / repeat-failure detection."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, timedelta

from .search import DOCUMENTS
from .taxonomy import SEVERITY_LABELS

# Delivery delays are customer-impact records, not vehicle faults, so they are not grouped.
_EXCLUDED_FROM_GROUPING = {"delay"}
RECORD_FIELDS = ("id", "date", "source", "city", "vehicleId", "cargo", "text", "faultName", "category",
                 "severity", "severityLevel")
TRIAGE_SIZE = 10


def _public(doc: dict) -> dict:
    return {k: doc[k] for k in RECORD_FIELDS}


def duplicate_groups() -> list[dict]:
    """Group records that describe the same fault on the same vehicle, however they were worded."""
    groups: dict[tuple, list] = defaultdict(list)
    for doc in DOCUMENTS:
        if doc["fault"] not in _EXCLUDED_FROM_GROUPING:
            groups[(doc["vehicleId"], doc["fault"])].append(doc)

    result = [{
        "vehicleId": docs[0]["vehicleId"], "city": docs[0]["city"], "fault": docs[0]["faultName"],
        "category": docs[0]["category"], "count": len(docs),
        "firstSeen": docs[0]["date"], "lastSeen": docs[-1]["date"],
        "sources": list(dict.fromkeys(d["source"] for d in docs)),
        "records": [_public(d) for d in docs],
    } for docs in groups.values() if len(docs) > 1]
    return sorted(result, key=lambda g: (g["count"], g["lastSeen"]), reverse=True)


def list_records(severity: str | None = None, city: str | None = None, category: str | None = None) -> list[dict]:
    """All records, most urgent first (severity, then most recent)."""
    docs = [d for d in DOCUMENTS
            if (not severity or d["severity"] == severity)
            and (not city or d["city"] == city)
            and (not category or d["category"] == category)]
    docs.sort(key=lambda d: (d["severityLevel"], d["date"]), reverse=True)
    return [_public(d) for d in docs]


def _weekly_volume() -> list[dict]:
    """Records per week (weeks start on Monday), split by severity."""
    weeks: dict[str, Counter] = defaultdict(Counter)
    for doc in DOCUMENTS:
        day = date.fromisoformat(doc["date"])
        week_start = (day - timedelta(days=day.weekday())).isoformat()
        weeks[week_start][doc["severity"]] += 1
    return [{"week": week, "total": sum(counts.values()), **{label: counts.get(label, 0) for label in SEVERITY_LABELS}}
            for week, counts in sorted(weeks.items())]


def _city_by_category() -> dict:
    matrix: dict[str, Counter] = defaultdict(Counter)
    for doc in DOCUMENTS:
        matrix[doc["city"]][doc["category"]] += 1
    return {city: dict(counts) for city, counts in matrix.items()}


def dashboard_stats() -> dict:
    def count_by(field: str) -> dict:
        return dict(Counter(d[field] for d in DOCUMENTS))

    groups = duplicate_groups()
    return {
        "total": len(DOCUMENTS),
        "vehicles": len({d["vehicleId"] for d in DOCUMENTS}),
        "dateRange": [DOCUMENTS[0]["date"], DOCUMENTS[-1]["date"]],
        "byCategory": count_by("category"),
        "byFault": count_by("faultName"),
        "byCity": count_by("city"),
        "bySource": count_by("source"),
        "bySeverity": count_by("severity"),
        "weekly": _weekly_volume(),
        "cityCategory": _city_by_category(),
        "duplicateGroups": len(groups),
        "recordsInDuplicates": sum(g["count"] for g in groups),
        "repeatGroups": groups,
        "triage": list_records()[:TRIAGE_SIZE],
    }
