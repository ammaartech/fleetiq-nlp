"""Dashboard figures and duplicate / repeat-failure detection."""
from __future__ import annotations

from collections import Counter, defaultdict

from .search import DOCUMENTS

# Delivery delays are customer-impact records, not vehicle faults, so they are not grouped.
_EXCLUDED_FROM_GROUPING = {"delay"}
_RECENT_FIELDS = ("id", "date", "source", "city", "vehicleId", "text", "faultName", "severity")


def duplicate_groups() -> list[dict]:
    """Group records that describe the same fault on the same vehicle, however they were worded."""
    groups: dict[tuple, list] = defaultdict(list)
    for doc in DOCUMENTS:
        if doc["fault"] not in _EXCLUDED_FROM_GROUPING:
            groups[(doc["vehicleId"], doc["fault"])].append(doc)

    result = [{
        "vehicleId": docs[0]["vehicleId"], "city": docs[0]["city"], "fault": docs[0]["faultName"],
        "count": len(docs), "sources": list(dict.fromkeys(d["source"] for d in docs)),
        "records": [{k: d[k] for k in ("id", "date", "source", "text")} for d in docs],
    } for docs in groups.values() if len(docs) > 1]
    return sorted(result, key=lambda g: g["count"], reverse=True)


def dashboard_stats() -> dict:
    def count_by(field: str) -> dict:
        return dict(Counter(d[field] for d in DOCUMENTS))

    groups = duplicate_groups()
    return {
        "total": len(DOCUMENTS),
        "byCategory": count_by("category"),
        "byFault": count_by("faultName"),
        "byCity": count_by("city"),
        "bySource": count_by("source"),
        "bySeverity": count_by("severity"),
        "duplicateGroups": len(groups),
        "recordsInDuplicates": sum(g["count"] for g in groups),
        "topRepeat": groups[:8],
        "recent": [{k: d[k] for k in _RECENT_FIELDS} for d in reversed(DOCUMENTS[-8:])],
    }
