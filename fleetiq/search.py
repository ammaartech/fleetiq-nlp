"""Search that matches on meaning as well as keywords.

How it works:
1. Every record is classified once at start-up and tagged with concept tokens
   (e.g. "@overheat", "@cat_Cooling System") in addition to its own words.
2. A query is classified the same way, so "motor getting heated" carries the
   "@overheat" concept and matches "coolant boiling" even with no shared words.
3. Records are ranked by TF-IDF cosine similarity (rare, specific words count more).
"""
from __future__ import annotations

import math
from collections import Counter

from .classifier import classify, triage
from .data import RECORDS
from .entities import extract_entities, first_value
from .text_utils import stems

MIN_SCORE = 0.05
SAME_VEHICLE_BOOST = 0.5
CONCEPT_WEIGHT = 3


def _enrich(record: dict) -> dict:
    """Attach the NLP results to a stored record."""
    cls = classify(record["text"])["primary"]
    severity = triage(record["text"], cls["key"])
    return {**record, "fault": cls["key"], "faultName": cls["name"], "category": cls["category"],
            "severity": severity["label"], "severityLevel": severity["level"]}


DOCUMENTS: list[dict] = [_enrich(r) for r in RECORDS]


def _document_terms(doc: dict) -> list[str]:
    concept = f"@{doc['fault']}"
    return stems(doc["text"]) + [concept, concept, f"@cat_{doc['category']}"]


class TfidfIndex:
    def __init__(self, documents: list[dict]):
        term_counts = [Counter(_document_terms(d)) for d in documents]
        doc_freq = Counter(term for counts in term_counts for term in counts)
        n = len(documents)
        self._idf = {term: math.log((n + 1) / (df + 1)) + 1 for term, df in doc_freq.items()}
        self._default_idf = math.log(n + 1) + 1
        self._vectors = [self._weigh(counts) for counts in term_counts]

    def _weigh(self, counts: Counter) -> tuple[dict, float]:
        vector = {t: (1 + math.log(c)) * self._idf.get(t, self._default_idf) for t, c in counts.items()}
        norm = math.sqrt(sum(w * w for w in vector.values())) or 1.0
        return vector, norm

    def similarity(self, query_counts: Counter) -> list[float]:
        q_vec, q_norm = self._weigh(query_counts)
        scores = []
        for d_vec, d_norm in self._vectors:
            dot = sum(w * d_vec.get(t, 0.0) for t, w in q_vec.items())
            scores.append(dot / (q_norm * d_norm))
        return scores


_INDEX = TfidfIndex(DOCUMENTS)


def search(query: str, limit: int = 10, city: str | None = None, source: str | None = None,
           category: str | None = None) -> dict:
    """Rank stored records by relevance to the query, with optional filters."""
    counts = Counter(stems(query))
    concepts = []
    cls = classify(query)["primary"]
    if cls["score"] > 0:
        counts[f"@{cls['key']}"] = CONCEPT_WEIGHT
        counts[f"@cat_{cls['category']}"] = 1
        concepts.append(cls["name"])

    vehicle = first_value(extract_entities(query), "VEHICLE_ID")
    results = []
    for doc, score in zip(DOCUMENTS, _INDEX.similarity(counts)):
        if vehicle and doc["vehicleId"] == vehicle:
            score += SAME_VEHICLE_BOOST
        if score <= MIN_SCORE or doc["text"] == query:
            continue
        if (city and doc["city"] != city) or (source and doc["source"] != source) or (category and doc["category"] != category):
            continue
        results.append({**doc, "score": round(score, 3)})

    results.sort(key=lambda d: d["score"], reverse=True)
    return {"query": query, "expandedConcepts": concepts, "results": results[:limit]}
