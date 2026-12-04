"""Word-sense disambiguation (WSD) for vague words such as "hot", "stopped", "leak".  [Syllabus Module 3]

Two methods run side by side:

1. Simplified Lesk (knowledge-based): count the words shared between the message and each
   sense's signature (its gloss plus cue words). The sense with the largest overlap wins.
2. BERT (contextual embeddings): embed the whole message and each sense's gloss with the
   MiniLM transformer and pick the gloss with the highest cosine similarity. Because the
   transformer reads the full context, it works even when the message and gloss share no words.

Final decision: BERT similarity plus a small bonus per Lesk overlap word, so both signals count.
Example: "It is very hot outside today" -> ambient weather (not a fault).
"""
from __future__ import annotations

import re
from functools import lru_cache

from . import bert
from .taxonomy import AMBIGUOUS_TERMS
from .text_utils import stems

LESK_WEIGHT = 0.03


@lru_cache(maxsize=None)
def _gloss_vectors(term: str):
    return bert.embed([s.gloss for s in AMBIGUOUS_TERMS[term]])


def _lesk_scores(term: str, context: set[str]) -> list[int]:
    target = {term, *stems(term)}
    scores = []
    for sense in AMBIGUOUS_TERMS[term]:
        signature = set(stems(sense.gloss + " " + " ".join(sense.cues))) - target
        scores.append(len(signature & context))
    return scores


def detect_ambiguity(text: str, sentence_vector=None) -> list[dict]:
    lowered = text.lower()
    context = set(stems(text))
    findings = []
    for term, senses in AMBIGUOUS_TERMS.items():
        if not re.search(rf"\b{re.escape(term)}\b", lowered):
            continue
        if not senses:
            findings.append({"word": term, "options": [], "resolved": None, "isFault": True,
                             "lesk": {}, "bert": {}, "note": "Vague term: ask the reporter for specifics"})
            continue

        if sentence_vector is None:
            sentence_vector = bert.embed([text])[0]
        bert_scores = [float(x) for x in _gloss_vectors(term) @ sentence_vector]
        lesk_scores = _lesk_scores(term, context)
        combined = [b + LESK_WEIGHT * l for b, l in zip(bert_scores, lesk_scores)]
        best = max(range(len(senses)), key=lambda i: combined[i])
        lesk_best = max(range(len(senses)), key=lambda i: lesk_scores[i])
        findings.append({
            "word": term,
            "options": [s.name for s in senses],
            "resolved": senses[best].name,
            "isFault": senses[best].is_fault,
            "lesk": {s.name: lesk_scores[i] for i, s in enumerate(senses)},
            "bert": {s.name: round(bert_scores[i], 3) for i, s in enumerate(senses)},
            "leskChoice": senses[lesk_best].name if lesk_scores[lesk_best] > 0 else None,
            "bertChoice": senses[max(range(len(senses)), key=lambda i: bert_scores[i])].name,
            "note": f'Resolved from context as "{senses[best].name}"',
        })
    return findings


def says_not_a_fault(findings: list[dict]) -> bool:
    """True when context shows the trigger word was not about a fault (e.g. hot weather)."""
    return any(f["resolved"] and not f["isFault"] for f in findings)
