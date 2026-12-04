"""Spelling error detection and correction.  [Syllabus Module 1]

Drivers type fast on phones: "radiater leking, engin overheting". Misspelt words break
keyword matching, so we fix them first.

Detection:  a word is suspicious if it is alphabetic, at least 4 letters long, not in our
            domain vocabulary, and not a whole word in BERT's 30,522-word vocabulary
            (that vocabulary stands in for a general English dictionary).
Correction: noisy-channel model. Candidates are domain words within a small minimum edit
            distance (Damerau-Levenshtein: insert, delete, substitute, swap neighbours).
            We pick the smallest distance, then the most frequent word.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache

from .bert import model as bert_model
from .data import MANUALS, RECORDS
from .taxonomy import COMPONENTS, FAULTS, REPAIR_ACTIONS

_WORD = re.compile(r"[A-Za-z]+")


def edit_distance(a: str, b: str) -> int:
    """Minimum edit distance by dynamic programming (optimal string alignment variant)."""
    rows, cols = len(a) + 1, len(b) + 1
    d = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        d[i][0] = i
    for j in range(cols):
        d[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1,         # deletion
                          d[i][j - 1] + 1,         # insertion
                          d[i - 1][j - 1] + cost)  # substitution
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)  # transposition
    return d[-1][-1]


@lru_cache(maxsize=1)
def _domain_vocabulary() -> Counter:
    words: Counter = Counter()
    for text in [r["text"] for r in RECORDS] + [m["text"] + " " + m["title"] for m in MANUALS]:
        words.update(w.lower() for w in _WORD.findall(text))
    for fault in FAULTS.values():
        for item in fault.words + fault.phrases:
            words.update(_WORD.findall(item.lower()))
    for item in COMPONENTS + REPAIR_ACTIONS:
        words.update(_WORD.findall(item))
    # add regular inflections of domain words (leak -> leaking, leaked, leaks)
    for base in [w for w in list(words) if w.isalpha() and len(w) >= 4]:
        stem = base[:-1] if base.endswith("e") else base
        for form in (stem + "ing", stem + "ed", base + "s"):
            words.setdefault(form, 1)
    return words


@lru_cache(maxsize=1)
def _english_words() -> frozenset:
    return frozenset(t for t in bert_model().tokenizer.vocab if t.isalpha())


def _max_distance(word: str) -> int:
    return 1 if len(word) <= 5 else 2


def correct_word(word: str) -> str | None:
    """Return the correction for a misspelt word, or None if the word looks fine."""
    lower = word.lower()
    vocab = _domain_vocabulary()
    if len(lower) < 4 or not lower.isalpha() or lower in vocab or lower in _english_words():
        return None
    limit = _max_distance(lower)
    best_key, best_word = None, None
    # Domain words may be up to 2 edits away; general English words (same first letter) only 1.
    candidates = [(w, f, 0, limit) for w, f in vocab.items()]
    candidates += [(w, 0, 1, 1) for w in _english_words() if w[:1] == lower[:1] and len(w) >= 3]
    for candidate, freq, is_general, max_dist in candidates:
        if abs(len(candidate) - len(lower)) > max_dist or len(candidate) < 3:
            continue
        dist = edit_distance(lower, candidate)
        key = (dist, is_general, -freq)   # fewest edits, then domain words, then most frequent
        if dist <= max_dist and (best_key is None or key < best_key):
            best_key, best_word = key, candidate
    return best_word


def correct_text(text: str) -> dict:
    """Correct every misspelt word. Returns the corrected text and the list of changes."""
    corrections = []

    def fix(match: re.Match) -> str:
        original = match.group(0)
        suggestion = correct_word(original)
        if not suggestion:
            return original
        if original[0].isupper():
            suggestion = suggestion.capitalize()
        corrections.append({"original": original, "corrected": suggestion,
                            "distance": edit_distance(original.lower(), suggestion.lower()), "position": match.start()})
        return suggestion

    corrected = _WORD.sub(fix, text)
    return {"corrected": corrected, "corrections": corrections, "changed": bool(corrections)}
