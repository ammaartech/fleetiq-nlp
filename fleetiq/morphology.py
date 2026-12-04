"""Morphological parsing: split a word into root + affixes and name the grammatical feature.  [Syllabus Module 1]

Examples:
    overheating -> over- + heat + -ing   (prefix "over" = excess; PROGRESSIVE)
    replaced    -> replace + -ed         (PAST; the silent "e" is restored)
    tyres       -> tyre + -s             (PLURAL)
    punctured   -> puncture + -ed        (PAST)

Rules are tried longest suffix first; a candidate root is accepted when it is a known
word (domain vocabulary or BERT's English vocabulary), with spelling rules for a
restored final "e", doubled consonants ("slipping" -> "slip") and "y"/"ies".
"""
from __future__ import annotations

from .spelling import _domain_vocabulary, _english_words

SUFFIXES = [
    ("ings", "PROGRESSIVE+PLURAL"), ("ing", "PROGRESSIVE / GERUND"), ("edly", "ADVERB (from past)"),
    ("ed", "PAST / PARTICIPLE"), ("ies", "PLURAL / 3SG"), ("s", "PLURAL / 3SG"), ("es", "PLURAL / 3SG"),
    ("ly", "ADVERB"), ("er", "COMPARATIVE / AGENT"), ("est", "SUPERLATIVE"), ("ness", "NOUN (state)"),
    ("ment", "NOUN (result)"), ("able", "ADJECTIVE (can be)"), ("age", "NOUN (collective)"),
]
PREFIXES = [("over", "excess"), ("under", "insufficient"), ("re", "again"), ("un", "not"), ("mis", "wrongly"), ("pre", "before")]


def _known(word: str) -> bool:
    return len(word) >= 2 and (word in _domain_vocabulary() or word in _english_words())


def _root_candidates(stem: str, suffix: str) -> list[str]:
    if suffix == "ies":
        return [stem + "y"]            # batteries -> battery
    candidates = [stem, stem + "e"]    # replaced -> replace
    if len(stem) > 2 and stem[-1] == stem[-2]:
        candidates.append(stem[:-1])   # slipping -> slip
    return candidates


def _strip_prefix(word: str):
    for prefix, meaning in PREFIXES:
        rest = word[len(prefix):]
        if word.startswith(prefix) and len(rest) >= 3 and _known(rest):
            return prefix, meaning, rest
    return None


def _known_or_prefixed(word: str) -> bool:
    return _known(word) or _strip_prefix(word) is not None


def parse(word: str) -> dict:
    lower = word.lower()
    result = {"word": word, "prefix": None, "root": lower, "suffix": None, "feature": "BASE FORM"}
    if not lower.isalpha() or len(lower) < 4:
        return result

    derivational = {"er", "est", "age", "ment", "ness", "able"}
    for suffix, feature in SUFFIXES:
        if suffix in derivational and _known(lower):
            continue  # "after", "water", "mileage" are words in their own right
        if lower.endswith(suffix) and len(lower) - len(suffix) >= 2:
            stem = lower[: -len(suffix)]
            root = next((c for c in _root_candidates(stem, suffix) if _known_or_prefixed(c)), None)
            if root:
                result.update(root=root, suffix="-" + suffix, feature=feature)
                break

    # Strip a prefix only when it clearly adds meaning: "over-"/"under-"/"mis-"/"un-" always,
    # "re-"/"pre-" only if the word is not itself a dictionary word ("replace" stays whole).
    root = result["root"]
    found = _strip_prefix(root)
    if found:
        prefix, meaning, rest = found
        if prefix in ("over", "under", "mis", "un") or not _known(root):
            result.update(prefix=f"{prefix}- ({meaning})", root=rest)
    return result


def parse_text(tokens: list[str]) -> list[dict]:
    """Parse every content word that actually has affixes (function words are skipped)."""
    from .text_utils import STOP_WORDS
    parsed = [parse(t) for t in dict.fromkeys(tokens) if t.lower() not in STOP_WORDS]
    return [p for p in parsed if p["suffix"] or p["prefix"]]
