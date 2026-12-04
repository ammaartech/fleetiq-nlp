"""Basic text normalisation shared by every NLP step."""
from __future__ import annotations

import re

# Common English words that carry no meaning for fault detection.
STOP_WORDS = frozenset(
    "a an the is are was were be been to of in on at for and or but with by from this that it its as "
    "near very please again our my we i he she they has have had do does did not no so up down after "
    "before while into over about which what who how many any all there their".split()
)

_WORD_PATTERN = re.compile(r"[a-z0-9]+")
_SUFFIX_PATTERN = re.compile(r"(ings|ing|edly|ed|es|s|ly)$")
_DOUBLE_LETTER_END = re.compile(r"(.)\1$")


def stem(word: str) -> str:
    """Reduce a word to a rough root so that variants match.

    Examples: "overheating" -> "overheat", "heated" -> "heat", "brakes" -> "brake".
    This is a light suffix-stripper, deliberately simple and predictable.
    """
    root = _SUFFIX_PATTERN.sub("", word)
    root = _DOUBLE_LETTER_END.sub(r"\1", root)
    return root or word


def tokenize(text: str) -> list[str]:
    """Lower-case the text and split it into meaningful words (stop words removed)."""
    return [t for t in _WORD_PATTERN.findall(text.lower()) if t not in STOP_WORDS and len(t) > 1]


def stems(text: str) -> list[str]:
    """Tokenise and stem in one step."""
    return [stem(t) for t in tokenize(text)]
