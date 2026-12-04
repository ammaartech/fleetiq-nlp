"""Coreference resolution with a pretrained transformer.  [Syllabus Module 5]

"The truck overheated near Pune. It was towed to the depot."  ->  It = the truck

1. Mentions: pronouns (it, its, they, them, he, she...) are the anaphors; nouns before
   them are candidate antecedents.
2. Agreement filter: "he/she" must refer to a person (driver, technician...), "it" to a
   thing, "they" to a plural noun or a group.
3. Ranking: each candidate gets the cosine similarity between its contextual MiniLM vector
   and the pronoun's contextual vector (the transformer has mixed context into both),
   plus a small bonus for being closer.
"""
from __future__ import annotations

import numpy as np

from . import bert
from .pos_tagger import hybrid_tag

PRONOUNS = {
    "it": "thing", "its": "thing", "itself": "thing",
    "he": "person", "him": "person", "his": "person", "she": "person", "her": "person",
    "they": "plural", "them": "plural", "their": "plural",
}
PERSON_NOUNS = {"driver", "technician", "mechanic", "customer", "supervisor", "manager", "helper", "owner", "police", "officer"}
RECENCY_BONUS = 0.05


def _compatible(kind: str, noun: str) -> bool:
    is_person = noun in PERSON_NOUNS
    if kind == "person":
        return is_person
    if kind == "thing":
        return not is_person and not (noun.endswith("s") and not noun.endswith("ss"))
    return noun.endswith("s") or is_person or noun in {"police", "staff", "team"}


def resolve(text: str) -> list[dict]:
    model = bert.model()
    words = model.tokenizer.basic_tokenize(text)
    if not any(w in PRONOUNS for w in words):
        return []
    tags = hybrid_tag(words)
    ctx = model.contextual(text)
    # average the word-piece vectors of each word
    word_vectors = {}
    for w_idx in set(i for i in ctx["word_index"] if i >= 0):
        rows = [r for r, i in enumerate(ctx["word_index"]) if i == w_idx]
        word_vectors[w_idx] = ctx["hidden"][rows].mean(0)

    chains = []
    for p_idx, word in enumerate(words):
        kind = PRONOUNS.get(word)
        if not kind or p_idx not in word_vectors:
            continue
        candidates = []
        for c_idx in range(p_idx):
            noun = words[c_idx]
            if tags[c_idx] not in ("NOUN", "PROPN") or c_idx not in word_vectors or not _compatible(kind, noun):
                continue
            # skip the first noun of a compound ("radiator" in "radiator hose"): the head is the last noun
            if c_idx + 1 < p_idx and tags[c_idx + 1] == "NOUN":
                continue
            sim = float(bert.cosine(word_vectors[p_idx][None], word_vectors[c_idx][None])[0, 0])
            distance = p_idx - c_idx
            score = sim + RECENCY_BONUS / distance
            modifier = words[c_idx - 1] if c_idx > 0 and tags[c_idx - 1] in ("NOUN", "ADJ") else ""
            candidates.append({"mention": f"{modifier} {noun}".strip(), "similarity": round(sim, 3), "score": round(score, 3)})
        if candidates:
            candidates.sort(key=lambda c: c["score"], reverse=True)
            chains.append({"pronoun": word, "position": p_idx, "antecedent": candidates[0]["mention"],
                           "candidates": candidates[:4]})
    return chains
