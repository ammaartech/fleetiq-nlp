"""Topic modelling with Non-negative Matrix Factorisation (NMF).  [Syllabus Module 4]

The TF-IDF document-term matrix V (records x words) is factorised as V ~ W H, with all
entries non-negative:
    H (topics x words): each topic is a weighted list of words
    W (records x topics): how much each record is about each topic
Found with Lee & Seung multiplicative updates (fixed seed, so results are reproducible).
Topics are discovered without any labels: unsupervised. Each one is then named after the
fault category most of its records belong to.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from .search import DOCUMENTS
from .text_utils import STOP_WORDS, stem

N_TOPICS, ITERATIONS, SEED, TOP_WORDS = 8, 400, 42, 6
_WORD = re.compile(r"[a-z]+")
_IGNORE = STOP_WORDS | {"vehicle", "truck", "km", "alert", "near", "driver"}


@lru_cache(maxsize=1)
def topics() -> dict:
    surface: dict[str, Counter] = {}
    docs = []
    for d in DOCUMENTS:
        terms = []
        for w in _WORD.findall(d["text"].lower()):
            if w in _IGNORE or len(w) < 3:
                continue
            s = stem(w)
            surface.setdefault(s, Counter())[w] += 1
            terms.append(s)
        docs.append(Counter(terms))
    vocab = sorted({t for d in docs for t in d if sum(1 for x in docs if t in x) >= 2})
    col = {t: j for j, t in enumerate(vocab)}
    df = Counter(t for d in docs for t in d if t in col)
    V = np.zeros((len(docs), len(vocab)))
    for i, d in enumerate(docs):
        for t, c in d.items():
            if t in col:
                V[i, col[t]] = (1 + math.log(c)) * math.log(len(docs) / df[t])
    V /= np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)

    rng = np.random.RandomState(SEED)
    W = rng.rand(V.shape[0], N_TOPICS) + 0.1
    H = rng.rand(N_TOPICS, V.shape[1]) + 0.1
    for _ in range(ITERATIONS):
        H *= (W.T @ V) / (W.T @ W @ H + 1e-9)
        W *= (V @ H.T) / (W @ H @ H.T + 1e-9)
    error = float(np.linalg.norm(V - W @ H) / np.linalg.norm(V))

    assignment = W.argmax(1)
    result = []
    for k in range(N_TOPICS):
        members = [DOCUMENTS[i] for i in range(len(DOCUMENTS)) if assignment[i] == k]
        if not members:
            continue
        top_terms = [vocab[j] for j in np.argsort(-H[k])[:TOP_WORDS]]
        category, count = Counter(m["category"] for m in members).most_common(1)[0]
        result.append({"topic": len(result) + 1, "words": [surface[t].most_common(1)[0][0] for t in top_terms],
                       "size": len(members), "label": category, "purity": round(count / len(members), 2),
                       "examples": [m["text"] for m in members[:2]]})
    result.sort(key=lambda t: t["size"], reverse=True)
    return {"method": "NMF on TF-IDF", "k": N_TOPICS, "reconstructionError": round(error, 3), "topics": result}
