"""Shared vector stores: BERT embeddings of every record, and count-based word vectors.  [Syllabus Module 3]

Record embeddings
    Every stored record is embedded once with MiniLM. The vectors are precomputed into
    fleetiq/models/record_embeddings.npy (run: python3 scripts/build_embeddings.py) so a
    serverless function does not spend two seconds on it at start-up. If the records
    change, the stored hash no longer matches and the vectors are recomputed automatically.

Word vectors (distributional semantics: "you shall know a word by the company it keeps")
    1. Count how often word pairs occur within 4 positions of each other.
    2. Convert counts to Positive Pointwise Mutual Information:
           PPMI(w, c) = max(0, log2( P(w, c) / (P(w) P(c)) ))
    3. Optionally reduce to 20 dense dimensions with truncated SVD (the idea behind LSA;
       word2vec learns very similar dense vectors by prediction instead of counting).
    Nearest neighbours by cosine similarity show which words occur in the same contexts
    (related words such as battery ~ alternator ~ voltage). BERT word embeddings, shown
    next to them in the Lab, capture closer synonyms (overheating ~ heated ~ hot).
"""
from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np

from . import bert
from .data import MANUALS, RECORDS
from .text_utils import STOP_WORDS

STORE_PATH = os.path.join(os.path.dirname(__file__), "models", "record_embeddings.npy")
HASH_PATH = STORE_PATH + ".sha256"
WINDOW, DIMENSIONS, MIN_COUNT = 4, 20, 2
_WORD = re.compile(r"[a-z]+")


def records_hash() -> str:
    return hashlib.sha256("\n".join(r["text"] for r in RECORDS).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def record_vectors() -> np.ndarray:
    """MiniLM embeddings of all records, aligned with data.RECORDS order."""
    try:
        with open(HASH_PATH, encoding="utf-8") as f:
            if f.read().strip() == records_hash():
                return np.load(STORE_PATH)
    except OSError:
        pass
    return bert.embed([r["text"] for r in RECORDS])


@lru_cache(maxsize=1)
def _record_index() -> dict[str, int]:
    index: dict[str, int] = {}
    for i, r in enumerate(RECORDS):
        index.setdefault(r["text"], i)
    return index


def text_vectors(texts: list[str]) -> np.ndarray:
    """Embeddings for a list of texts, reusing the stored vector of any text that is a record
    (so summarising retrieved records costs no transformer passes); only new text is encoded."""
    index = _record_index()
    out = np.empty((len(texts), bert.HIDDEN), dtype=np.float32)
    missing = [i for i, t in enumerate(texts) if t not in index]
    known = [i for i in range(len(texts)) if texts[i] in index]
    if known:
        out[known] = record_vectors()[[index[texts[i]] for i in known]]
    if missing:
        out[missing] = bert.embed([texts[i] for i in missing])
    return out


def save_record_vectors() -> None:
    np.save(STORE_PATH, bert.embed([r["text"] for r in RECORDS]).astype(np.float32))
    with open(HASH_PATH, "w", encoding="utf-8") as f:
        f.write(records_hash())


# --- PPMI + SVD word vectors ----------------------------------------------------------------
class WordVectors:
    def __init__(self, sentences: list[list[str]]):
        counts = Counter(w for s in sentences for w in s)
        self.words = sorted(w for w, c in counts.items() if c >= MIN_COUNT)
        index = {w: i for i, w in enumerate(self.words)}
        n = len(self.words)
        cooc = np.zeros((n, n), dtype=np.float64)
        for sentence in sentences:
            ids = [index.get(w) for w in sentence]
            for i, wi in enumerate(ids):
                if wi is None:
                    continue
                for j in range(max(0, i - WINDOW), min(len(ids), i + WINDOW + 1)):
                    if j != i and ids[j] is not None:
                        cooc[wi, ids[j]] += 1
        total = cooc.sum()
        p_w = cooc.sum(1, keepdims=True) / total
        p_c = cooc.sum(0, keepdims=True) / total
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log2((cooc / total) / (p_w * p_c))
        self.ppmi = np.nan_to_num(np.maximum(pmi, 0.0), nan=0.0, posinf=0.0, neginf=0.0)
        u, s, _ = np.linalg.svd(self.ppmi, full_matrices=False)
        k = min(DIMENSIONS, len(s))
        self.vectors = u[:, :k] * s[:k]
        self.index = index

    def neighbours(self, word: str, k: int = 8, method: str = "ppmi") -> list[dict]:
        word = word.lower()
        if word not in self.index:
            return []
        matrix = self.ppmi if method == "ppmi" else self.vectors
        sims = bert.cosine(matrix[[self.index[word]]], matrix)[0]
        order = np.argsort(-sims)
        return [{"word": self.words[i], "similarity": round(float(sims[i]), 3)}
                for i in order if self.words[i] != word][:k]

    def top_ppmi_contexts(self, word: str, k: int = 6) -> list[dict]:
        word = word.lower()
        if word not in self.index:
            return []
        row = self.ppmi[self.index[word]]
        order = np.argsort(-row)[:k]
        return [{"word": self.words[i], "ppmi": round(float(row[i]), 2)} for i in order if row[i] > 0]


@lru_cache(maxsize=1)
def word_vectors() -> WordVectors:
    texts = [r["text"] for r in RECORDS] + [m["text"] for m in MANUALS]
    sentences = [[w for w in _WORD.findall(t.lower()) if w not in STOP_WORDS and len(w) > 2] for t in texts]
    return WordVectors(sentences)
