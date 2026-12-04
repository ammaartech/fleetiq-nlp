"""Extractive text summarisation with TextRank.  [Syllabus Module 4]

1. Split the text into sentences (or take a list of records).
2. Embed every sentence with MiniLM (BERT) and build a graph whose edge weights are the
   cosine similarities between sentences.
3. Run PageRank on the graph (damping 0.85). Sentences similar to many others score high:
   they carry the central message.
4. Return the top sentences in their original order.
"""
from __future__ import annotations

import re

import numpy as np

from .vectors import text_vectors

DAMPING, ITERATIONS = 0.85, 50
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if len(s.strip().split()) >= 3]


def textrank(sentences: list[str], top_k: int = 3) -> dict:
    if not sentences:
        return {"summary": [], "scores": []}
    if len(sentences) <= top_k:
        return {"summary": sentences, "scores": [1.0] * len(sentences)}
    vectors = text_vectors(sentences)
    sim = np.clip(vectors @ vectors.T, 0.0, None)
    np.fill_diagonal(sim, 0.0)
    row_sums = sim.sum(1, keepdims=True)
    transition = np.divide(sim, row_sums, out=np.full_like(sim, 1.0 / len(sentences)), where=row_sums > 0)
    scores = np.full(len(sentences), 1.0 / len(sentences))
    for _ in range(ITERATIONS):
        scores = (1 - DAMPING) / len(sentences) + DAMPING * transition.T @ scores
    chosen = sorted(np.argsort(-scores)[:top_k])
    return {"summary": [sentences[i] for i in chosen],
            "scores": [round(float(s), 4) for s in scores]}


def summarize_text(text: str, top_k: int = 3) -> dict:
    sentences = split_sentences(text)
    result = textrank(sentences, top_k)
    return {"sentences": sentences, **result,
            "compression": f"{len(result['summary'])} of {len(sentences)} sentences"}
