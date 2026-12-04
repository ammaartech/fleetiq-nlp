"""Information retrieval models over the fleet records.  [Syllabus Module 4]

  boolean   Boolean model on an inverted index: AND, OR, NOT, parentheses (implicit AND).
            Example: brake AND (pad OR fluid) NOT replaced
  tfidf     Vector space model: TF-IDF cosine similarity plus concept expansion (search.py)
  bm25      Probabilistic model (Okapi BM25, k1 = 1.5, b = 0.75)
  bert      Dense retrieval: cosine similarity of MiniLM embeddings (matches meaning,
            even with no shared words)
  hybrid    Reciprocal Rank Fusion of BM25 + TF-IDF + BERT: score = sum of 1 / (60 + rank)

Every model is evaluated on the held-out phrasings (a record is relevant when it describes
the same fault): precision@5 and mean reciprocal rank (MRR).
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import bert
from .data import EVAL_SET
from .search import DOCUMENTS, search as tfidf_search
from .text_utils import stem, stems
from .vectors import record_vectors

MODELS = ("hybrid", "bert", "bm25", "tfidf", "boolean")
BM25_K1, BM25_B = 1.5, 0.75
RRF_K = 60
MIN_DENSE_SCORE = 0.25


class InvertedIndex:
    def __init__(self, documents: list[dict]):
        self.postings: dict[str, set[int]] = defaultdict(set)
        self.term_freqs: list[Counter] = []
        for i, doc in enumerate(documents):
            terms = stems(doc["text"])
            self.term_freqs.append(Counter(terms))
            for t in terms:
                self.postings[t].add(i)
        self.n = len(documents)
        self.lengths = [sum(tf.values()) for tf in self.term_freqs]
        self.avg_length = sum(self.lengths) / max(self.n, 1)
        self.all_ids = set(range(self.n))

    # --- Boolean model ---
    def boolean(self, query: str) -> set[int]:
        tokens = re.findall(r"\(|\)|[A-Za-z0-9]+", query)
        # insert implicit ANDs: "brake pad" -> "brake AND pad"
        expanded = []
        for tok in tokens:
            is_operand_start = tok == "(" or tok.upper() == "NOT" or tok.upper() not in ("AND", "OR", ")")
            if expanded and is_operand_start and (expanded[-1] == ")" or expanded[-1].upper() not in ("AND", "OR", "NOT", "(")):
                expanded.append("AND")
            expanded.append(tok)
        # shunting-yard to postfix (NOT > AND > OR)
        precedence = {"NOT": 3, "AND": 2, "OR": 1}
        output, ops = [], []
        for tok in expanded:
            upper = tok.upper()
            if upper in precedence:
                while ops and ops[-1] != "(" and precedence[ops[-1]] >= precedence[upper] and upper != "NOT":
                    output.append(ops.pop())
                ops.append(upper)
            elif tok == "(":
                ops.append(tok)
            elif tok == ")":
                while ops and ops[-1] != "(":
                    output.append(ops.pop())
                if ops:
                    ops.pop()
            else:
                output.append(stem(tok.lower()))
        output.extend(op for op in reversed(ops) if op != "(")
        stack: list[set[int]] = []
        for item in output:
            if item == "NOT":
                operand = stack.pop() if stack else set()
                stack.append(self.all_ids - operand)
            elif item in ("AND", "OR"):
                right = stack.pop() if stack else set()
                left = stack.pop() if stack else set()
                stack.append(left & right if item == "AND" else left | right)
            else:
                stack.append(set(self.postings.get(item, set())))
        return stack[-1] if stack else set()

    # --- Probabilistic model ---
    def bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n)
        for term in set(stems(query)):
            df = len(self.postings.get(term, ()))
            if df == 0:
                continue
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for i in self.postings[term]:
                tf = self.term_freqs[i][term]
                norm = tf + BM25_K1 * (1 - BM25_B + BM25_B * self.lengths[i] / self.avg_length)
                scores[i] += idf * tf * (BM25_K1 + 1) / norm
        return scores


@lru_cache(maxsize=1)
def index() -> InvertedIndex:
    return InvertedIndex(DOCUMENTS)


def _ranked_scores(query: str, model: str, query_vector=None) -> list[tuple[int, float]]:
    """(document index, score) pairs, best first, for one retrieval model."""
    if model == "boolean":
        ids = index().boolean(query)
        return sorted(((i, 1.0) for i in ids), key=lambda x: DOCUMENTS[x[0]]["date"], reverse=True)
    if model == "bm25":
        scores = index().bm25(query)
        return [(int(i), float(scores[i])) for i in np.argsort(-scores) if scores[i] > 0]
    if model == "tfidf":
        position = {d["id"]: i for i, d in enumerate(DOCUMENTS)}
        return [(position[r["id"]], r["score"]) for r in tfidf_search(query, limit=len(DOCUMENTS))["results"]]
    if model == "bert":
        vec = query_vector if query_vector is not None else bert.embed([query])[0]
        scores = record_vectors() @ vec
        return [(int(i), float(scores[i])) for i in np.argsort(-scores) if scores[i] >= MIN_DENSE_SCORE]
    # hybrid: reciprocal rank fusion
    fused: dict[int, float] = defaultdict(float)
    for sub in ("bm25", "tfidf", "bert"):
        for rank, (i, _) in enumerate(_ranked_scores(query, sub, query_vector)[:50]):
            fused[i] += 1.0 / (RRF_K + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def retrieve(query: str, model: str = "hybrid", limit: int = 15, city: str | None = None, source: str | None = None,
             category: str | None = None, query_vector=None) -> dict:
    ranked = _ranked_scores(query, model, query_vector)
    results = []
    for i, score in ranked:
        doc = DOCUMENTS[i]
        if (city and doc["city"] != city) or (source and doc["source"] != source) or (category and doc["category"] != category):
            continue
        if doc["text"] == query:
            continue
        results.append({**{k: v for k, v in doc.items() if k not in ("fault", "label")}, "score": round(score, 4)})
        if len(results) >= limit:
            break
    concepts = tfidf_search(query, limit=1)["expandedConcepts"] if model in ("tfidf", "hybrid") else []
    return {"query": query, "model": model, "expandedConcepts": concepts, "total": len(ranked), "results": results}


@lru_cache(maxsize=1)
def evaluate() -> dict:
    """Precision@5 and MRR of every retrieval model on the held-out phrasings."""
    texts = [t for t, _ in EVAL_SET]
    vectors = bert.embed(texts)
    labels = [d["label"] for d in DOCUMENTS]
    table = []
    for model in ("bert", "hybrid", "bm25", "tfidf"):
        precisions, reciprocal_ranks = [], []
        for (text, gold), vec in zip(EVAL_SET, vectors):
            ranked = [i for i, _ in _ranked_scores(text, model, vec)]
            top = ranked[:5]
            precisions.append(sum(labels[i] == gold for i in top) / 5)
            first = next((r for r, i in enumerate(ranked, 1) if labels[i] == gold), None)
            reciprocal_ranks.append(1 / first if first else 0.0)
        table.append({"model": model, "precisionAt5": round(sum(precisions) / len(precisions), 3),
                      "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 3)})
    return {"queries": len(texts), "scores": table}
