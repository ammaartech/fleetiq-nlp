"""Machine-learning text classifiers and their evaluation.  [Syllabus Module 3]

Four classifiers predict the fault from a message, all trained on the 200 labelled records:

  rules        the keyword/phrase taxonomy (classifier.py), explainable
  naiveBayes   Multinomial Naive Bayes on word stems, Laplace (add-one) smoothing:
                   P(class | words) proportional to P(class) * product of P(word | class)
  knnTfidf     k-nearest neighbours (k=5) by cosine similarity of TF-IDF vectors
  bert         k-nearest neighbours (k=5) by cosine similarity of MiniLM sentence embeddings

The ensemble takes a confidence-weighted vote. All models are evaluated on EVAL_SET:
44 new phrasings that none of the models was trained on (accuracy, macro-F1, confusion matrix).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import bert
from .classifier import classify
from .data import EVAL_SET, RECORDS
from .taxonomy import FAULTS
from .text_utils import stems
from .vectors import record_vectors

K_NEIGHBOURS = 5
LABELS = list(FAULTS)
MODEL_NAMES = {"rules": "Rule-based taxonomy", "naiveBayes": "Naive Bayes", "knnTfidf": "kNN (TF-IDF)",
               "bert": "BERT embeddings + kNN", "ensemble": "Ensemble (weighted vote)"}
ENSEMBLE_WEIGHTS = {"rules": 1.0, "naiveBayes": 1.0, "knnTfidf": 0.8, "bert": 1.4}


class NaiveBayes:
    def __init__(self, documents: list[list[str]], labels: list[str]):
        self.class_counts = Counter(labels)
        self.word_counts: dict[str, Counter] = defaultdict(Counter)
        for words, label in zip(documents, labels):
            self.word_counts[label].update(words)
        self.vocab = {w for c in self.word_counts.values() for w in c}
        self.totals = {c: sum(wc.values()) for c, wc in self.word_counts.items()}
        self.n_docs = len(labels)

    def predict(self, words: list[str]) -> list[tuple[str, float]]:
        scores = {}
        for label in self.class_counts:
            score = math.log(self.class_counts[label] / self.n_docs)
            for w in words:
                if w in self.vocab:   # words never seen in training carry no evidence
                    score += math.log((self.word_counts[label][w] + 1) / (self.totals[label] + len(self.vocab)))
            scores[label] = score
        top = max(scores.values())
        exp = {k: math.exp(v - top) for k, v in scores.items()}
        z = sum(exp.values())
        return sorted(((k, v / z) for k, v in exp.items()), key=lambda kv: kv[1], reverse=True)


class TfidfKnn:
    def __init__(self, documents: list[list[str]], labels: list[str]):
        df = Counter(w for d in documents for w in set(d))
        self.idf = {w: math.log((len(documents) + 1) / (c + 1)) + 1 for w, c in df.items()}
        self.labels = labels
        self.vectors = [self._vector(d) for d in documents]

    def _vector(self, words: list[str]) -> dict:
        tf = Counter(words)
        vec = {w: (1 + math.log(c)) * self.idf[w] for w, c in tf.items() if w in self.idf}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {w: v / norm for w, v in vec.items()}

    def predict(self, words: list[str]) -> list[tuple[str, float]]:
        q = self._vector(words)
        sims = [sum(v * d.get(w, 0.0) for w, v in q.items()) for d in self.vectors]
        return _knn_vote(sims, self.labels)


def _knn_vote(similarities, labels: list[str]) -> list[tuple[str, float]]:
    order = np.argsort(-np.asarray(similarities))[:K_NEIGHBOURS]
    votes: Counter = Counter()
    for i in order:
        votes[labels[i]] += max(float(similarities[i]), 0.0) + 1e-6
    total = sum(votes.values()) or 1.0
    return sorted(((k, v / total) for k, v in votes.items()), key=lambda kv: kv[1], reverse=True)


@lru_cache(maxsize=1)
def _models():
    docs = [stems(r["text"]) for r in RECORDS]
    labels = [r["label"] for r in RECORDS]
    return NaiveBayes(docs, labels), TfidfKnn(docs, labels), labels


def _entry(label: str, confidence: float) -> dict:
    fault = FAULTS.get(label)
    return {"label": label, "name": fault.name if fault else "Unclassified",
            "category": fault.category if fault else "General", "confidence": round(confidence, 2)}


def predict_all(text: str, sentence_vector=None) -> dict:
    nb, knn, labels = _models()
    words = stems(text)
    if sentence_vector is None:
        sentence_vector = bert.embed([text])[0]
    rules = classify(text)["primary"]
    predictions = {
        "rules": _entry(rules["key"], rules["confidence"]),
        "naiveBayes": _entry(*nb.predict(words)[0]),
        "knnTfidf": _entry(*knn.predict(words)[0]),
        "bert": _entry(*_knn_vote(record_vectors() @ sentence_vector, labels)[0]),
    }
    votes: Counter = Counter()
    for model, p in predictions.items():
        if p["label"] in FAULTS:
            votes[p["label"]] += ENSEMBLE_WEIGHTS[model] * p["confidence"]
    if votes:
        label, weight = votes.most_common(1)[0]
        predictions["ensemble"] = _entry(label, weight / sum(votes.values()))
    else:
        predictions["ensemble"] = _entry("unknown", 0.0)
    agreeing = sum(p["label"] == predictions["ensemble"]["label"] for k, p in predictions.items() if k != "ensemble")
    predictions["agreement"] = f"{agreeing}/4 models agree"
    return predictions


@lru_cache(maxsize=1)
def evaluate() -> dict:
    """Accuracy and macro-F1 of every model on the held-out phrasings."""
    texts = [t for t, _ in EVAL_SET]
    gold = [g for _, g in EVAL_SET]
    vectors = bert.embed(texts)
    predicted = defaultdict(list)
    items = []
    for text, label, vec in zip(texts, gold, vectors):
        p = predict_all(text, vec)
        for model in MODEL_NAMES:
            predicted[model].append(p[model]["label"])
        items.append({"text": text, "gold": FAULTS[label].name,
                      **{m: p[m]["name"] for m in MODEL_NAMES}})

    def macro_f1(pred: list[str]) -> float:
        f1s = []
        for label in LABELS:
            tp = sum(p == label and g == label for p, g in zip(pred, gold))
            fp = sum(p == label and g != label for p, g in zip(pred, gold))
            fn = sum(p != label and g == label for p, g in zip(pred, gold))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        return sum(f1s) / len(f1s)

    scores = [{"model": key, "name": name,
               "accuracy": round(sum(p == g for p, g in zip(predicted[key], gold)) / len(gold), 3),
               "macroF1": round(macro_f1(predicted[key]), 3)} for key, name in MODEL_NAMES.items()]
    best = max(scores, key=lambda s: (s["accuracy"], s["macroF1"]))
    names = [FAULTS[l].name for l in LABELS]
    confusion = [[sum(g == a and p == b for g, p in zip(gold, predicted[best["model"]])) for b in LABELS] for a in LABELS]
    return {"testSize": len(gold), "trainSize": len(RECORDS), "scores": scores, "best": best["model"],
            "confusion": {"model": best["name"], "labels": names, "matrix": confusion}, "items": items}
