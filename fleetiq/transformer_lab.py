"""Transformer internals made visible.  [Syllabus Module 5]

* Positional encoding (sinusoidal, "Attention Is All You Need"; also used for GPT-style models):
      PE(pos, 2i)   = sin(pos / 10000^(2i / d))
      PE(pos, 2i+1) = cos(pos / 10000^(2i / d))
  Each position gets a unique pattern of waves, so the model knows word order.
  (MiniLM/BERT learn their position vectors instead; we show both.)
* Attention maps: the real softmax(Q K^T / sqrt(d)) weights from MiniLM's 12 heads x 6 layers
  for any sentence: which words each word looks at.
* Embedding space: 2-D PCA projection of BERT embeddings of fleet terms; similar meanings
  land close together.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import bert

DOMAIN_TERMS = {
    "Cooling System": ["overheating", "coolant", "radiator", "thermostat", "boiling", "steam"],
    "Electrical": ["battery", "voltage", "alternator", "charging", "terminals"],
    "Brakes": ["brake", "pedal", "spongy", "brake pads", "squealing"],
    "Tyres": ["tyre", "puncture", "flat tyre", "wheel alignment"],
    "Transmission": ["clutch", "gearbox", "gear slipping"],
    "Fuel System": ["diesel", "fuel injector", "mileage", "exhaust smoke"],
    "Safety": ["collision", "accident", "bumper damaged"],
    "Customer Impact": ["delivery delayed", "late shipment", "consignment"],
}


def positional_encoding(positions: int = 32, dims: int = 64) -> dict:
    pos = np.arange(positions)[:, None]
    i = np.arange(dims)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / dims)
    pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle))
    learned = bert.model().w["emb.position_emb.weight"][:positions, :dims]
    learned = learned / np.abs(learned).max()
    similarity = pe @ pe.T / dims
    return {"positions": positions, "dims": dims,
            "sinusoidal": np.round(pe, 3).tolist(),
            "learnedBert": np.round(learned, 3).tolist(),
            "positionSimilarity": np.round(similarity[0], 3).tolist()}


def attention(text: str, layer: int = 5, head: int | None = None) -> dict:
    ctx = bert.model().contextual(text)
    maps = ctx["attentions"][layer]                     # [heads, T, T]
    matrix = maps.mean(0) if head is None else maps[head]
    tokens = ctx["tokens"]
    # strongest non-special link per token, for a readable summary
    links = []
    for i, tok in enumerate(tokens):
        if tok in ("[CLS]", "[SEP]"):
            continue
        row = matrix[i].copy()
        for j, t in enumerate(tokens):
            if t in ("[CLS]", "[SEP]") or j == i:
                row[j] = -1
        j = int(row.argmax())
        links.append({"from": tok, "to": tokens[j], "weight": round(float(matrix[i, j]), 3)})
    return {"tokens": tokens, "layer": layer, "head": head, "layers": len(ctx["attentions"]),
            "heads": maps.shape[0], "matrix": np.round(matrix, 3).tolist(), "links": links}


def embedding_map() -> dict:
    terms, groups = [], []
    for group, words in DOMAIN_TERMS.items():
        terms += words
        groups += [group] * len(words)
    vectors = bert.embed(terms)
    centred = vectors - vectors.mean(0)
    _, s, vt = np.linalg.svd(centred, full_matrices=False)
    coords = centred @ vt[:2].T
    explained = float((s[:2] ** 2).sum() / (s ** 2).sum())
    return {"points": [{"term": t, "group": g, "x": round(float(x), 4), "y": round(float(y), 4)}
                       for t, g, (x, y) in zip(terms, groups, coords)],
            "explainedVariance": round(explained, 3)}


@lru_cache(maxsize=1)
def _neighbour_vocabulary() -> tuple[list[str], np.ndarray]:
    """The fixed comparison vocabulary and its embeddings, computed once per process."""
    vocabulary = sorted({w for words in DOMAIN_TERMS.values() for w in words}
                        | {"heated", "hot", "leak", "leakage", "starting", "light", "noise", "burst", "slipping", "smell",
                           "breakdown", "stopped", "crash", "late", "delay", "engine", "motor", "temperature", "pressure"})
    return vocabulary, bert.embed(vocabulary)


def bert_neighbours(word: str, k: int = 8) -> list[dict]:
    vocabulary, vocab_vectors = _neighbour_vocabulary()
    sims = vocab_vectors @ bert.embed([word])[0]
    order = np.argsort(-sims)
    return [{"word": vocabulary[i], "similarity": round(float(sims[i]), 3)} for i in order if vocabulary[i] != word.lower()][:k]
