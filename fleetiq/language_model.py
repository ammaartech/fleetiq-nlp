"""N-gram language models with smoothing, perplexity and temperature sampling.  [Syllabus Module 2 and Module 5]

Trained on the fleet records. Vehicle numbers and figures are replaced by <veh> and <num>
so the model learns language patterns, not specific plates.

* Unigram / bigram / trigram counts with sentence markers <s> and </s>
* Add-one (Laplace) smoothing:     P(w | v) = (C(v w) + 1) / (C(v) + V)
* Good-Turing discounting:         c* = (c + 1) * N(c+1) / N(c)   (for small c)
                                    unseen mass = N1 / N, shared by unseen continuations
  Raw N(c) values are noisy for small data (gaps and jumps), so we use Simple Good-Turing
  (Gale & Sampson): fit log N(c) = a + b log c by least squares and use the smoothed S(c).
* Perplexity:                      PP = exp(-(1/N) * sum log P(w_i | w_i-1))
  A message is flagged for a human reader when over 40% of its words were never seen in fleet
  reports, or its perplexity is more than 4x that of a typical report.
* Generation with a temperature:   P_T(w) is proportional to P(w)^(1/T).  Low T: safe and repetitive.
  High T: varied and surprising.  (This is the same temperature parameter used by GPT models.)
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from functools import lru_cache

from .data import RECORDS

_PLATE = re.compile(r"\b[A-Za-z]{2}[- ]?\d{1,2}[- ]?[A-Za-z]{1,3}[- ]?\d{4}\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TOKEN = re.compile(r"<veh>|<num>|[a-z]+")
GOOD_TURING_MAX_C = 5
UNUSUAL_PERPLEXITY_FACTOR = 4.0
UNUSUAL_OOV_RATE = 0.4


def normalise(text: str) -> list[str]:
    text = _NUMBER.sub(" <num> ", _PLATE.sub(" <veh> ", text)).lower()
    return _TOKEN.findall(text)


class NgramModel:
    def __init__(self, sentences: list[list[str]]):
        self.unigrams: Counter = Counter()
        self.bigrams: Counter = Counter()
        self.trigrams: Counter = Counter()
        self.followers: dict[str, Counter] = defaultdict(Counter)
        for words in sentences:
            seq = ["<s>", "<s>"] + words + ["</s>"]
            self.unigrams.update(seq[2:])
            for i in range(2, len(seq)):
                self.bigrams[(seq[i - 1], seq[i])] += 1
                self.trigrams[(seq[i - 2], seq[i - 1], seq[i])] += 1
                self.followers[seq[i - 1]][seq[i]] += 1
        self.context_counts = Counter()
        for (v, _), c in self.bigrams.items():
            self.context_counts[v] += c
        self.vocab_size = len(self.unigrams) + 1          # +1 for unknown words
        self.total_tokens = sum(self.unigrams.values())
        # Good-Turing count-of-counts over bigrams
        self.count_of_counts = Counter(self.bigrams.values())
        self.total_bigrams = sum(self.bigrams.values())

    # --- probability estimates ---
    def p_laplace(self, prev: str, word: str) -> float:
        return (self.bigrams[(prev, word)] + 1) / (self.context_counts[prev] + self.vocab_size)

    def raw_good_turing_count(self, c: int) -> float:
        n_c, n_next = self.count_of_counts.get(c, 0), self.count_of_counts.get(c + 1, 0)
        if c == 0 or c > GOOD_TURING_MAX_C or n_c == 0 or n_next == 0:
            return float(c)
        return (c + 1) * n_next / n_c

    @property
    def _sgt_fit(self) -> tuple[float, float]:
        """Least-squares line through (log c, log N(c)): the Simple Good-Turing smoother."""
        if not hasattr(self, "_fit"):
            points = [(math.log(c), math.log(n)) for c, n in self.count_of_counts.items() if n > 0]
            mean_x = sum(x for x, _ in points) / len(points)
            mean_y = sum(y for _, y in points) / len(points)
            slope = sum((x - mean_x) * (y - mean_y) for x, y in points) / sum((x - mean_x) ** 2 for x, _ in points)
            self._fit = (mean_y - slope * mean_x, slope)
        return self._fit

    def smoothed_count_of_counts(self, c: int) -> float:
        a, b = self._sgt_fit
        return math.exp(a + b * math.log(c))

    def good_turing_count(self, c: int) -> float:
        """Simple Good-Turing adjusted count c* for small c; large counts are reliable as they are."""
        if c == 0 or c > GOOD_TURING_MAX_C:
            return float(c)
        return (c + 1) * self.smoothed_count_of_counts(c + 1) / self.smoothed_count_of_counts(c)

    def p_good_turing(self, prev: str, word: str) -> float:
        c = self.bigrams[(prev, word)]
        context = self.context_counts[prev]
        if context == 0:
            return (self.unigrams[word] + 1) / (self.total_tokens + self.vocab_size)
        if c > 0:
            return self.good_turing_count(c) / context
        # Unseen continuation: Good-Turing reserves N1/N of the probability mass for unseen
        # events; we share it across the unseen words in proportion to their unigram counts.
        unseen_mass = self.count_of_counts.get(1, 0) / self.total_bigrams
        unseen_vocab = max(self.vocab_size - len(self.followers[prev]), 1)
        return unseen_mass * (self.unigrams[word] + 1) / (self.total_tokens + unseen_vocab)

    # --- evaluation ---
    def perplexity(self, words: list[str], method: str = "laplace") -> float:
        prob = self.p_laplace if method == "laplace" else self.p_good_turing
        seq = ["<s>"] + words + ["</s>"]
        log_sum = sum(math.log(prob(seq[i - 1], seq[i])) for i in range(1, len(seq)))
        return math.exp(-log_sum / (len(seq) - 1))

    def next_words(self, words: list[str], k: int = 5, temperature: float = 1.0) -> list[dict]:
        """Most likely next words after the given words (trigram, falling back to bigram)."""
        prev2 = words[-2] if len(words) >= 2 else "<s>"
        prev1 = words[-1] if words else "<s>"
        tri = Counter({w: c for (a, b, w), c in self.trigrams.items() if a == prev2 and b == prev1})
        counts = tri if sum(tri.values()) >= 2 else self.followers[prev1]
        if not counts:
            counts = self.unigrams
        return _apply_temperature(counts, temperature)[:k]

    def generate(self, prompt: list[str], temperature: float = 1.0, max_words: int = 18, seed: int | None = None) -> list[str]:
        rng = random.Random(seed)
        words = list(prompt)
        for _ in range(max_words):
            options = self.next_words(words, k=50, temperature=temperature)
            if not options:
                break
            choice = rng.choices([o["word"] for o in options], weights=[o["p"] for o in options])[0]
            if choice == "</s>":
                break
            words.append(choice)
        return words


def _apply_temperature(counts: Counter, temperature: float) -> list[dict]:
    t = max(temperature, 0.05)
    total = sum(counts.values())
    weights = {w: (c / total) ** (1.0 / t) for w, c in counts.items()}
    z = sum(weights.values())
    ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)
    return [{"word": w, "p": round(v / z, 4)} for w, v in ranked]


@lru_cache(maxsize=1)
def model() -> NgramModel:
    return NgramModel([normalise(r["text"]) for r in RECORDS])


@lru_cache(maxsize=1)
def _typical_perplexity() -> float:
    """Median perplexity of the training records: the baseline for a normal message."""
    m = model()
    values = sorted(m.perplexity(normalise(r["text"])) for r in RECORDS)
    return values[len(values) // 2]


def score(text: str) -> dict:
    words = normalise(text)
    m = model()
    laplace, good_turing = m.perplexity(words, "laplace"), m.perplexity(words, "good_turing")
    baseline = _typical_perplexity()
    content = [w for w in words if w not in ("<veh>", "<num>")]
    oov_rate = sum(1 for w in content if w not in m.unigrams) / max(len(content), 1)
    return {
        "tokens": words,
        "oovRate": round(oov_rate, 2),
        "perplexityLaplace": round(laplace, 1),
        "perplexityGoodTuring": round(good_turing, 1),
        "typicalPerplexity": round(baseline, 1),
        "unusual": oov_rate > UNUSUAL_OOV_RATE or laplace > UNUSUAL_PERPLEXITY_FACTOR * baseline,
        "nextWords": m.next_words(words, k=5),
    }


def good_turing_table() -> list[dict]:
    m = model()
    return [{"c": c, "Nc": m.count_of_counts.get(c, 0), "NcSmoothed": round(m.smoothed_count_of_counts(c), 1),
             "cStarRaw": round(m.raw_good_turing_count(c), 3), "cStar": round(m.good_turing_count(c), 3)}
            for c in range(1, GOOD_TURING_MAX_C + 2)]


def generate(prompt: str, temperature: float, seed: int | None = None) -> dict:
    m = model()
    words = normalise(prompt) if prompt.strip() else []
    generated = m.generate(words, temperature=temperature, seed=seed)
    return {"prompt": prompt, "temperature": temperature, "text": " ".join(generated),
            "distribution": m.next_words(words, k=8, temperature=temperature)}
