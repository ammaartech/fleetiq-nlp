"""Part-of-speech tagging: rule-based, stochastic (HMM + Viterbi) and hybrid.  [Syllabus Module 1]

Tag set: Universal Dependencies tags (NOUN, PROPN, VERB, AUX, ADJ, ADV, PRON, DET, ADP,
NUM, CCONJ, SCONJ, PART, PUNCT).

1. Rule-based tagger: dictionary lookup, then hand-written rules for unknown words
   (suffixes, digits, plate numbers) and context rules ("the" + verb-looking word -> NOUN).
2. Stochastic tagger: a Hidden Markov Model trained on the hand-tagged fleet corpus below.
   P(tag | previous tag) are the transition probabilities, P(word | tag) the emission
   probabilities, both add-one (Laplace) smoothed. The Viterbi algorithm finds the most
   probable tag sequence. Unknown words use suffix statistics from the training data.
3. Hybrid tagger: the HMM result, then the rule-based tagger overrides words it is sure
   about (closed-class words, numbers, plates) and fixes known error patterns.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

TOKEN_PATTERN = re.compile(
    r"\b[A-Za-z]{2}[- ]?\d{1,2}[- ]?[A-Za-z]{1,3}[- ]?\d{4}\b"   # vehicle registration as one token
    r"|\d+(?:\.\d+)?°?[A-Za-z]*"                                  # numbers with optional unit: 11.2V, 104°C
    r"|[A-Za-z]+(?:'[a-z]+)?"                                     # words, including contractions
    r"|[^\sA-Za-z\d]"                                             # punctuation
)
PLATE = re.compile(r"^[A-Za-z]{2}[- ]?\d{1,2}[- ]?[A-Za-z]{1,3}[- ]?\d{4}$")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


# --- Hand-tagged training corpus (fleet domain) ---------------------------------------
TAGGED_CORPUS = """
Engine/NOUN temperature/NOUN is/AUX very/ADV high/ADJ ./PUNCT
Motor/NOUN is/AUX getting/VERB heated/VERB again/ADV on/ADP the/DET highway/NOUN ./PUNCT
The/DET vehicle/NOUN is/AUX overheating/VERB in/ADP traffic/NOUN ,/PUNCT please/INTJ check/VERB ./PUNCT
Temperature/NOUN indicator/NOUN has/AUX crossed/VERB the/DET red/ADJ mark/NOUN ./PUNCT
Coolant/NOUN is/AUX boiling/VERB and/CCONJ steam/NOUN is/AUX coming/VERB from/ADP the/DET bonnet/NOUN ./PUNCT
Engine/NOUN becomes/VERB hot/ADJ after/ADP travelling/VERB 50/NUM km/NOUN ./PUNCT
Coolant/NOUN leakage/NOUN observed/VERB near/ADP the/DET radiator/NOUN hose/NOUN ./PUNCT
The/DET radiator/NOUN was/AUX replaced/VERB and/CCONJ the/DET coolant/NOUN was/AUX flushed/VERB ./PUNCT
Battery/NOUN voltage/NOUN is/AUX below/ADP normal/ADJ ./PUNCT
The/DET truck/NOUN is/AUX not/PART starting/VERB in/ADP the/DET morning/NOUN ./PUNCT
The/DET self/NOUN is/AUX very/ADV weak/ADJ ./PUNCT
Battery/NOUN replaced/VERB and/CCONJ terminals/NOUN cleaned/VERB ./PUNCT
Alternator/NOUN belt/NOUN is/AUX loose/ADJ and/CCONJ the/DET battery/NOUN is/AUX not/PART charging/VERB ./PUNCT
Battery/NOUN light/NOUN is/AUX glowing/VERB on/ADP the/DET dashboard/NOUN while/SCONJ driving/VERB ./PUNCT
Brakes/NOUN are/AUX not/PART working/VERB properly/ADV ,/PUNCT the/DET pedal/NOUN feels/VERB spongy/ADJ ./PUNCT
There/PRON is/VERB a/DET loud/ADJ squealing/ADJ noise/NOUN when/SCONJ I/PRON apply/VERB the/DET brake/NOUN ./PUNCT
Brake/NOUN pads/NOUN are/AUX worn/VERB out/ADP below/ADP the/DET limit/NOUN ./PUNCT
The/DET technician/NOUN replaced/VERB the/DET brake/NOUN pads/NOUN and/CCONJ topped/VERB up/ADP the/DET fluid/NOUN ./PUNCT
The/DET front/ADJ tyre/NOUN punctured/VERB near/ADP the/DET toll/NOUN plaza/NOUN ./PUNCT
A/DET rear/ADJ tyre/NOUN burst/VERB on/ADP the/DET highway/NOUN ./PUNCT
Two/NUM rear/ADJ tyres/NOUN were/AUX replaced/VERB ./PUNCT
The/DET gear/NOUN is/AUX slipping/VERB while/SCONJ climbing/VERB the/DET flyover/NOUN ./PUNCT
The/DET clutch/NOUN is/AUX very/ADV hard/ADJ and/CCONJ the/DET gear/NOUN is/AUX not/PART engaging/VERB ./PUNCT
The/DET clutch/NOUN plate/NOUN is/AUX worn/VERB out/ADP ./PUNCT
Mileage/NOUN dropped/VERB suddenly/ADV and/CCONJ there/PRON is/VERB a/DET diesel/NOUN smell/NOUN in/ADP the/DET cabin/NOUN ./PUNCT
The/DET fuel/NOUN injector/NOUN is/AUX clogged/ADJ and/CCONJ black/ADJ smoke/NOUN comes/VERB from/ADP the/DET exhaust/NOUN ./PUNCT
The/DET vehicle/NOUN stopped/VERB suddenly/ADV and/CCONJ the/DET engine/NOUN died/VERB ./PUNCT
The/DET engine/NOUN switched/VERB off/ADP on/ADP its/PRON own/ADJ and/CCONJ it/PRON will/AUX not/PART start/VERB ./PUNCT
The/DET truck/NOUN broke/VERB down/ADP near/ADP the/DET ring/NOUN road/NOUN ./PUNCT
The/DET truck/NOUN collided/VERB with/ADP a/DET two-wheeler/NOUN at/ADP a/DET signal/NOUN ./PUNCT
It/PRON hit/VERB the/DET divider/NOUN and/CCONJ the/DET front/ADJ bumper/NOUN was/AUX damaged/VERB ./PUNCT
No/DET injuries/NOUN were/AUX reported/VERB ./PUNCT
The/DET delivery/NOUN was/AUX delayed/VERB due/ADJ to/ADP a/DET vehicle/NOUN breakdown/NOUN ./PUNCT
Our/PRON shipment/NOUN arrived/VERB six/NUM hours/NOUN late/ADV ./PUNCT
The/DET driver/NOUN said/VERB the/DET truck/NOUN had/VERB a/DET problem/NOUN ./PUNCT
The/DET consignment/NOUN is/AUX still/ADV not/PART delivered/VERB ./PUNCT
He/PRON checked/VERB the/DET thermostat/NOUN and/CCONJ it/PRON was/AUX stuck/ADJ ./PUNCT
The/DET mechanic/NOUN inspected/VERB the/DET vehicle/NOUN yesterday/NOUN ./PUNCT
They/PRON should/AUX inspect/VERB the/DET radiator/NOUN every/DET month/NOUN ./PUNCT
It/PRON is/AUX very/ADV hot/ADJ outside/ADV today/NOUN ./PUNCT
The/DET temperature/NOUN reached/VERB 110°C/NUM quickly/ADV ./PUNCT
Voltage/NOUN dropped/VERB to/ADP 11.2V/NUM in/ADP Chennai/PROPN ./PUNCT
Vehicle/NOUN KA-01-AB-1234/PROPN needs/VERB a/DET new/ADJ battery/NOUN ./PUNCT
Please/INTJ send/VERB a/DET mechanic/NOUN to/ADP Pune/PROPN immediately/ADV ./PUNCT
Can/AUX you/PRON check/VERB the/DET brakes/NOUN of/ADP this/DET bus/NOUN ?/PUNCT
"""

TAGS = ("NOUN", "PROPN", "VERB", "AUX", "ADJ", "ADV", "PRON", "DET", "ADP", "NUM", "CCONJ", "SCONJ", "PART", "PUNCT", "INTJ")

# Closed-class and high-confidence words used by the rule-based tagger.
LEXICON = {
    **dict.fromkeys("the a an this that these those every each no some any all".split(), "DET"),
    **dict.fromkeys("i you he she it we they me him her us them my your his its our their there".split(), "PRON"),
    **dict.fromkeys("in on at near from to with by of for after before below above under over into during off out up down".split(), "ADP"),
    **dict.fromkeys("and or but".split(), "CCONJ"),
    **dict.fromkeys("while when because if although since".split(), "SCONJ"),
    **dict.fromkeys("is are was were be been am being has have had will would should can could may must do does did".split(), "AUX"),
    "not": "PART", "n't": "PART", "please": "INTJ",
    **dict.fromkeys("very again suddenly properly quickly immediately still also too late often never always".split(), "ADV"),
    **dict.fromkeys("high low hot cold weak loose hard soft spongy red green black white new old front rear minor loud".split(), "ADJ"),
    **dict.fromkeys("one two three four five six seven eight nine ten".split(), "NUM"),
}
CLOSED_CLASS = {"DET", "PRON", "ADP", "CCONJ", "SCONJ", "AUX", "PART", "INTJ", "PUNCT"}
# Irregular verb forms that suffix rules cannot recognise.
IRREGULAR_VERBS = frozenset("said broke hit went came got made took gave ran stuck worn burst cut began brought caught "
                            "drove fell felt found kept knew lost meant met paid put saw sent shook spent stood told "
                            "thought understood won wrote".split())
CITY_WORDS = {"bengaluru", "bangalore", "chennai", "madras", "hyderabad", "mumbai", "bombay", "pune", "delhi"}


def _shape_tag(word: str) -> str | None:
    """Tags we can assign from the word's form alone."""
    if PLATE.match(word):
        return "PROPN"
    if re.match(r"^\d", word):
        return "NUM"
    if re.match(r"^[^\w]+$", word):
        return "PUNCT"
    if word.lower() in CITY_WORDS:
        return "PROPN"
    return None


def _suffix_rule(word: str) -> str:
    w = word.lower()
    if w.endswith("ly"):
        return "ADV"
    if w.endswith(("ing", "ed")):
        return "VERB"
    if w.endswith(("ous", "ful", "ive", "able", "al", "ic")):
        return "ADJ"
    return "NOUN"


# --- 1. Rule-based tagger ----------------------------------------------------------------
def rule_based_tag(tokens: list[str]) -> list[str]:
    tags = []
    for word in tokens:
        w = word.lower()
        tags.append(_shape_tag(word) or LEXICON.get(w) or ("VERB" if w in IRREGULAR_VERBS else None)
                    or _corpus_lexicon().get(w) or _suffix_rule(word))
    # context rules (transformation-based, Brill-style)
    for i in range(1, len(tags)):
        prev = tags[i - 1]
        if prev == "DET" and tags[i] == "VERB" and not (i + 1 < len(tags) and tags[i + 1] == "NOUN"):
            tags[i] = "NOUN"                       # "the overheating" -> noun
        if prev == "DET" and tags[i] == "VERB" and i + 1 < len(tags) and tags[i + 1] == "NOUN":
            tags[i] = "ADJ"                        # "the cracked hose" -> adjective
        if prev in ("AUX", "PART") and tags[i] == "NOUN" and tokens[i].lower() in _verb_words():
            tags[i] = "VERB"                       # "will start" -> verb
    return tags


# --- 2. HMM tagger -------------------------------------------------------------------------
class HmmTagger:
    def __init__(self, corpus: str):
        self.transitions: dict[str, Counter] = defaultdict(Counter)
        self.emissions: dict[str, Counter] = defaultdict(Counter)
        self.suffix_tags: dict[str, Counter] = defaultdict(Counter)
        self.tag_counts: Counter = Counter()
        for line in corpus.strip().splitlines():
            prev = "<s>"
            for item in line.split():
                word, tag = item.rsplit("/", 1)
                word = word.lower()
                self.transitions[prev][tag] += 1
                self.emissions[tag][word] += 1
                self.tag_counts[tag] += 1
                if word.isalpha() and len(word) > 3:
                    self.suffix_tags[word[-3:]][tag] += 1
                prev = tag
            self.transitions[prev]["</s>"] += 1
        self.vocab = {w for counts in self.emissions.values() for w in counts}
        # Log transition probabilities precomputed once: rows = previous tag (TAGS then <s>),
        # columns = next tag (TAGS then </s>). Viterbi then needs no per-step probability lookups.
        self.log_trans = np.array([[math.log(self.p_transition(prev, tag)) for tag in (*TAGS, "</s>")]
                                   for prev in (*TAGS, "<s>")])
        self._log_emit_cache: dict[str, np.ndarray] = {}

    def log_emissions(self, word: str) -> np.ndarray:
        """log P(word | tag) for every tag, memoised per word form."""
        vector = self._log_emit_cache.get(word)
        if vector is None:
            vector = np.array([math.log(self.p_emission(t, word)) for t in TAGS])
            if len(self._log_emit_cache) < 50_000:
                self._log_emit_cache[word] = vector
        return vector

    def p_transition(self, prev: str, tag: str) -> float:
        counts = self.transitions[prev]
        return (counts[tag] + 1) / (sum(counts.values()) + len(TAGS) + 1)   # add-one smoothing

    def p_emission(self, tag: str, word: str) -> float:
        w = word.lower()
        # Tag-dictionary constraint: closed-class words (the, is, in...) have exactly one tag,
        # and an open-class word can never be tagged with a closed-class tag.
        if w in LEXICON and LEXICON[w] in CLOSED_CLASS:
            return 1.0 if tag == LEXICON[w] else 1e-12
        if tag in CLOSED_CLASS and not (tag == "PUNCT" and _shape_tag(word) == "PUNCT"):
            return 1e-12
        if w in self.vocab:
            return (self.emissions[tag][w] + 1) / (self.tag_counts[tag] + len(self.vocab) + 1)
        # Unknown word: shape rules first, then suffix statistics, then a small floor.
        shape = _shape_tag(word)
        if shape:
            return 0.9 if tag == shape else 1e-6
        suffix = self.suffix_tags.get(w[-3:])
        if suffix:
            return 0.1 * (suffix[tag] + 0.1) / (sum(suffix.values()) + 0.1 * len(TAGS))
        return 0.1 * (0.6 if tag == _suffix_rule(word) else 0.4 / len(TAGS))

    def tag(self, tokens: list[str]) -> list[str]:
        """Viterbi decoding in log space, vectorised over tags: each step is one [15 x 15] max."""
        if not tokens:
            return []
        n_tags = len(TAGS)
        trans = self.log_trans[:n_tags, :n_tags]
        score = self.log_trans[n_tags, :n_tags] + self.log_emissions(tokens[0])
        back = []
        for word in tokens[1:]:
            candidates = score[:, None] + trans          # [previous tag, current tag]
            best_prev = candidates.argmax(axis=0)        # first maximum, as in the scalar version
            back.append(best_prev)
            score = candidates[best_prev, np.arange(n_tags)] + self.log_emissions(word)
        last = int((score + self.log_trans[:n_tags, n_tags]).argmax())
        path = [last]
        for best_prev in reversed(back):
            path.append(int(best_prev[path[-1]]))
        return [TAGS[i] for i in reversed(path)]


@lru_cache(maxsize=1)
def hmm() -> HmmTagger:
    return HmmTagger(TAGGED_CORPUS)


@lru_cache(maxsize=1)
def _corpus_lexicon() -> dict:
    """Most frequent tag of every word in the training corpus (a learned dictionary)."""
    best: dict[str, Counter] = defaultdict(Counter)
    for tag, counts in hmm().emissions.items():
        for word, n in counts.items():
            best[word][tag] += n
    return {w: c.most_common(1)[0][0] for w, c in best.items()}


@lru_cache(maxsize=1)
def _training_tag_sets() -> dict:
    seen: dict[str, set] = defaultdict(set)
    for tag, counts in hmm().emissions.items():
        for word in counts:
            seen[word].add(tag)
    return seen


def _unambiguous_training_tag(word: str) -> str | None:
    """A word seen with only one tag in the training corpus keeps that tag."""
    tags = _training_tag_sets().get(word)
    return next(iter(tags)) if tags and len(tags) == 1 else None


@lru_cache(maxsize=1)
def _verb_words() -> frozenset:
    return frozenset(hmm().emissions["VERB"])


def hmm_tag(tokens: list[str]) -> list[str]:
    return hmm().tag(tokens)


# --- 3. Hybrid tagger ------------------------------------------------------------------------
def hybrid_tag(tokens: list[str], hmm_tags: list[str] | None = None) -> list[str]:
    tags = list(hmm_tags) if hmm_tags is not None else hmm_tag(tokens)
    for i, word in enumerate(tokens):
        w = word.lower()
        sure = (_shape_tag(word) or LEXICON.get(w) or ("VERB" if w in IRREGULAR_VERBS else None)
                or _unambiguous_training_tag(w))
        if sure:
            tags[i] = sure
    for i in range(1, len(tags)):
        if tags[i - 1] == "DET" and tags[i] in ("VERB", "AUX") and not (i + 1 < len(tags) and tags[i + 1] == "NOUN"):
            tags[i] = "NOUN"
    return tags


def tag_all(text: str) -> dict:
    tokens = tokenize(text)
    rule, stochastic = rule_based_tag(tokens), hmm_tag(tokens)
    hybrid = hybrid_tag(tokens, stochastic)
    unknown = [t for t in tokens if t.lower() not in hmm().vocab and not _shape_tag(t)]
    return {"tokens": tokens, "rule": rule, "hmm": stochastic, "hybrid": hybrid,
            "agreement": round(sum(a == b == c for a, b, c in zip(rule, stochastic, hybrid)) / max(len(tokens), 1), 2),
            "unknownWords": unknown}
