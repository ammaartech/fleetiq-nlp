"""Public entry points of the NLP engine. The API layer calls only these functions.

analyze() runs the whole pipeline on one message, in this order:
    spelling correction -> tokens, morphology, POS tags (rule / HMM / hybrid)
    -> constituency + dependency parse -> relation extraction
    -> named entities + FSA plate validation -> BERT sentence embedding
    -> word-sense disambiguation (Lesk + BERT) -> 4 classifiers + ensemble
    -> final fault decision -> severity triage -> n-gram perplexity -> coreference
    -> similar past incidents (hybrid retrieval)
"""
from __future__ import annotations

import numpy as np

from . import bert, coreference, fsa, language_model, ml_classifiers, parsing, pos_tagger, retrieval, summarize, topics
from . import transformer_lab
from .ambiguity import detect_ambiguity, says_not_a_fault
from .analytics import dashboard_stats, list_records
from .classifier import NO_FAULT, classify, triage
from .data import CARGO_TYPES, CITIES, RECORDS, SOURCES
from .entities import extract_entities
from .morphology import parse_text as morphology_parse
from .qa import ask as _ask
from .spelling import correct_text
from .taxonomy import FAULTS
from .text_utils import stem, tokenize
from .vectors import record_vectors, word_vectors

__all__ = ["analyze", "analyze_batch", "search", "ask", "stats", "records", "lab"]

SIMILAR_INCIDENTS = 4
BERT_DECISION_THRESHOLD = 0.40   # nearest labelled record must be at least this similar
NEAREST_EXAMPLES = 3


def _final_decision(text: str, vector: np.ndarray, rules: dict, models: dict, ambiguity: list) -> tuple[dict, str, list]:
    """Pick the fault: context override -> BERT (if confident) -> rules -> unclassified."""
    sims = record_vectors() @ vector
    order = np.argsort(-sims)[:NEAREST_EXAMPLES]
    nearest = [{"text": RECORDS[i]["text"], "fault": FAULTS[RECORDS[i]["label"]].name,
                "similarity": round(float(sims[i]), 3)} for i in order]
    top_similarity = float(sims[order[0]])

    if rules["score"] <= 2 and says_not_a_fault(ambiguity):
        return {**NO_FAULT, "evidence": [a["word"] for a in ambiguity]}, "Word-sense disambiguation (context is not a fault)", nearest
    if top_similarity >= BERT_DECISION_THRESHOLD:
        b = models["bert"]
        fault = FAULTS[b["label"]]
        evidence = rules["evidence"] if rules["key"] == b["label"] else []
        return ({"key": b["label"], "name": fault.name, "category": fault.category, "confidence": b["confidence"],
                 "evidence": evidence}, "BERT embeddings + kNN (best model on held-out test)", nearest)
    if rules["score"] > 0:
        return rules, "Rule-based taxonomy (BERT similarity too low)", nearest
    return {**rules, "key": "unknown"}, "No model was confident", nearest


def analyze(text: str) -> dict:
    """Run the full NLP pipeline on one piece of text."""
    spelling = correct_text(text)
    return _analyze_corrected(text, spelling, bert.embed([spelling["corrected"]])[0])


def analyze_batch(texts: list[str]) -> list[dict]:
    """analyze() for many texts, with every sentence embedding computed in one batched
    transformer pass (length-bucketed) instead of one pass per text."""
    spellings = [correct_text(t) for t in texts]
    vectors = bert.embed([s["corrected"] for s in spellings])
    return [_analyze_corrected(t, s, v) for t, s, v in zip(texts, spellings, vectors)]


def _analyze_corrected(text: str, spelling: dict, vector: np.ndarray) -> dict:
    working = spelling["corrected"]
    classification = classify(working)
    rules = classification["primary"]
    ambiguity = detect_ambiguity(working, vector)
    models = ml_classifiers.predict_all(working, vector)
    final, decided_by, nearest = _final_decision(working, vector, rules, models, ambiguity)

    tokens = tokenize(working)
    pos = pos_tagger.tag_all(working)
    entities = extract_entities(working)
    plates = [fsa.run(e["text"]) for e in entities if e["type"] == "VEHICLE_ID"]
    severity = triage(working, final["key"])
    secondary = [s for s in classification["secondary"] if s["key"] != final["key"]]

    return {
        "text": text,
        "correctedText": working,
        "spelling": spelling,
        "normalized": {"tokens": tokens, "stems": [stem(t) for t in tokens]},
        "morphology": morphology_parse(pos["tokens"]),
        "pos": pos,
        "parse": parsing.parse(working),
        "canonicalFault": final["name"],
        "category": final["category"],
        "confidence": final["confidence"],
        "evidence": final["evidence"],
        "decidedBy": decided_by,
        "nearestExamples": nearest,
        "models": models,
        "secondary": [{"name": s["name"], "category": s["category"], "confidence": s["confidence"]} for s in secondary],
        "entities": entities,
        "plateValidation": plates,
        "ambiguity": ambiguity,
        "coreference": coreference.resolve(working),
        "languageModel": language_model.score(working),
        "severity": severity,
        "similar": retrieval.retrieve(working, "hybrid", limit=SIMILAR_INCIDENTS, query_vector=vector)["results"],
    }


def search(query: str, model: str = "hybrid", limit: int = 15, city=None, source=None, category=None) -> dict:
    if not query:
        return {"query": "", "model": model, "expandedConcepts": [], "total": 0, "results": []}
    return retrieval.retrieve(query, model, limit=limit, city=city, source=source, category=category)


def ask(question: str, context: dict | None = None) -> dict:
    return _ask(question, context)


METADATA = {
    "cities": list(CITIES),
    "cargo": list(CARGO_TYPES),
    "sources": list(SOURCES),
    "categories": list(dict.fromkeys(f.category for f in FAULTS.values())),
    "severities": ["Critical", "High", "Medium", "Low", "Info"],
    "faults": [f.name for f in FAULTS.values()],
    "searchModels": list(retrieval.MODELS),
}


def stats() -> dict:
    return {**dashboard_stats(), "topics": topics.topics(), "meta": METADATA}


def records(severity: str | None = None, city: str | None = None, category: str | None = None) -> dict:
    """All stored records, most urgent first, with optional filters."""
    items = list_records(severity=severity, city=city, category=category)
    return {"count": len(items), "records": items}


def lab(tool: str, params: dict) -> dict:
    """Interactive NLP Lab tools (validated in routes.py)."""
    if tool == "positional":
        return transformer_lab.positional_encoding(params["positions"], params["dims"])
    if tool == "attention":
        return transformer_lab.attention(params["text"], params["layer"], params["head"])
    if tool == "generate":
        return language_model.generate(params["prompt"], params["temperature"], params["seed"])
    if tool == "neighbours":
        word = params["word"]
        wv = word_vectors()
        return {"word": word, "bert": transformer_lab.bert_neighbours(word),
                "ppmi": wv.neighbours(word, method="ppmi"), "svd": wv.neighbours(word, method="svd"),
                "contexts": wv.top_ppmi_contexts(word)}
    if tool == "embeddings":
        return transformer_lab.embedding_map()
    if tool == "topics":
        return topics.topics()
    if tool == "evaluation":
        return {"classification": ml_classifiers.evaluate(), "retrieval": retrieval.evaluate(),
                "goodTuring": language_model.good_turing_table()}
    if tool == "summarize":
        return summarize.summarize_text(params["text"], params["sentences"])
    if tool == "fsa":
        return fsa.run(params["plate"])
    raise ValueError(f"unknown tool {tool}")
