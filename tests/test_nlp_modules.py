"""Tests for every syllabus NLP component.

Run from the project root:  python3 -m unittest discover tests -v
"""
import json
import os
import unittest

import numpy as np

from fleetiq import (bert, coreference, fsa, language_model, ml_classifiers, parsing, retrieval, summarize, topics,
                     transformer_lab)
from fleetiq.ambiguity import detect_ambiguity
from fleetiq.morphology import parse as morph
from fleetiq.pos_tagger import tag_all
from fleetiq.spelling import correct_text, edit_distance
from fleetiq.vectors import word_vectors

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "bert_reference.json")


class Module1WordLevel(unittest.TestCase):
    def test_edit_distance(self):
        self.assertEqual(edit_distance("radiater", "radiator"), 1)
        self.assertEqual(edit_distance("tyer", "tyre"), 1)          # transposition counts as one edit
        self.assertEqual(edit_distance("kitten", "sitting"), 3)

    def test_spelling_correction(self):
        result = correct_text("radiater leking, engin overheting, milage dropped")
        self.assertEqual(result["corrected"], "radiator leaking, engine overheating, mileage dropped")
        self.assertEqual(correct_text("The number plate is clean")["corrections"], [])   # real words untouched

    def test_fsa(self):
        self.assertTrue(fsa.run("KA-01-AB-1234")["accepted"])
        self.assertTrue(fsa.run("TN09AB1234")["accepted"])
        self.assertFalse(fsa.run("XX-01-AB-1234")["accepted"])      # not a state code
        self.assertFalse(fsa.run("KA-01-AB-123")["accepted"])       # too few digits

    def test_morphology(self):
        self.assertEqual((morph("overheating")["prefix"][:4], morph("overheating")["root"]), ("over", "heat"))
        self.assertEqual(morph("replaced")["root"], "replace")
        self.assertEqual(morph("batteries")["root"], "battery")
        self.assertEqual(morph("slipping")["root"], "slip")

    def test_pos_taggers(self):
        result = tag_all("The driver said it stopped suddenly after the coolant leaked.")
        expected = ["DET", "NOUN", "VERB", "PRON", "VERB", "ADV", "ADP", "DET", "NOUN", "VERB", "PUNCT"]
        self.assertEqual(result["hybrid"], expected)
        self.assertEqual(result["hmm"], expected)


class Module2NgramsAndParsing(unittest.TestCase):
    def test_perplexity_flags_unusual_text(self):
        self.assertFalse(language_model.score("Engine temperature is very high.")["unusual"])
        self.assertTrue(language_model.score("Purple elephants dancing on the moon quietly")["unusual"])

    def test_simple_good_turing_is_smooth(self):
        table = language_model.good_turing_table()
        smoothed = [row["cStar"] for row in table[:5]]
        self.assertEqual(smoothed, sorted(smoothed))                 # adjusted counts increase with c

    def test_temperature_flattens_distribution(self):
        cold = language_model.generate("coolant", 0.2, seed=1)["distribution"]
        hot = language_model.generate("coolant", 3.0, seed=1)["distribution"]
        self.assertGreater(cold[0]["p"], hot[0]["p"])

    def test_cky_and_dependencies(self):
        result = parsing.parse("Coolant is boiling and the radiator hose cracked")
        self.assertTrue(result["constituency"]["complete"])
        self.assertIn({"subject": "radiator hose", "predicate": "cracked"}, result["relations"])
        self.assertIn({"subject": "brake pads", "predicate": "worn out"}, parsing.parse("Brake pads worn out.")["relations"])


class Module3LexicalSemantics(unittest.TestCase):
    def test_bert_matches_reference_model(self):
        with open(FIXTURE, encoding="utf-8") as f:
            items = json.load(f)["items"]
        tokenizer = bert.model().tokenizer
        vectors = bert.embed([i["text"] for i in items])
        for item, vec in zip(items, vectors):
            self.assertEqual(tokenizer.encode(item["text"])[0], item["ids"])
            self.assertGreater(float(np.dot(vec, np.array(item["vector"]))), 0.9999)

    def test_bert_stays_float32(self):
        # A float64 scalar anywhere in the forward pass silently promotes the network to float64
        # (NumPy 2 casting rules) and makes it about 3x slower.
        hidden, _, attentions = bert.model().forward([[101, 3194, 2003, 2980, 102]], return_attentions=True)
        self.assertEqual(hidden.dtype, np.float32)
        self.assertEqual(attentions[0].dtype, np.float32)
        self.assertEqual(bert.embed(["engine is hot", "a longer sentence about brake pads"]).dtype, np.float32)

    def test_bounded_edit_distance_matches_full(self):
        for a, b in [("radiater", "radiator"), ("tyer", "tyre"), ("kitten", "sitting"), ("vibraton", "vibration"),
                     ("abc", "abcdef"), ("engin", "engine"), ("leking", "leaking"), ("", "ab")]:
            for limit in (1, 2):
                self.assertEqual(edit_distance(a, b, limit), min(edit_distance(a, b), limit + 1), (a, b, limit))

    def test_wsd(self):
        hot = detect_ambiguity("It is very hot outside today")[0]
        self.assertEqual(hot["resolved"], "ambient weather (not a fault)")
        leak = detect_ambiguity("Fuel leak near the tank")[0]
        self.assertEqual(leak["resolved"], "fuel leak")

    def test_classifier_evaluation(self):
        report = ml_classifiers.evaluate()
        scores = {s["model"]: s["accuracy"] for s in report["scores"]}
        self.assertGreaterEqual(scores["bert"], 0.9)
        self.assertGreaterEqual(scores["bert"], scores["naiveBayes"])

    def test_word_vectors(self):
        neighbours = [n["word"] for n in word_vectors().neighbours("battery", k=6)]
        self.assertIn("alternator", neighbours)


class Module4Retrieval(unittest.TestCase):
    def test_boolean_query(self):
        results = retrieval.retrieve("brake AND (pads OR fluid) NOT replaced", "boolean", limit=50)["results"]
        self.assertTrue(results)
        for r in results:
            text = r["text"].lower()
            self.assertIn("brake", text)
            self.assertNotIn("replaced", text)

    def test_dense_retrieval_quality(self):
        scores = {s["model"]: s for s in retrieval.evaluate()["scores"]}
        self.assertGreaterEqual(scores["bert"]["precisionAt5"], 0.8)
        self.assertGreater(scores["bert"]["precisionAt5"], scores["bm25"]["precisionAt5"])

    def test_textrank(self):
        text = ("The truck left Chennai with medicines. Near Vellore the driver saw the temperature gauge rising. "
                "Steam came from the bonnet and the engine was overheating. A technician replaced the radiator hose.")
        self.assertEqual(len(summarize.summarize_text(text, 2)["summary"]), 2)

    def test_topics(self):
        self.assertGreaterEqual(len(topics.topics()["topics"]), 5)


class Module5Transformers(unittest.TestCase):
    def test_positional_encoding(self):
        pe = np.array(transformer_lab.positional_encoding(8, 16)["sinusoidal"])
        np.testing.assert_allclose(pe[0, 0::2], 0.0, atol=1e-3)     # sin(0) = 0
        np.testing.assert_allclose(pe[0, 1::2], 1.0, atol=1e-3)     # cos(0) = 1
        self.assertAlmostEqual(pe[1, 0], round(np.sin(1.0), 3), places=3)

    def test_attention_rows_are_distributions(self):
        matrix = np.array(transformer_lab.attention("Coolant is boiling", 5)["matrix"])
        np.testing.assert_allclose(matrix.sum(1), 1.0, atol=0.01)

    def test_coreference(self):
        chains = coreference.resolve("The truck overheated near Pune. It was towed to the depot.")
        self.assertEqual(chains[0]["antecedent"], "truck")
        chains = coreference.resolve("The technician said he replaced the brake pads.")
        self.assertEqual(chains[0]["antecedent"], "technician")


if __name__ == "__main__":
    unittest.main()
