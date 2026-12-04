"""Tests for the NLP engine and the API security rules.

Run from the project root:  python3 -m unittest discover tests -v
"""
import io
import json
import unittest

from fleetiq.entities import extract_entities, first_value
from fleetiq.http_utils import JsonApiHandler
from fleetiq.service import analyze, analyze_batch, ask, search, stats


class FaultNormalisationTests(unittest.TestCase):
    def test_six_driver_phrasings_map_to_one_fault(self):
        phrasings = [
            "Engine temperature is very high.", "Motor is getting heated.", "Vehicle is overheating.",
            "Temperature indicator has crossed the red mark.", "Coolant is boiling.",
            "Engine becomes hot after travelling 50 km.",
        ]
        for text in phrasings:
            with self.subTest(text=text):
                self.assertEqual(analyze(text)["canonicalFault"], "Engine Overheating")

    def test_context_shows_no_fault(self):
        self.assertEqual(analyze("It is very hot outside today")["canonicalFault"], "No fault detected")
        self.assertEqual(analyze("Vehicle stopped at toll plaza")["canonicalFault"], "No fault detected")

    def test_batch_matches_single(self):
        texts = ["Motor is getting heated.", "Brakes are not working, pedal spongy", "It is very hot outside today"]
        batch = analyze_batch(texts)
        for text, result in zip(texts, batch):
            single = analyze(text)
            self.assertEqual(result["canonicalFault"], single["canonicalFault"])
            self.assertEqual(result["severity"], single["severity"])

    def test_brake_failure_is_critical(self):
        self.assertEqual(analyze("Brakes are not working, pedal spongy")["severity"]["label"], "Critical")


class EntityTests(unittest.TestCase):
    def test_vehicle_id_city_and_voltage(self):
        entities = extract_entities("Battery voltage is 11.2V on KA01AB1234 in Bangalore")
        self.assertEqual(first_value(entities, "VEHICLE_ID"), "KA-01-AB-1234")
        self.assertEqual(first_value(entities, "CITY"), "Bengaluru")
        self.assertEqual(first_value(entities, "VOLTAGE"), "11.2 V")


class RetrievalTests(unittest.TestCase):
    def test_search_matches_meaning_not_only_words(self):
        results = search("motor getting heated")["results"]
        self.assertTrue(results)
        self.assertTrue(all(r["category"] == "Cooling System" for r in results[:5]))

    def test_question_answering_uses_filters_and_cites_evidence(self):
        result = ask("Which Chennai vehicles had repeated overheating?")
        self.assertEqual(result["understood"]["city"], "Chennai")
        self.assertEqual(result["understood"]["fault"], "Engine Overheating")
        self.assertTrue(all(e["city"] == "Chennai" for e in result["evidence"]))

    def test_stats(self):
        self.assertEqual(stats()["total"], 200)


class _FakeRequest(JsonApiHandler):
    """Drives the real handler without opening a network socket."""

    def __init__(self, method, path, body=b"", content_type="application/json"):
        self.path, self.command, self.request_version = path, method, "HTTP/1.1"
        self.headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        self.rfile, self.wfile = io.BytesIO(body), io.BytesIO()
        self.requestline, self.client_address = f"{method} {path}", ("127.0.0.1", 0)
        getattr(self, f"do_{method}")()

    def log_message(self, *args):
        pass

    @property
    def status(self):
        return int(self.wfile.getvalue().split(b" ")[1])

    @property
    def json(self):
        return json.loads(self.wfile.getvalue().split(b"\r\n\r\n", 1)[1])


class ApiSecurityTests(unittest.TestCase):
    def post(self, path, payload, **kwargs):
        return _FakeRequest("POST", path, json.dumps(payload).encode(), **kwargs)

    def test_valid_request(self):
        self.assertEqual(self.post("/api/analyze", {"text": "Coolant is boiling"}).status, 200)

    def test_rejects_wrong_method(self):
        self.assertEqual(_FakeRequest("GET", "/api/analyze").status, 405)

    def test_rejects_unknown_route(self):
        self.assertEqual(_FakeRequest("GET", "/api/secret").status, 404)

    def test_rejects_non_json_content_type(self):
        self.assertEqual(self.post("/api/analyze", {"text": "x"}, content_type="text/plain").status, 415)

    def test_rejects_oversized_text(self):
        self.assertEqual(self.post("/api/analyze", {"text": "a" * 5000}).status, 413)

    def test_rejects_empty_and_wrong_types(self):
        self.assertEqual(self.post("/api/analyze", {"text": "   "}).status, 400)
        self.assertEqual(self.post("/api/analyze", {"text": 123}).status, 400)
        self.assertEqual(self.post("/api/analyze", ["not", "an", "object"]).status, 400)

    def test_rejects_unknown_filter_values(self):
        self.assertEqual(self.post("/api/search", {"q": "brake", "city": "Atlantis"}).status, 400)

    def test_rejects_too_many_batch_items(self):
        self.assertEqual(self.post("/api/analyze", {"texts": ["brake"] * 51}).status, 413)

    def test_records_filter(self):
        response = _FakeRequest("GET", "/api/records?severity=Critical")
        self.assertEqual(response.status, 200)
        self.assertTrue(all(r["severity"] == "Critical" for r in response.json["records"]))
        self.assertEqual(_FakeRequest("GET", "/api/records?severity=Urgent").status, 400)

    def test_lab_tools_and_validation(self):
        self.assertEqual(self.post("/api/lab", {"tool": "fsa", "plate": "KA-01-AB-1234"}).status, 200)
        self.assertEqual(self.post("/api/lab", {"tool": "attention", "text": "Coolant is boiling", "layer": 9}).status, 400)
        self.assertEqual(self.post("/api/lab", {"tool": "generate", "temperature": 50}).status, 400)
        self.assertEqual(self.post("/api/lab", {"tool": "rm -rf"}).status, 400)

    def test_ask_context_is_validated(self):
        ok = self.post("/api/ask", {"question": "What fixed them?", "context": {"city": "Chennai", "fault": "Engine Overheating"}})
        self.assertEqual(ok.status, 200)
        self.assertIn("city", ok.json["understood"]["inherited"])
        self.assertEqual(self.post("/api/ask", {"question": "x", "context": {"city": "Gotham"}}).status, 400)
        self.assertEqual(self.post("/api/ask", {"question": "x", "context": {"vehicle": "DROP TABLE"}}).status, 400)

    def test_search_model_validation(self):
        self.assertEqual(self.post("/api/search", {"q": "brake", "model": "bert"}).status, 200)
        self.assertEqual(self.post("/api/search", {"q": "brake", "model": "gpt9"}).status, 400)

    def test_rejects_malformed_json(self):
        self.assertEqual(_FakeRequest("POST", "/api/ask", b"{not json").status, 400)


if __name__ == "__main__":
    unittest.main()
