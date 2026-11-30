"""Offline tests for the web UI: no models, API calls or network beyond localhost.

    python webapp/tests/test_webapp.py
"""

import json
from pathlib import Path
import sys
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from webapp.pipeline import JobQueue, summarize, validate_patient, validate_selection  # noqa: E402
from webapp.server import make_handler  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402

COMPONENTS = {"agentic_both": {"agent_both": "agent_both"}}


def fake_result(patient_id, status="completed"):
    return {
        "id": patient_id, "status": status,
        "components": {"agent_both": {
            "component": "agent_both", "status": "completed", "error": None,
            "outputs": {"example": "Reference patient text", "Key_info": "Guideline text"},
            "capture": {"agent_backend": "langgraph", "selected_reference_patient": {"id": "ref1"},
                        "model_responses": {"agent_control": [{}, {}]},
                        "agent": {"patient_ref": "P1", "guideline_refs": ["G1"], "searches": 2,
                                  "finished": True, "stop_reason": "finish",
                                  "trace": [{"search": 1, "tool": "search_similar_patients", "input": "q", "output": "[P1] x"}],
                                  "usage": [{"prompt_tokens": 100, "completion_tokens": 20},
                                            {"prompt_tokens": 50, "completion_tokens": 5}],
                                  "screened_questions": []}}}},
        "variants": {"agentic_both": {
            "status": status, "error": None, "components": {"agent_both": "agent_both"},
            "assessment_plan_prompts": {"system": "s", "user": "u"},
            "assessment_plans": {"gpt_4o_mini": {
                "status": status, "error": None, "assessment_plan_raw": "{}",
                "predictions": [{"condition": f"C{i}", "plan": ["a"]} for i in range(3)],
                "model_responses": [{"token_usage": {"prompt_tokens": 10, "completion_tokens": 3}}]}}}},
    }


class FakeService:
    available_models = ["gpt_4o_mini", "ollama_gemma3_4b"]
    state, state_message = "ready", "Ready"

    def __init__(self, fail_ids=()):
        self.fail_ids, self.calls, self.active, self.max_active = set(fail_ids), [], 0, 0
        self.lock = threading.Lock()

    def wait_ready(self, progress=None):
        pass

    def model_info(self):
        return [{"id": m, "model": m, "endpoint": None, "local": False, "reachable": True}
                for m in self.available_models]

    def variant_components(self, variants, models):
        return COMPONENTS

    def run(self, patient, variants, models, progress):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            progress("Agent: searching similar patients", "query sk-SECRET")
            time.sleep(0.05)
            if patient["id"] in self.fail_ids:
                raise RuntimeError("boom")
            self.calls.append((patient["id"], tuple(variants), tuple(models)))
            return fake_result(patient["id"])
        finally:
            with self.lock:
                self.active -= 1


def wait_done(jobs, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if all(j.status in ("completed", "failed") for j in jobs.list()):
            return
        time.sleep(0.02)
    raise AssertionError("jobs did not finish")


class ValidationTests(unittest.TestCase):
    def test_patient_requires_text(self):
        with self.assertRaises(ValueError):
            validate_patient({"subjective": "x", "objective": " "})
        with self.assertRaises(ValueError):
            validate_patient(["not", "a", "dict"])

    def test_patient_id_generated_and_checked(self):
        self.assertTrue(validate_patient({"subjective": "s", "objective": "o"})["id"].startswith("web_"))
        self.assertEqual(validate_patient({"id": "copd_1", "subjective": "s", "objective": "o"})["id"], "copd_1")
        with self.assertRaises(ValueError):
            validate_patient({"id": "../../etc", "subjective": "s", "objective": "o"})

    def test_selection_is_ordered_and_restricted(self):
        variants, models = validate_selection(["agentic_both", "agentic_guidelines"], ["b", "a"], ["a", "b", "c"])
        self.assertEqual(variants, ["agentic_guidelines", "agentic_both"])
        self.assertEqual(models, ["a", "b"])
        for bad in ((["llm_only"], ["a"]), (["agentic_both"], []), (["agentic_both"], ["zzz"])):
            with self.assertRaises(ValueError):
                validate_selection(*bad, ["a"])


class SummaryTests(unittest.TestCase):
    def test_summary_extracts_agent_and_predictions(self):
        summary = summarize(fake_result("p1"), COMPONENTS)
        variant = summary["variants"][0]
        evidence = variant["evidence"][0]
        self.assertEqual(evidence["backend"], "langgraph")
        self.assertEqual(evidence["agent_tokens"], {"prompt": 150, "completion": 25, "calls": 2})
        self.assertEqual(evidence["guideline_refs"], ["G1"])
        self.assertEqual(len(variant["models"][0]["predictions"]), 3)
        self.assertIsNone(variant["models"][0]["raw"])  # raw only shown when parsing failed


class QueueTests(unittest.TestCase):
    def test_jobs_run_one_at_a_time_and_failures_are_isolated(self):
        service = FakeService(fail_ids={"bad"})
        jobs = JobQueue(service, save_dir=None)
        patients = [validate_patient({"id": i, "subjective": "s", "objective": "o"}) for i in ("a", "bad", "c")]
        created = jobs.submit(patients, ["agentic_both"], ["gpt_4o_mini"])
        wait_done(jobs)
        self.assertEqual(service.max_active, 1)
        self.assertEqual([j.status for j in created], ["completed", "failed", "completed"])
        self.assertIn("boom", created[1].error)
        self.assertEqual(created[0].batch, created[2].batch)
        self.assertEqual(created[0].summary["variants"][0]["variant"], "agentic_both")
        jobs.stop()

    def test_saved_results_go_to_given_directory(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            jobs = JobQueue(FakeService(), save_dir=Path(tmp))
            jobs.submit([validate_patient({"id": "a", "subjective": "s", "objective": "o"})],
                        ["agentic_both"], ["gpt_4o_mini"])
            wait_done(jobs)
            files = list(Path(tmp).glob("*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(json.loads(files[0].read_text())["result"]["id"], "a")
            jobs.stop()


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = FakeService()
        cls.jobs = JobQueue(cls.service, save_dir=None)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.service, cls.jobs))
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.jobs.stop()

    def request(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        req = Request(self.base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urlopen(req, timeout=5) as response:
                return response.status, response.read()
        except HTTPError as exc:
            return exc.code, exc.read()

    def test_index_and_status(self):
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn(b"MED-COPILOT", body)
        status, body = self.request("/api/status")
        self.assertEqual(json.loads(body)["state"], "ready")

    def test_submit_poll_and_download(self):
        status, body = self.request("/api/jobs", {
            "patients": [{"id": "http_1", "subjective": "s", "objective": "o"}],
            "variants": ["agentic_both"], "models": ["gpt_4o_mini"]})
        self.assertEqual(status, 202, body)
        job_id = json.loads(body)["jobs"][0]
        wait_done(self.jobs)
        status, body = self.request(f"/api/jobs/{job_id}")
        job = json.loads(body)
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["summary"]["variants"][0]["models"][0]["model"], "gpt_4o_mini")
        status, body = self.request(f"/api/jobs/{job_id}/raw")
        self.assertEqual(json.loads(body)["id"], "http_1")

    def test_rejects_bad_requests(self):
        cases = [
            {"patients": [], "variants": ["agentic_both"], "models": ["gpt_4o_mini"]},
            {"patients": [{"subjective": "s"}], "variants": ["agentic_both"], "models": ["gpt_4o_mini"]},
            {"patients": [{"subjective": "s", "objective": "o"}], "variants": ["llm_only"], "models": ["gpt_4o_mini"]},
            {"patients": [{"subjective": "s", "objective": "o"}] * 21, "variants": ["agentic_both"], "models": ["gpt_4o_mini"]},
        ]
        for case in cases:
            status, _ = self.request("/api/jobs", case)
            self.assertEqual(status, 400, case)
        status, _ = self.request("/api/jobs", {"patients": [{"subjective": "s", "objective": "o"}],
                                               "variants": ["agentic_both"], "models": ["gpt_4o_mini"]},
                                 headers={"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(self.request("/api/jobs/nope")[0], 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
