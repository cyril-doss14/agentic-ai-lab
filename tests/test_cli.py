"""Exercise actual command-line entrypoints without network or credentials."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from agents.provider import model_callable

ROOT = Path(__file__).resolve().parents[1]


class CLI(unittest.TestCase):
    def run_cli(self, *args, successful=True):
        proc = subprocess.run(
            [sys.executable, "cli.py", *args],
            cwd=ROOT, capture_output=True, text=True, timeout=20,
        )
        if successful:
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(proc.stdout)
        self.assertNotEqual(proc.returncode, 0)
        return proc

    def test_three_default_demos(self):
        career = self.run_cli("career")
        self.assertEqual(career["application_plans"][0]["status"], "ready_for_review")
        self.assertFalse(career["submission_supported"])
        risk = self.run_cli("risk")
        evaluation = risk["evidence"]["evaluation"]
        self.assertEqual(evaluation["n"], 200)
        self.assertGreater(evaluation["auc"], evaluation["training_prevalence_baseline"]["auc"])
        self.assertLess(evaluation["brier"], evaluation["training_prevalence_baseline"]["brier"])
        self.assertTrue(risk["review_required"])
        incident = self.run_cli("incident")
        self.assertFalse(incident["incidents"][0]["remediation_proposal"]["executed"])

    def test_review_handoff(self):
        report = self.run_cli("career", "--input", "examples/career_fictional_input.json")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report))
            approved = self.run_cli("career", "--input", str(path), "--approve", report["review_hash"])
            self.assertFalse(approved["submitted"])
            self.assertEqual(len(approved["approved_for_human_handoff"]), 1)

    def test_reject_invalid_flags(self):
        for args in (
            ("incident", "--input", "examples/career_fictional_input.json"),
            ("career", "--approve", "stale"),
            ("career", "--provider", "cloud", "--input", "examples/career_fictional_input.json"),
            ("risk", "--provider", "cloud", "--question", "custom input"),
        ):
            with self.subTest(args=args):
                self.assertIn("error:", self.run_cli(*args, successful=False).stderr)

    def test_provider_reject_nonloopback(self):
        with patch.dict(os.environ, {"MODEL_BASE_URL": "http://example.test/v1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "loopback"):
                model_callable("local")

    def test_provider_reject_plaintext_cloud(self):
        with patch.dict(os.environ, {"MODEL_BASE_URL": "http://example.test/v1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "HTTPS"):
                model_callable("cloud")

    def test_provider_missing_model(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "MODEL_NAME"):
                model_callable("local")


if __name__ == "__main__":
    unittest.main()
