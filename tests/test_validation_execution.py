import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import PropertyMock, patch

from experiments.validation_benchmark.execution import REFERENCE, WRONG_DATE, ScriptedPlan, differences, run
from health_agent.ds_sandbox import PythonSandbox


class ValidationExecutionTests(unittest.TestCase):
    def test_no_fallback_when_project_sandbox_is_absent(self):
        with TemporaryDirectory() as folder, patch.object(
            PythonSandbox, "available", new_callable=PropertyMock, return_value=False
        ), patch.object(PythonSandbox, "run", side_effect=AssertionError):
            with self.assertRaisesRegex(RuntimeError, "macOS sandbox"):
                run(Path(folder), limit=1)
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_script_requires_feedback_on_the_injected_date_fault(self):
        provider = ScriptedPlan(faulty=True)
        self.assertEqual(provider.structured("", {}, {}), {"code": WRONG_DATE})
        attempt = dict(number=1, status="result_error", code=WRONG_DATE, feedback="")
        payload = {"previous_attempt": attempt}
        self.assertIsNone(provider.structured("", payload, {}))
        attempt["feedback"] = "Check date alignment"
        self.assertEqual(provider.structured("", payload, {}), {"code": REFERENCE})
        attempt["number"] = 2
        self.assertIsNone(provider.structured("", payload, {}))

    def test_oracle_preserves_counts_and_tolerates_roundoff_only(self):
        oracle = dict(paired_days=2, high_mean_hours=7.5)
        self.assertEqual(differences(dict(oracle, high_mean_hours=7.5 + 1e-13), oracle), [])
        self.assertEqual(differences(dict(oracle, paired_days=2.0), oracle), ["paired_days"])
        self.assertEqual(differences(dict(oracle, high_mean_hours=7.5001), oracle), ["high_mean_hours"])

    @unittest.skipUnless(PythonSandbox().available, "requires the local macOS sandbox")
    def test_live_reference_fault_and_preset_repair(self):
        with TemporaryDirectory() as folder:
            summary = run(Path(folder), limit=2)
            rows = [json.loads(line) for line in (Path(folder) / "cases.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertEqual(summary["counts"]["original"]["equivalent_accepted"], 2)
        self.assertEqual(summary["counts"]["delayed_gaps"]["preset_repairs_verified"], 2)
        self.assertEqual(sum(v["successful_executions"] for v in summary["counts"].values()), 10)
        for row in rows:
            self.assertTrue(row["first_matches_fault_oracle"])
            self.assertTrue(row["reference"]["final_correct"])
            bad = row["faulty"]
            self.assertTrue(bad["final_correct"])
            if row["variant"] == "original":
                self.assertFalse(row["changed"])
                self.assertEqual(bad["attempts"], ["verified"])
            else:
                self.assertTrue(row["changed"])
                self.assertEqual(bad["attempts"], ["result_error", "verified"])
                self.assertEqual(bad["feedback_received"], bad["feedback_sent"])
                self.assertIn("date alignment", bad["feedback_received"])
                self.assertEqual([e["program"] for e in bad["executions"]], ["wrong_date", "reference"])
                self.assertEqual(bad["released"], row["reference"]["released"])
