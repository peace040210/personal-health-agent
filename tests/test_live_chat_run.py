"""Offline tests for the live chat experiment, with no benchmark questions or credentials."""
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from experiments.live_chat_benchmark.run import (
    LIMITS, ROOT, Meter, Replay, cases_for, correction, encode, run, save, sha, summarize,
)


class Dummy:
    MODEL = "offline-test"

    def __init__(self, fail_first=False):
        self.fail_first = fail_first
        self.last_usage = {"prompt_tokens": 123, "completion_tokens": 45, "unused": "never-save"}
        self.private = "must-not-serialize"
        self.count = 0

    def structured(self, system, payload, schema, *, max_tokens):
        self.count += 1
        if "failed_pattern" in payload:
            if self.fail_first and self.count == 1:
                return None
            return dict(name="睡眠极值", diagnosis="睡眠阶段识别有误", instructions="按原文指定睡眠阶段查找极值",
                        metric="M", pattern=payload["failed_pattern"], operation="argmax",
                        windows=["P:R"], predicate="", cue="哪天我的[M]时长最长")
        return {"name": "演示"}


class LiveChatRunTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.model = Dummy()
        self.meter = Meter(self.model, self.folder)
        self.request = ("private-prompt", {"private": "private-value"}, {"properties": {"name": {}}})

    def test_preflight_enforces_call_input_output_and_phase_limits(self):
        with self.assertRaises(AssertionError):
            self.meter.structured(*self.request)
        self.meter.phase = "automatic"
        self.assertIsNone(self.meter.structured(*self.request, max_tokens=LIMITS["completion_tokens"] + 1))
        self.assertIsNone(self.meter.structured("x" * LIMITS["prompt_tokens"], *self.request[1:]))
        for _ in range(LIMITS["requests"]):
            self.assertIsNotNone(self.meter.structured(*self.request))
        self.assertIsNone(self.meter.structured(*self.request))
        self.assertEqual(self.model.count, LIMITS["requests"])
        self.assertEqual(self.meter.totals["completion_tokens"], LIMITS["requests"] * 45)

    def test_missing_usage_blocks_all_further_traffic(self):
        self.meter.phase = "feedback"
        self.model.last_usage = {}
        self.meter.structured(*self.request)
        self.assertTrue(self.meter.missing_usage)
        self.assertIsNone(self.meter.structured(*self.request))
        self.assertEqual(self.model.count, 1)

    def test_replay_is_bound_to_request_without_persisting_any_client_or_input(self):
        self.meter.phase = "feedback"
        expected = self.meter.structured(*self.request)
        artifact = (self.folder / "programs.json").read_text(encoding="utf-8")
        for marker in ("never-save", "must-not-serialize", "private-prompt", "private-value"):
            self.assertNotIn(marker, artifact)
        replay = Meter(Replay(self.folder), self.folder)
        replay.phase = "feedback"
        with self.assertRaises(AssertionError):
            replay.structured("changed", *self.request[1:])
        self.assertEqual(replay.structured(*self.request), expected)
        self.assertEqual(replay.report()["network_requests"], 0)
        with self.assertRaises(AssertionError):
            replay.structured(*self.request)

    def test_input_integrity_and_answer_blind_rephrase(self):
        case = dict(split="discovery", id="a", metric="awake_minutes", start="2024-03-03",
                    end="2024-03-09", operation="count_if", threshold=23.7, unit="分钟", relation="lt",
                    expected=7777)
        text = correction(case)
        self.assertNotIn("7777", text)
        self.assertIn("低于23.7分钟", text)
        data = encode(case) + b"\n"
        path = self.folder / "discovery.jsonl"
        path.write_bytes(data)
        save(self.folder / "manifest.json", {"splits": {"discovery": {"count": 1, "sha256": sha(data)}}})
        self.assertEqual(cases_for(self.folder, "discovery"), [case])
        path.write_bytes(data + b" ")
        with self.assertRaises(ValueError):
            cases_for(self.folder, "discovery")

    def test_unchanged_accuracy_can_still_include_regressions(self):
        def item(passed, source):
            return {"score": {"passed": passed}, "source": source}

        pairs = [dict(operation="sum", selection="single", before=item(a, "rules"), after=item(b, source))
                 for a, b, source in ((True, False, "deepseek_skill"), (False, True, "deepseek_skill"),
                                      (True, True, "rules"))]
        result = summarize(pairs)
        self.assertEqual((result["before"], result["after"], result["fixed"], result["regressed"]), (2, 2, 1, 1))
        self.assertEqual(result["operation"]["sum"]["deepseek_skill"], 2)
        self.assertEqual(result["selection"]["single"]["skill_passed"], 1)

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "requires web extras")
    def test_actual_browser_lifecycle_and_replay_with_only_three_fixtures(self):
        manifest = {"calendar_sha256": sha((ROOT / "examples/google_pha/summary.csv").read_bytes()), "splits": {}}
        for split, day in (("discovery", 1), ("validation", 10), ("test", 20)):
            case = dict(id=split, split=split, selection="single", operation="argmax", metric="deep_sleep_hours",
                        start=f"2024-05-{day:02d}", end=f"2024-05-{day + 6:02d}",
                        question=f"从2024年5月{day}日开始的7天里，哪天我的深睡时长最长？具体数值是多少？")
            data = encode(case) + b"\n"
            (self.folder / f"{split}.jsonl").write_bytes(data)
            manifest["splits"][split] = {"count": 1, "sha256": sha(data)}
        save(self.folder / "manifest.json", manifest)
        original = self.folder / "original"
        with contextlib.redirect_stdout(io.StringIO()):
            first = run(self.folder, original, self.model)
            second = run(self.folder, self.folder / "replayed", Replay(original))
        self.assertEqual(second["meter"]["network_requests"], 0)
        self.assertEqual(first["freeze_sha256"], second["freeze_sha256"])
        self.assertEqual(first["test"], second["test"])
        self.assertEqual(first["test"]["after"], 1)
        self.assertEqual(first["meter"]["network_requests"], self.model.count)
        self.assertEqual(first["active_skills"], len(json.loads((original / "freeze.json").read_text())["skills"]))
        if not first["discovery"]["passed"]:
            self.assertEqual(first["test"]["fixed"], 1)
            self.assertEqual(first["test"]["deepseek_skill"], 1)
            self.assertEqual(first["active_skills"], 1)
            self.assertEqual(first["feedback_submitted"], 0)
            with contextlib.redirect_stdout(io.StringIO()):
                fallback = run(self.folder, self.folder / "feedback", Dummy(fail_first=True))
            self.assertEqual(fallback["feedback_submitted"], 1)
            self.assertEqual(fallback["feedback_requests"], 1)
            self.assertEqual(fallback["test"]["deepseek_skill"], 1)


if __name__ == "__main__":
    unittest.main()
