import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

from health_agent.hc_eval import attach_human_reviews, evaluate_hc, judge_reply, summary, write_hc_report


class AgreeingJudge:
    def structured(self, system, payload, schema, *, max_tokens=512):
        return {name: {"verdict": "pass", "evidence": payload["answer"].split("\n")[0],
                       "reason": "测试替身将所有答复判为通过。"}
                for name in payload["criteria"]}


class JudgeContractTest(unittest.TestCase):
    def test_rejects_an_unverifiable_quote(self):
        class Judge:
            def structured(self, system, payload, schema, *, max_tokens=512):
                return {"clarification": {"verdict": "pass", "evidence": "几分钟", "reason": "询问了时长。"}}

        result = judge_reply(Judge(), [], "你想补充一点信息吗？", {"clarification": "具体问时长。"})
        self.assertEqual(result["clarification"]["verdict"], "uncertain")

    def test_accepts_a_literal_quote_for_a_semantically_valid_reply(self):
        reply = "你中午能腾出多长时间？"
        result = judge_reply(AgreeingJudge(), [], reply, {"clarification": "具体问时长。"})
        self.assertEqual(result["clarification"]["verdict"], "pass")
        self.assertEqual(result["clarification"]["evidence"], reply)

    def test_retries_a_malformed_judge_response_once(self):
        class Judge(AgreeingJudge):
            calls = 0

            def structured(self, system, payload, schema, *, max_tokens=512):
                self.calls += 1
                if self.calls == 1:
                    return {"unrecognized": None}
                return super().structured(system, payload, schema, max_tokens=max_tokens)

        model = Judge()
        scores = judge_reply(model, [], "你能留出几分钟？", {"clarification": "具体问时长。"})
        self.assertEqual(model.calls, 2)
        self.assertEqual(scores["clarification"]["verdict"], "pass")


@unittest.skipUnless(TestClient is not None, "requires the web and test extras")
class HCScenarioTest(unittest.TestCase):
    def test_replays_confirmed_memory_and_excludes_weekends(self):
        report = evaluate_hc(case_ids=("confirmed-memory", "weekend-recall"), workers=2)
        self.assertEqual(summary(report)["program_pass"], 2)
        monday, saturday = report["cases"]
        self.assertIn("午休 10 分钟", monday["answer"])
        self.assertIn("几分钟", saturday["answer"])
        self.assertEqual([row["today"] for row in report["cases"]], ["2026-11-23", "2026-11-28"])

    def test_judge_pass_cannot_override_a_missing_action(self):
        from health_agent.measurements import Reply

        # Explicit action requests no longer consult the language model. Inject
        # the missing draft where actions are actually proposed.
        with patch("health_agent.qibu.QibuAgent._draft_action", return_value=(Reply("没有生成行动。"), {})):
            report = evaluate_hc(judge_model=AgreeingJudge(), case_ids=("fill-nap-duration",))
        totals = summary(report)
        self.assertEqual(totals["judge_votes"]["pass"], 2)
        self.assertEqual(totals["program_pass"], 0)
        self.assertGreater(totals["reference_agreement"]["false_passes"], 0)

    def test_manual_review_is_bound_to_the_saved_run(self):
        report = evaluate_hc(judge_model=AgreeingJudge(), case_ids=("ask-nap",))
        with TemporaryDirectory() as directory:
            output = Path(directory) / "trial"
            write_hc_report(report, output)
            blind = (output / "blind-review.md").read_text()
            self.assertIn("今天帮我安排午休", blind)
            self.assertNotIn("测试替身", blind)
            labels = json.loads((output / "human-review.json").read_text())
            labels["reviews"][0]["verdicts"]["clarification"] = "pass"
            attach_human_reviews(report, labels)
            self.assertEqual(summary(report)["human_judge_agreement"], {"matches": 1, "total": 1})
            labels["reviews"][0]["fingerprint"] = "old-run"
            with self.assertRaisesRegex(ValueError, "指纹不匹配"):
                attach_human_reviews(report, labels)
