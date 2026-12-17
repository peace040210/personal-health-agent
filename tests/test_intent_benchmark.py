import unittest
from collections import Counter
from datetime import date
from hashlib import sha256

from experiments.intent_experiment.bench_data import (
    LOCAL, ROOT, build, check_sources, local_cases, rows, skeleton,
)
from experiments.intent_experiment.bench_report import (
    diagnose, expected_window, hit, paired, score, slots, validate,
)
from experiments.intent_experiment.bench_run import AS_OF, HISTORY, predict
from health_agent.domain import BusinessIntent
from health_agent.router import Router


class BenchmarkTest(unittest.TestCase):
    def test_challenge_balanced_and_independent(self):
        cases = list(local_cases())
        self.assertEqual(Counter(x["expected"] for x in cases), {k: 40 for k in BusinessIntent})
        self.assertEqual(len({x["id"] for x in cases}), len(cases))
        self.assertEqual(len({x["text"] for x in cases}), len(cases))
        self.assertEqual(sum(x["history"] != "none" for x in cases), 150)
        self.assertTrue(all(x["history"] in {"none", *HISTORY} for x in cases))
        blocked = {skeleton(x["text"]) for path in (
            *ROOT.glob("data/*_rows.jsonl"), *ROOT.glob("cloud_data/*.jsonl")
        ) for x in rows(path)}
        self.assertFalse(blocked.intersection(skeleton(x["text"]) for x in cases))

    def test_only_one_turn_is_scored(self):
        router = Router(evidence=True, coaching=True, local_knowledge=True)
        self.assertEqual(predict(router, "确认设置", "goal")["operation"], "confirm_goal")
        self.assertEqual(predict(router, "确认设置")["operation"], "no_pending_goal")
        self.assertEqual(predict(router, "那最高的是哪天？", "steps")["metrics"], ["steps"])
        self.assertEqual(predict(router, "那最高的是哪天？", "sleep")["metrics"], ["sleep_hours"])
        self.assertEqual(predict(router, "那最高的是哪天？")["metrics"], [])

    def test_displayed_accuracy_cannot_hide_a_window_error(self):
        row = dict(source="LifeAgentBench", expected="analyze", family="average",
                   text="从2022-05-31起一周的步数均值是多少？", metric="steps", operation="mean")
        self.assertEqual(expected_window(row), [["2022-05-31", "2022-06-06"]])
        row["rules"] = dict(predicted="analyze", metrics=["steps"], operation="mean",
                            windows=[["2022-05-31", "2022-05-31"]], status="active")
        self.assertTrue(hit(row, "rules"))
        self.assertEqual(slots([row], "rules")["complete"], 0)
        yesterday = dict(source="PHIA", text="昨天我的浅睡时长是多少？")
        self.assertEqual(AS_OF, date(2024, 12, 15))
        self.assertEqual(expected_window(yesterday), [["2024-12-14", "2024-12-14"]])

    def test_scorer_uses_all_ten_classes_and_paired_changes(self):
        cases = []
        for intent in BusinessIntent:
            correct = dict(predicted=intent, proposal=False, retrieval=0, invalid=0, model_choices=[])
            cases.append(dict(expected=intent, family=intent, lora=correct, base=correct))
        self.assertEqual(score(cases, "base")["macro_f1"], 1)
        cases[0]["lora"] = dict(cases[0]["lora"], predicted="unknown")
        self.assertEqual(score(cases, "lora")["correct"], 9)
        self.assertEqual(score(cases, "lora")["confusion"]["query"]["unknown"], 1)
        self.assertAlmostEqual(score(cases, "lora")["macro_f1"], (8 + 2 / 3) / 10)
        self.assertEqual(paired(cases, "base", "lora"), {"fixed": 0, "lost": 1, "changed": 1})
        self.assertEqual(diagnose(cases[0]), "no_call")

    def test_mismatched_predictions_rejected(self):
        cases = [{"id": "one", "expected": "plan"}]
        pred = {"id": "one", "predicted": "knowledge", "sha256": "frozen"}
        validate(cases, [pred], "frozen")
        for bad in ([], [dict(pred, id="two")], [dict(pred, sha256="other")], [dict(pred, predicted="records")]):
            with self.assertRaises(ValueError):
                validate(cases, bad, "frozen")

    @unittest.skipUnless((LOCAL / "cases.jsonl").exists(), "requires local licensed evaluation data")
    def test_pinned_public_data_reproduces_the_frozen_inputs(self):
        check_sources()
        cases, _ = build()
        path = LOCAL / "cases.jsonl"
        self.assertEqual(rows(path), cases)
        self.assertEqual(len(cases), 1031)
        self.assertEqual(sha256(path.read_bytes()).hexdigest(),
                         "1fe5ecf6db8f3eba9d569e25fb54ee80309b265dacb3d9e873bf7a23491fe056")
        self.assertTrue(all(len(r["text"]) > 0 for r in cases))
        self.assertEqual(sum(r["source"] == "Qibu" for r in cases), 400)
