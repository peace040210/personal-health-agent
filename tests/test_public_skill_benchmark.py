import unittest
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.skill_benchmark.__main__ import BASE, freeze, generate, paired, score, span_f1
from experiments.skill_benchmark.retrieval import DIRECT, ArticleIndex, Quote, excerpt, policy_plan, replay
from experiments.skill_benchmark.source import Example, Prompt, validate_splits, verified_span
from health_agent.skills import SkillRegistry


class PublicSkillTest(unittest.TestCase):
    def test_split_integrity(self):
        validate_splits({"train": {"1"}, "validation": {"2"}, "test": {"3"}})
        with self.assertRaises(ValueError):
            validate_splits({"train": {"1"}, "validation": {"2"}, "test": {"1", "3"}})

    def test_verified_exact_offsets_only(self):
        row = {"Valid Label": "True", "Valid Reasoning": "True",
               "Evidence Start": 2, "Evidence End": 4, "Annotations": "abc"}
        for stop in (4, 5):
            self.assertEqual(verified_span("x abc!", {**row, "Evidence End": stop}), (2, 5))
        for change in ({"Evidence Start": -1}, {"Valid Reasoning": "False"},
                       {"Valid Label": "False"}, {"Annotations": "def"}):
            self.assertIsNone(verified_span("x abc!", {**row, **change}))

    def test_verified_but_irrelevant_and_tampering(self):
        source = "One example only. A second example matters."
        gold = (18, len(source))
        example = Example(Prompt("1", "3", "a", "b", "example"), (gold,))
        unrelated = Quote("3", 0, source[:17])
        correct = Quote("3", 18, source[18:])
        miss = score(example, source, [unrelated], [1])
        self.assertTrue(miss["verified"])
        self.assertEqual(miss["rank"], 0)
        self.assertEqual(score(example, source, [unrelated, correct], [2])["rank"], 2)
        for bad in (Quote("3", 18, "invented words"), Quote("4", 18, correct.text)):
            row = score(example, source, [bad], [1])
            self.assertFalse(row["verified"])
            self.assertFalse(row["rank"])
        self.assertEqual(span_f1((1, 7), (4, 10)), .5)

    def test_policy_materialization_and_failure_signatures(self):
        registry = SkillRegistry()
        self.assertEqual(policy_plan(registry), ("legacy", ("strict", "broader")))
        with TemporaryDirectory() as folder:
            self.assertFalse(generate(registry, {"a": {"rank": 1, "trace": [0, 2]}}, Path(folder)))
            candidates = generate(registry, {"b": {"rank": 0, "trace": [0, 2]}}, Path(folder))
            self.assertEqual(dict(policy_plan(c) for c in candidates.values()), {
                "metrics-first": ("metrics", "broader"), "retry-without-timing": ("strict", "metrics")})

    def test_budget_deduplicates_same_source_location(self):
        x, y, z, w = [Quote("a", i, s) for i, s in enumerate("test")]
        self.assertEqual(replay({"s": [x, y], "b": [x, z, w]}, ("s", "b")), ([x, y, z], [2, 3]))
        self.assertEqual(replay({"s": [x, y, z]}, ("s", "b")), ([x, y, z], [3]))

    def test_blind_search_and_quote_budget(self):
        text = ("  The morning walk group and control group reported steps.\n"
                "The morning walk group recorded many more steps than before.")
        p = Prompt("1", "paper", "walk", "control", "steps")
        with closing(ArticleIndex(p.article, text)) as index:
            pools = index.retrieve(p, {"strict", "metrics", "broader", DIRECT})
            self.assertEqual(len(pools["strict"]), 1)
            self.assertEqual(len(pools["metrics"]), 2)
            self.assertTrue(all(q.verified(p.article, text) for quotes in pools.values() for q in quotes))
            with self.assertRaises(ValueError):
                index.retrieve(Prompt("1", "other", "walk", "control", "steps"), {DIRECT})
        long = ("word " * 40) + "steps"
        piece = excerpt("paper", 0, long, {"steps"})
        self.assertTrue(piece.verified("paper", long))
        self.assertIn("steps", piece.text)

    def test_even_one_validation_regression_prevents_promotion(self):
        train = {"scores": {BASE: Counter(hit3=1), "candidate": Counter(hit3=20)}}
        validation = {"scores": train["scores"], "vs_legacy": {"candidate": {"lost": 1}}}
        decision = freeze(train, validation, {"candidate": True})
        self.assertEqual((decision["selected"], decision["diagnostic"]), (BASE, "candidate"))
        validation["vs_legacy"]["candidate"]["lost"] = 0
        self.assertEqual(freeze(train, validation, {"candidate": True})["selected"], "candidate")
        self.assertEqual(freeze(train, validation, {"candidate": False})["selected"], BASE)

    def test_paired_counts_require_alignment(self):
        a = {"p": {"article": "1", "rank": 1}, "q": {"article": "1", "rank": 0}}
        b = {"p": a["q"], "q": a["p"]}
        self.assertEqual(paired(a, b), dict(fixed=1, lost=1, delta=0))
        with self.assertRaises(ValueError):
            paired(a, {"p": a["p"]})
