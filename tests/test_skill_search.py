import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from health_agent.skill_evolution import evolve_de
from health_agent.skill_policy import EvidenceSkillPolicy, Item
from health_agent.skill_search import Node, Score, Trial, apply_edit, evaluate, frontier, paired, retrieve
from health_agent.skills import SkillRegistry


def trials(split, position=3):
    # Same decisions and features, but disjoint question and article identifiers.
    options = tuple(Item(str(i), (0, 0, 0, 0, int(i == 3), 0)) for i in range(4))
    pools = {"strict": options, "metrics": (), "broader": ()}
    return [Trial(f"{split}-{i}", f"{split}-{i // 2}", pools, frozenset({str(position)})) for i in range(10)]


class SkillSearchTests(unittest.TestCase):
    def test_proposals_are_bounded_and_no_gold_reaches_retrieval(self):
        base = EvidenceSkillPolicy()
        row = trials("train")[0]
        policy, _ = apply_edit(base, {"field": "estimate", "value": 4, "rationale": "test"})
        self.assertEqual(retrieve(base, row.pools)[0][0].key, "0")
        self.assertEqual(retrieve(policy, row.pools)[0][0].key, "3")
        self.assertEqual(evaluate(policy, trials("dev")).summary(), {"hits": 10, "total": 10, "calls": 10})
        for field, value in (("tools", 1), ("estimate", 13), ("estimate", True), ("on_empty", 2)):
            with self.assertRaises(ValueError):
                apply_edit(base, {"field": field, "value": value, "rationale": "irrelevant"})

    def test_adaptive_retry_uses_only_first_pass_and_deduplicates(self):
        policy = EvidenceSkillPolicy().revise(on_partial="metrics")
        a, b, c = trials("a")[0].pools["strict"][:3]
        pools = {"strict": (), "broader": (b,), "metrics": (a, c)}
        self.assertEqual(retrieve(policy, pools), ([b], 2))
        pools["strict"] = (a,)
        self.assertEqual(retrieve(policy, pools), ([a, c], 2))
        pools["strict"] = (a, b, c)
        self.assertEqual(retrieve(policy, pools), ([a, b, c], 1))

    def test_complementary_parents_survive(self):
        def node(hits, costs):
            value = Score(set(range(hits)), 10, costs, {})
            return Node(str(hits), EvidenceSkillPolicy(), value, value)
        a, b, c = node(7, 20), node(6, 10), node(4, 20)
        self.assertEqual(frontier([a, b, c]), [a, b])

    def test_freeze_before_validation_and_test_only_reports(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            visited = []
            def load(split):
                visited.append(split)
                if split != "train":
                    self.assertTrue(list(d.glob("runs/*/frozen.json")))
                if split == "test":
                    self.assertTrue(list(d.glob("runs/*/decision.json")))
                # Deliberately reverse the test labels. This must not reselect a winner.
                return trials(split, position=2 if split == "test" else 3)

            report = evolve_de(None, SkillRegistry(), d, loader=load)
            self.assertEqual(visited, ["train", "validation", "test"])
            frozen = json.loads((Path(report["run_path"]) / "frozen.json").read_text())
            self.assertEqual(frozen["version"], report["probed_version"])
            self.assertEqual(report["test"]["lost"], 10)
            self.assertEqual(report["validation"]["fixed"], 10)
            self.assertTrue(report["head_advanced"])
            self.assertTrue(report["saved_experience_ids"])
            with self.assertRaisesRegex(ValueError, "公开"):
                evolve_de(None, SkillRegistry(), d)
            previous = (d / "HEAD.json").read_bytes()
            repeat = evolve_de(None, SkillRegistry(), d, loader=load, parent="v1")
            self.assertEqual(repeat["status"], "detached_staged")
            self.assertEqual(repeat["rounds"][0]["candidates"][0]["origin"], "memory")
            self.assertTrue(repeat["used_prior_lessons"])
            self.assertFalse(repeat["saved_experience_ids"])
            self.assertEqual((d / "HEAD.json").read_bytes(), previous)

    def test_noisy_public_validation_blocks_staging(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            def load(split):
                return trials(split, position=2 if split == "validation" else 3)
            report = evolve_de(None, SkillRegistry(), d, loader=load)
            self.assertEqual(report["status"], "validation_rejected")
            self.assertFalse((d / "HEAD.json").exists())
            self.assertFalse((d / "experience").exists())
            self.assertIsNone(report["released_version"])

    def test_overlapping_papers_stop_the_run(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "重复"):
                evolve_de(None, SkillRegistry(), Path(tmp), loader=lambda split: trials("same"))
            self.assertFalse((Path(tmp) / "HEAD.json").exists())

    def test_offline_inheritance_rollback_and_hash(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = evolve_de(None, SkillRegistry(), root)
            self.assertGreaterEqual(len(result["rounds"]), 2)
            self.assertEqual(result["final"]["test"]["passed"], 15)
            version = result["released_version"]
            chosen = SkillRegistry(root, {"DE": "head"}).start().activate("DE")
            self.assertEqual(chosen.metadata.version, version)
            self.assertEqual(chosen.evidence_policy().retry(True), "metrics")
            self.assertEqual(SkillRegistry().start().activate("DE").evidence_policy().retry(True), "broader")
            follow = evolve_de(None, SkillRegistry(), root)
            self.assertEqual(follow["parent_version"], version)
            self.assertFalse(follow["head_advanced"])
            (root / version / "domain-expert/policy.json").write_text('{"joint_search_order":"legacy"}')
            with self.assertRaisesRegex(ValueError, "校验"):
                SkillRegistry(root, {"DE": "head"})

    def test_cluster_bootstrap_and_empty_pools(self):
        empty = Trial("no-doc", "paper", {k: () for k in ("strict", "metrics", "broader")}, frozenset())
        score = evaluate(EvidenceSkillPolicy(), [empty])
        self.assertEqual(score.calls, 2)
        self.assertEqual(score.total, 1)
        self.assertEqual(paired(score, score, [empty])["ci95"], [0.0, 0.0])
        self.assertEqual(sum(score.diagnosis.values()), 1)
