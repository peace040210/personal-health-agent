import json
import unittest
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from health_agent.coaching import CoachingLoop
from health_agent.domain import Metric
from health_agent.evidence import EvidenceResearch, EvidenceScope
from health_agent.evidence_sources import EvidenceDocument
from health_agent.orchestrator import Orchestrator
from health_agent.skill_evolution import evaluate_de, evaluate_golden, evaluation_summary, evolve_de
from health_agent.skills import SkillRegistry
from health_agent.store import Store


class Proposer:
    def __init__(self, *proposals):
        self.payloads = []
        self.proposals = proposals

    def structured(self, system, payload, schema, *, max_tokens):
        self.payloads.append(payload)
        return {"candidates": list(self.proposals)}


def candidate(order):
    return {"joint_search_order": order, "guidance": "按选定策略匹配步数与睡眠。",
            "rationale": "比较遗漏的时序证据和已有的精确命中。"}


class SkillTest(unittest.TestCase):
    def test_only_metadata_is_available_to_the_planner_and_other_roles_stay_lazy(self):
        class Planner:
            def structured(self, system, payload, schema):
                self.payload = payload
                return None

        planner = Planner()
        with TemporaryDirectory() as folder, closing(Store(":memory:")) as store:
            # An empty body in an unused role is harmless until that role is activated.
            de = Path(folder) / "v2" / "domain-expert"
            de.mkdir(parents=True)
            (de / "SKILL.md").write_text("---\nname: domain-expert\ndescription: Test catalog\n---\n", encoding="utf-8")
            registry = SkillRegistry(Path(folder), {"DE": "v2"})
            turn = Orchestrator(store, workflow_model=planner, skills=registry).run(
                "过去七天我走了多少步？", "skills", date(2026, 11, 23))
            with self.assertRaisesRegex(ValueError, "正文为空"):
                registry.start().activate("DE")
        self.assertEqual([(item["role"], item["version"]) for item in planner.payload["skill_catalog"]],
                         [("DS", "v1"), ("DE", "v2"), ("HC", "v1")])
        self.assertTrue(all(set(item) == {"role", "name", "description", "version"}
                            for item in planner.payload["skill_catalog"]))
        self.assertEqual([item.role for item in turn.skill_events if item.stage == "activate"], ["DS"])
        self.assertFalse([item for item in turn.skill_events if item.stage == "reference"])

    def test_examination_and_coaching_read_own_references_only_when_needed(self):
        class Sources:
            web_key = ""

            def __init__(self, matches):
                self.matches = matches

            def medlineplus(self, query):
                return self.matches

            def pubmed(self, query):
                return ()

        class Model:
            def structured(self, system, payload, schema):
                if "options" in payload:
                    return {"id": payload["options"][0]["name"]}
                if "sources" in payload:
                    self.examination = system
                    return {"quotes": [{"id": 0, "quote": "invented content"}]}
                self.coach_prompt = system
                self.coach_payload = payload
                return {"choice": 0}

        model = Model()
        session = SkillRegistry().start()
        de = session.activate("DE")
        scope = EvidenceScope.from_question(Metric.SLEEP, "睡眠时长是什么意思")
        self.assertFalse(EvidenceResearch(Sources(()), model).run(scope, skill=de).findings)
        self.assertFalse([item for item in session.events if item.stage == "reference"])
        doc = EvidenceDocument("MedlinePlus.gov", "Sleep duration", "https://example.invalid/sleep",
                               "Sleep duration measures the amount of time spent asleep.")
        findings = EvidenceResearch(Sources((doc,)), model).run(scope, skill=de).findings
        self.assertEqual(findings[0].quote, doc.text)
        self.assertIn("实际测量的是每日步数", model.examination)
        hc = session.activate("HC")
        draft = CoachingLoop(model).draft("加班没时间，我想多走点", Metric.STEPS, None, "一个已核对的统计",
                                          skill=hc, domain_context={"external_findings": [doc.title]})
        self.assertEqual(draft.action, "propose")
        self.assertIn("门槛最低", model.coach_prompt)
        self.assertEqual(model.coach_payload["personal_observation"], "一个已核对的统计")
        self.assertEqual(model.coach_payload["external_evidence_context"]["external_findings"], [doc.title])
        self.assertEqual([item.resource for item in session.events if item.stage == "reference"],
                         ["references/source-fit.md", "references/adjustment.md"])
        with self.assertRaises(ValueError):
            hc.reference("../private.md")


class EvolutionTest(unittest.TestCase):
    def test_new_run_inherits_the_last_released_version(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            first = evolve_de(Proposer(candidate("retry-without-timing")), SkillRegistry(), root, generations=1)
            self.assertEqual(first["status"], "released")
            self.assertEqual(first["parent_version"], "v1")
            self.assertIsNone(first["head_before"])
            self.assertEqual(first["generation_index"], 1)

            version = first["released_version"]
            head_path = root / "HEAD.json"
            original_head = head_path.read_bytes()
            head = json.loads(original_head)
            self.assertEqual(head["current"], version)
            self.assertEqual(head["generation"], 1)
            self.assertEqual(len(head["history"]), 1)
            self.assertEqual(head["history"][0]["version"], version)
            self.assertEqual(head["history"][0]["parent"], "v1")

            proposer = Proposer(candidate("metrics-first"))
            second = evolve_de(proposer, SkillRegistry(), root, generations=1)
            self.assertEqual(second["status"], "no_improvement")
            self.assertEqual(second["parent_version"], version)
            self.assertEqual(second["head_before"], version)
            self.assertEqual(second["generation_index"], 2)
            self.assertEqual(second["baseline"], first["final"])
            self.assertEqual(proposer.payloads[0]["parent_version"], version)
            self.assertEqual(head_path.read_bytes(), original_head)

    def test_explicit_v1_parent_is_used_and_holdout_rejection_keeps_head(self):
        def reject_candidate_holdout(registry, split):
            results = evaluate_de(registry, split)
            if split == "test" and registry.start().activate("DE").metadata.version != "v1":
                return tuple(replace(result, guard_passed=False) for result in results)
            return results

        with TemporaryDirectory() as folder:
            root = Path(folder)
            first = evolve_de(Proposer(candidate("retry-without-timing")), SkillRegistry(), root, generations=1)
            self.assertEqual(first["status"], "released")
            head_path = root / "HEAD.json"
            original_head = head_path.read_bytes()
            experience_root = root / "experience"
            original_experience = {path.name: path.read_bytes() for path in experience_root.glob("de-*.json")}

            proposer = Proposer(candidate("retry-without-timing"))
            with patch("health_agent.skill_evolution.evaluate_de", side_effect=reject_candidate_holdout):
                second = evolve_de(proposer, SkillRegistry(), root, generations=1, parent="v1")

            self.assertEqual(second["status"], "holdout_rejected")
            self.assertEqual(second["parent_version"], "v1")
            self.assertEqual(second["head_before"], first["released_version"])
            self.assertEqual(proposer.payloads[0]["parent_version"], "v1")
            self.assertIsNone(second["released_version"])
            self.assertEqual(head_path.read_bytes(), original_head)
            self.assertEqual({path.name: path.read_bytes() for path in experience_root.glob("de-*.json")},
                             original_experience)

    def test_golden_replay_uses_only_confirmed_cases(self):
        registry = SkillRegistry()
        confirmed = evaluate_golden(registry)
        self.assertEqual(len(confirmed), 12)
        self.assertEqual(len({row.case for row in confirmed}), 12)
        self.assertTrue(all(row.question and not row.case.startswith("golden-human-") for row in confirmed))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            report = evolve_de(Proposer(candidate("retry-without-timing")), registry, root, generations=1)
            self.assertEqual(report["status"], "released")
            golden = report["golden"]
            baseline_path = root / "golden_baseline.json"
            original_baseline = baseline_path.read_bytes()
            baseline = json.loads(original_baseline)
            self.assertEqual(baseline["schema_version"], 1)
            self.assertEqual(baseline["version"], "v1")
            self.assertRegex(baseline["cases_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(baseline["passed"], {row.case: row.passed for row in confirmed})
            self.assertEqual(golden["baseline"], {
                "version": "v1", "passed": sum(row.passed for row in confirmed), "total": len(confirmed),
            })
            self.assertEqual(golden["parent"], evaluation_summary(confirmed))
            self.assertEqual(golden["candidate"]["total"], 12)
            self.assertEqual(golden["regressions"], [])
            self.assertEqual(golden["guard_failures"], 0)
            self.assertTrue(report["golden_zero_regressions"])
            self.assertTrue((Path(report["run_path"]) / "golden.json").is_file())

            later = evolve_de(Proposer(), registry, root, generations=1)
            self.assertEqual(later["parent_version"], report["released_version"])
            self.assertEqual(later["golden"]["baseline"], golden["baseline"])
            self.assertEqual(later["golden"]["parent"], golden["candidate"])
            self.assertEqual(baseline_path.read_bytes(), original_baseline)

    def test_golden_regression_against_selected_parent_blocks_release_and_keeps_head(self):
        registry = SkillRegistry()
        case = {
            "id": "golden-parent-broader-only", "family": "broader-only", "confirmed": True,
            "question": "有没有研究比较当天步数和当晚总睡眠时长", "expect": "direct", "joint": True,
            "responses": {"broader": ["Same-night total sleep time and step counts",
                                      "Daily step counts were paired with same-night total sleep time."]},
        }

        with TemporaryDirectory() as folder:
            root = Path(folder)
            first = evolve_de(Proposer(candidate("retry-without-timing")), registry, root, generations=1)
            self.assertEqual(first["status"], "released")
            head_path = root / "HEAD.json"
            baseline_path = root / "golden_baseline.json"
            original_head = head_path.read_bytes()
            # Simulate upgrading a previously released output directory with no golden snapshot yet.
            baseline_path.unlink()
            golden_path = root / "cases.json"
            golden_path.write_text(json.dumps({"schema_version": 1, "cases": [case]}), encoding="utf-8")

            report = evolve_de(Proposer(candidate("retry-without-timing")), registry, root, generations=1,
                               parent="v1", golden_path=golden_path)

            self.assertEqual(report["rounds"][0]["candidates"][0]["status"], "selected")
            self.assertEqual(report["holdout_regressions"], [])
            self.assertEqual(report["final"]["test"]["guard_failures"], 0)
            golden = report["golden"]
            self.assertEqual(golden["baseline"]["version"], first["released_version"])
            self.assertEqual(golden["baseline"]["passed"], 0)
            self.assertEqual(golden["parent"]["passed"], 1)
            self.assertEqual(golden["candidate"]["passed"], 0)
            self.assertEqual(golden["regressions"], [case["id"]])
            self.assertEqual(golden["guard_failures"], 0)
            self.assertFalse(report["golden_zero_regressions"])
            self.assertEqual(report["status"], "golden_rejected")
            self.assertIsNone(report["released_version"])
            self.assertFalse((root / report["probed_version"]).exists())
            self.assertEqual(head_path.read_bytes(), original_head)
            baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
            self.assertEqual(baseline["passed"], {case["id"]: False})

    def test_changed_golden_cases_cannot_replace_the_frozen_baseline(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            golden_path = root / "cases.json"
            dataset = {"cases": [{
                "id": "golden-empty", "family": "empty", "confirmed": True,
                "question": "每天步数和当晚睡眠时长有什么关系？", "expect": "insufficient",
                "joint": True, "responses": {},
            }]}
            golden_path.write_text(json.dumps(dataset), encoding="utf-8")
            evolve_de(Proposer(), SkillRegistry(), root, generations=1, golden_path=golden_path)
            baseline = root / "golden_baseline.json"
            before = baseline.read_bytes()
            dataset["cases"][0]["expect"] = "direct"
            golden_path.write_text(json.dumps(dataset), encoding="utf-8")
            proposer = Proposer(candidate("retry-without-timing"))
            with self.assertRaisesRegex(ValueError, "与冻结基准不匹配"):
                evolve_de(proposer, SkillRegistry(), root, generations=1, golden_path=golden_path)
            self.assertEqual(proposer.payloads, [])
            self.assertEqual(baseline.read_bytes(), before)
            self.assertFalse((root / "HEAD.json").exists())

    def test_evaluation_gates_candidate_and_reuses_persisted_experience(self):
        registry = SkillRegistry()
        proposer = Proposer(candidate("metrics-first"), candidate("retry-without-timing"))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            experience_root = root / "experience"
            experience_root.mkdir()
            unverified = experience_root / "de-unverified.json"
            unverified.write_text(json.dumps([{
                "from_version": "v1", "version": "unverified-release",
                "what_changed": "UNVERIFIED_EXPERIENCE", "recovered_families": ["duration-index-gap"],
                "val_after": {"cases": ["PRIVATE_VALIDATION_CASE"]},
            }]), encoding="utf-8")
            report = evolve_de(proposer, registry, root, generations=1)
            version = report["released_version"]
            self.assertEqual(report["status"], "released")
            self.assertEqual(report["rounds"][0]["candidates"][0]["status"], "rejected")
            self.assertEqual(report["rounds"][0]["candidates"][0]["val_regressions"], 5)
            self.assertEqual(report["baseline"]["test"]["passed"], 10)
            self.assertEqual(report["final"]["test"]["passed"], 15)
            self.assertEqual(report["final"]["test"]["guard_failures"], 0)
            self.assertEqual(proposer.payloads[0]["experience"], [])
            payload = json.dumps(proposer.payloads, ensure_ascii=False)
            for hidden in ("n3-only-in-abstract", "duration-following-night", "白天步数和同一晚深度睡眠"):
                self.assertNotIn(hidden, payload)
            pinned = SkillRegistry(root, {"DE": version})
            self.assertEqual(evaluation_summary(evaluate_de(pinned, "test"))["passed"], 15)
            self.assertEqual([item.version for item in pinned.metadata], ["v1", version, "v1"])
            self.assertEqual(registry.start().activate("DE").evidence_policy().joint_search_order, "legacy")
            inherited = Proposer(candidate("metrics-first"))
            followup = evolve_de(inherited, pinned, root, generations=1)
            self.assertEqual(followup["status"], "no_improvement")
            self.assertEqual(inherited.payloads[0]["experience"], [])
            self.assertEqual(followup["rounds"][0]["matched_experience_ids"], [])
            self.assertIsNone(followup["released_version"])

            revisit = Proposer(candidate("metrics-first"))
            replay = evolve_de(revisit, registry, root, generations=1, parent="v1")
            matched = revisit.payloads[0]["experience"]
            self.assertEqual({entry["failure_signature"]["family"] for entry in matched},
                             {"duration-index-gap", "n3-timing-language"})
            saved = json.loads((experience_root / f"{report['run']}.json").read_text(encoding="utf-8"))
            self.assertEqual({entry["version"] for entry in saved}, {version})
            self.assertEqual({entry["id"] for entry in matched}, set(report["saved_experience_ids"]))
            self.assertEqual(sum(len(entry["recovered_cases"]) for entry in saved), 10)
            self.assertEqual(replay["used_prior_lessons"], 2)
            self.assertEqual(replay["rounds"][0]["matched_experience_ids"], [entry["id"] for entry in matched])
            proposal_context = json.dumps(revisit.payloads, ensure_ascii=False)
            for secret in ("UNVERIFIED_EXPERIENCE", "PRIVATE_VALIDATION_CASE", "val_after", "holdout_regressions",
                           "n3-only-in-abstract", "duration-following-night", "golden-"):
                self.assertNotIn(secret, proposal_context)

    def test_disabling_experience_skips_existing_store_on_a_successful_release(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            experience_root = root / "experience"
            experience_root.mkdir()
            existing = experience_root / "de-existing.json"
            existing.write_text("existing experiment data", encoding="utf-8")
            open_path = Path.open

            def require_no_experience_access(path, *args, **kwargs):
                self.assertFalse(path.is_relative_to(experience_root), f"Unexpected experience access: {path}")
                return open_path(path, *args, **kwargs)

            proposer = Proposer(candidate("retry-without-timing"))
            with patch.object(Path, "open", require_no_experience_access):
                report = evolve_de(proposer, SkillRegistry(), root, generations=1, use_experience=False)

            self.assertEqual(report["status"], "released")
            self.assertFalse(report["experience_enabled"])
            self.assertEqual(report["saved_experience_ids"], [])
            self.assertEqual(proposer.payloads[0]["experience"], [])
            self.assertEqual(report["rounds"][0]["matched_experience_ids"], [])
            self.assertEqual(list(experience_root.iterdir()), [existing])
            self.assertEqual(existing.read_text(encoding="utf-8"), "existing experiment data")

    def test_invalid_mutation_creates_no_release(self):
        proposer = Proposer(candidate("retry-without-timing") | {"tools": ["shell"]})
        with TemporaryDirectory() as folder:
            root = Path(folder)
            report = evolve_de(proposer, SkillRegistry(), root, generations=1)
            self.assertEqual(report["status"], "no_valid_proposals")
            self.assertEqual({path.name for path in root.iterdir() if path.is_dir()}, {"runs"})
            self.assertFalse((root / "HEAD.json").exists())
            self.assertTrue((root / "golden_baseline.json").is_file())
            self.assertIsNone(report["golden"]["candidate"])
            self.assertIsNone(report["golden"]["guard_failures"])
            self.assertIsNone(report["golden_zero_regressions"])
            self.assertEqual(report["rounds"][0]["candidates"][0]["status"], "invalid")
