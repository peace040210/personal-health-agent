"""Exercise a loaded DE policy through EvidenceResearch with offline sources."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from health_agent.domain import Metric
from health_agent.evidence import EvidenceResearch, EvidenceScope
from health_agent.evidence_sources import EvidenceDocument, EvidenceSources, SourceUnavailable
from health_agent.model import WorkflowModel
from health_agent.skills import SkillRegistry


SCOPE = EvidenceScope.from_question(Metric.SLEEP, "查当天步数和当晚总睡眠时长的研究", joint=True)
POLICY = {"joint_search_order": "adaptive", "on_empty": "metrics", "on_partial": "broader",
          "weights": [1, 1, 3, 3, 4, -2]}


def paper(name, text):
    return EvidenceDocument("PubMed", name, f"https://example.invalid/{name}", text)


LONG_QUOTE = " ".join(["participant"] * 26)
BACKGROUND = (
    paper("diary", "A diary recorded daily steps and sleep duration."),
    paper("survey", f"A survey recorded daily steps and sleep duration. {LONG_QUOTE}"),
    paper("watch", "A watch recorded daily steps and sleep duration."),
    paper("estimate", "Daily steps were associated with 12% higher sleep duration between groups."),
)
DIRECT = paper("paired", "Researchers linked daily steps to same-night sleep duration.")


class SkillRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        folder = self.root / "v2" / "domain-expert"
        (folder / "references").mkdir(parents=True)
        base = SkillRegistry().start().activate("DE")
        (folder / "SKILL.md").write_text(
            f"---\nname: domain-expert\ndescription: Offline test\n---\n{base.body}", encoding="utf-8")
        (folder / "references/source-fit.md").write_text(base.reference("source-fit.md"), encoding="utf-8")
        self.policy_file = folder / "policy.json"
        self.sources = Mock(spec=EvidenceSources, web_key="")

    def skill(self, **changes):
        self.policy_file.write_text(json.dumps(POLICY | changes), encoding="utf-8")
        return SkillRegistry(self.root, {"DE": "v2"}).start().activate("DE")

    def test_weighted_fourth_result_enters_top_three_in_same_tier(self):
        self.sources.pubmed.side_effect = [BACKGROUND, (), BACKGROUND, ()]
        research = EvidenceResearch(self.sources)
        baseline = research.run(SCOPE, skill=self.skill(weights=[0] * 6))
        ranked = research.run(SCOPE, skill=self.skill())
        self.assertEqual(baseline.investigations, ranked.investigations)
        self.assertEqual([f.title for f in baseline.findings], ["diary", "survey", "watch"])
        self.assertEqual([f.title for f in ranked.findings], ["estimate", "diary", "survey"])
        self.assertEqual(ranked.findings[0].quote, BACKGROUND[3].text)
        self.assertTrue(all(f.fit == "context" for f in ranked.findings))
        self.assertTrue(any("只能作为背景" in note for note in ranked.limitations))

    def test_direct_evidence_precedes_high_scoring_context_and_stops_search(self):
        unrelated = paper("other", "We observed 20% higher attendance between groups.")
        self.sources.pubmed.return_value = (unrelated, *BACKGROUND, DIRECT)
        report = EvidenceResearch(self.sources).run(SCOPE, skill=self.skill())
        self.sources.pubmed.assert_called_once()
        self.assertEqual([(f.title, f.fit) for f in report.findings],
                         [("paired", "direct"), ("estimate", "context"), ("diary", "context")])
        self.assertTrue(any("不能据此判断" in note for note in report.limitations))

    def test_empty_and_partial_responses_follow_independent_retry_rules(self):
        for first, status in (((), "empty"), (BACKGROUND[:1], "ok")):
            for empty, partial in (("metrics", "broader"), ("broader", "metrics")):
                with self.subTest(status=status, on_empty=empty, on_partial=partial):
                    self.sources.pubmed.side_effect = [first, (DIRECT,)]
                    report = EvidenceResearch(self.sources).run(
                        SCOPE, skill=self.skill(on_empty=empty, on_partial=partial))
                    initial, retry = report.investigations
                    self.assertEqual((initial.round, initial.status, retry.round), (1, status, 2))
                    self.assertIn('"same night"[tiab]', initial.query)
                    self.assertNotIn('"same night"[tiab]', retry.query)
                    route = partial if first else empty
                    self.assertEqual('"step count"[tiab]' in retry.query, route == "metrics")
                    self.assertEqual("walking[tiab]" in retry.query, route == "broader")
                    self.assertEqual(report.findings[0].url, DIRECT.url)

    def test_unavailable_provider_falls_back_without_promoting_guidance_to_direct(self):
        self.sources.pubmed.side_effect = SourceUnavailable("offline")
        self.sources.web_key = "test"
        self.sources.tavily.side_effect = SourceUnavailable("unavailable")
        guidance = EvidenceDocument("MedlinePlus.gov", "Sleep", "https://example.invalid/guide", DIRECT.text)
        self.sources.medlineplus.return_value = (guidance,)
        report = EvidenceResearch(self.sources).run(SCOPE, skill=self.skill(on_partial="metrics"))
        self.assertEqual([(s.round, s.tool, s.status) for s in report.investigations],
                         [(1, "pubmed", "unavailable"), (2, "tavily", "unavailable"), (2, "medlineplus", "ok")])
        finding, = report.findings
        self.assertEqual((finding.fit, finding.source, finding.url, finding.quote),
                         ("context", guidance.source, guidance.url, guidance.text))

    def test_model_only_sees_ranked_sources_and_cannot_substitute_or_extend_quotes(self):
        self.sources.pubmed.side_effect = [BACKGROUND, (BACKGROUND[3],)]
        model = Mock(spec=WorkflowModel)
        exact = "12% higher sleep duration"
        model.structured.return_value = {"quotes": [
            {"id": 0, "quote": exact},
            {"id": 1, "quote": exact},  # Real quote, wrong source.
            {"id": 2, "quote": LONG_QUOTE},  # Exact substring, over the word limit.
        ]}
        report = EvidenceResearch(self.sources, model).run(SCOPE, skill=self.skill())
        model.structured.assert_called_once()
        payload = model.structured.call_args.args[1]
        self.assertNotIn("options", payload)
        self.assertNotIn("question", payload["scope"])
        self.assertEqual([d["title"] for d in payload["sources"]], ["estimate", "diary", "survey"])
        self.assertIn("walking[tiab]", report.investigations[1].query)
        self.assertTrue(report.used_model)
        self.assertEqual([f.quote for f in report.findings],
                         [exact, BACKGROUND[0].text, "A survey recorded daily steps and sleep duration."])
        by_url = {doc.url: doc for doc in BACKGROUND}
        for finding in report.findings:
            source = by_url[finding.url]
            self.assertEqual((finding.title, finding.source), (source.title, source.source))
            self.assertIn(finding.quote, source.text)
            self.assertLessEqual(len(finding.quote.split()), 25)

    def test_invalid_policy_is_rejected_before_any_source_or_model_call(self):
        model = Mock(spec=WorkflowModel)
        research = EvidenceResearch(self.sources, model)
        for change in ({"query": "override"}, {"on_empty": "web"}, {"on_partial": None},
                       {"joint_search_order": "legacy"}, {"weights": [0] * 5},
                       {"weights": [0] * 5 + [True]}, {"weights": [0] * 5 + [13]},
                       {"weights": [-13] + [0] * 5}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                research.run(SCOPE, skill=self.skill(**change))
        self.assertEqual(self.sources.mock_calls, [])
        model.structured.assert_not_called()
