"""Generated PubMed retries, with no network, credentials or live model."""
import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from health_agent import generated_retrieval as gen
from health_agent.domain import Metric
from health_agent.evidence import EvidenceResearch, EvidenceScope, JointTrace, _searches
from health_agent.evidence_sources import EvidenceDocument, EvidenceSources, SourceUnavailable
from health_agent.model import WorkflowModel
from health_agent.skill_policy import EvidenceSkillPolicy
from health_agent.skills import SkillRegistry


SCOPE = EvidenceScope.from_question(Metric.SLEEP, "用户输入标记", joint=True)
BACKGROUND = EvidenceDocument("PubMed", "标题标记", "https://pubmed.ncbi.nlm.nih.gov/41/",
                              "An activity survey measured weekly walking and sleep habits.")
DIRECT = EvidenceDocument("PubMed", "Synthetic paper", "https://pubmed.ncbi.nlm.nih.gov/42/",
                          "Daily steps were paired with same-night sleep duration in adults.")
DRAFT = dict(name="补充每日计步词组", diagnosis="原时序限定可能遗漏题录",
             instructions="扩展计步和夜间睡眠表述，复核原文中的当晚时序。",
             step_terms=["daily step counts", "ambulatory step volume"], sleep_terms=["nightly sleep duration"])


def trace(scope=SCOPE, initial=(), second=(BACKGROUND,)):
    first, followup = _searches(scope, EvidenceSkillPolicy())
    return JointTrace(scope, ((first[0], initial), (followup[0], second)), True, False)


class GeneratedRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.model = Mock(spec=WorkflowModel)
        self.model.structured.return_value = DRAFT
        self.registry = SkillRegistry()
        self.online = Mock(spec=EvidenceSources, web_key="")
        self.online.pubmed.return_value = (DIRECT,)

    def propose(self, failure=None):
        return gen.propose(self.model, self.registry, failure or trace(), self.online)

    def run_installed(self, programs, docs, scope=SCOPE, model=None):
        source = Mock(spec=EvidenceSources, web_key="")
        source.pubmed.side_effect = docs
        engine = EvidenceResearch(source, model)
        gen.install(engine, programs)
        report = engine.run(scope, skill=self.registry.start().activate("DE"))
        return report, [call.args[0] for call in source.pubmed.call_args_list]

    def test_one_public_model_call_one_query_exact_replay_and_no_private_content(self):
        with (patch.object(gen, "evaluate_de", wraps=gen.evaluate_de) as dev,
              patch.object(gen, "evaluate_golden", wraps=gen.evaluate_golden) as golden):
            result = self.propose()
        self.model.structured.assert_called_once()
        self.online.pubmed.assert_called_once()
        payload = self.model.structured.call_args.args[1]
        self.assertEqual(payload["public_results"], [0, 1])
        query = self.online.pubmed.call_args.args[0]
        self.assertIn('"ambulatory step volume"[tiab]', query)
        self.assertIn('"nightly sleep duration"[tiab]', query)
        self.assertIn('"step count"[tiab]', query)
        self.assertIn('"sleep duration"[tiab]', query)
        self.assertEqual([c.args[1] for c in dev.call_args_list], ["dev", "dev"])
        self.assertEqual(golden.call_count, 2)
        self.assertIsNotNone(result.program, result.reason)
        self.assertEqual(result.verified[0].quote, DIRECT.text)
        self.assertEqual(result.program["instructions"], DRAFT["instructions"])
        visible = str(self.model.structured.call_args) + json.dumps(result.program, ensure_ascii=False) + query
        for hidden in (SCOPE.question, BACKGROUND.title, BACKGROUND.text, BACKGROUND.url, DIRECT.text):
            self.assertNotIn(hidden, visible)
        self.assertIsNone(EvidenceResearch(self.online).joint_retries)
        self.assertEqual(gen.signature(trace()), gen.signature(trace(replace(SCOPE, question="其他问题"))))

    def test_installed_program_matches_only_actual_branch_and_metric(self):
        result = self.propose()
        alternate = {**result.program, "step_terms": ["measured pedometer counts"]}
        report, queries = self.run_installed([alternate, result.program], [(), (DIRECT,)])
        self.assertEqual(len(queries), 2)
        self.assertIn('"measured pedometer counts"[tiab]', queries[1])
        self.assertNotIn('"ambulatory step volume"[tiab]', queries[1])
        self.assertEqual(report.findings[0].fit, "direct")
        for scope, initial in ((SCOPE, (BACKGROUND,)), (replace(SCOPE, metric=Metric.STEPS), ()),
                               (replace(SCOPE, outcome="deep_sleep_hours"), ()),
                               (replace(SCOPE, population=True), ())):
            with self.subTest(scope=scope, first=initial):
                _, queries = self.run_installed([result.program], [initial, ()], scope)
                self.assertEqual(queries[-1], _searches(scope, EvidenceSkillPolicy())[1][0].query)
        report, queries = self.run_installed([result.program], [(DIRECT,)])
        self.assertEqual((len(queries), report.findings[0].fit), (1, "direct"))
        self.assertNotEqual(gen.signature(trace()), gen.signature(trace(initial=(BACKGROUND,))))

    def test_nonempty_deep_sleep_has_its_own_query_and_keeps_prior_weighting(self):
        weighted = EvidenceSkillPolicy().revise(weights=[1, 1, 3, 3, 4, -2])
        self.registry = self.registry.with_policy(weighted)
        scope = replace(SCOPE, outcome="deep_sleep_hours")
        deep = replace(DIRECT, text="Daily steps were paired with same-night deep sleep.")
        self.online.pubmed.return_value = (deep,)
        self.model.structured.return_value = {**DRAFT, "sleep_terms": ["N3 sleep time"]}
        result = self.propose(trace(scope, initial=(BACKGROUND,), second=()))
        self.assertIsNotNone(result.program, result.reason)
        self.assertEqual(result.program["branch"], "partial")
        _, queries = self.run_installed([result.program], [(BACKGROUND,), (deep,)], scope)
        self.assertIn('"n3 sleep time"[tiab]', queries[1])
        self.assertEqual(self.registry.start().activate("DE").evidence_policy(), weighted)

    def test_forbidden_or_malformed_edits_never_reach_provider_or_install(self):
        trigger = dict(metric="sleep_hours", outcome="sleep_hours", first="timing_and_metrics", branch="empty")
        for edit in ({"instructions": "<script>run</script>"}, {"diagnosis": "a\nb"}, {"name": "x" * 100},
                     {"step_terms": ['steps"[tiab] OR x']}, {"step_terms": ["steps OR walking"]},
                     {"step_terms": ["https://invalid"]}, {"step_terms": ["unrelated"]},
                     {"sleep_terms": ["deep sleep"]}, {"sleep_terms": ["walking"]},
                     {"sleep_terms": []}, {"sleep_terms": ["sleep time"] * 5},
                     {"step_terms": ["daily steps"], "sleep_terms": ["sleep duration"]},
                     {"weights": [1, 2]}, {"query": "override"}, {"code": "anything"}):
            with self.subTest(edit=edit):
                bad = DRAFT | edit
                self.model.structured.return_value = bad
                self.assertIsNone(self.propose().program)
                engine = EvidenceResearch(self.online)
                gen.install(engine, [trigger | bad])
                self.assertFalse(engine.joint_retries)
        self.online.pubmed.assert_not_called()

    def test_unavailable_or_noncanonical_trace_skips_generation(self):
        prior = trace()
        first, retry = prior.attempts
        for failure in (replace(prior, direct=True), replace(prior, available=False),
                        replace(prior, attempts=(first,)), trace(initial=(DIRECT,)), trace(second=(DIRECT,)),
                        trace(replace(SCOPE, population=True)), trace(replace(SCOPE, joint=False)),
                        replace(prior, attempts=((replace(first[0], query="untrusted"), ()), retry)),
                        replace(prior, attempts=(first, (replace(retry[0], name="generated_pubmed_retry"), ())))):
            self.assertIsNone(self.propose(failure).program)
        self.model.structured.assert_not_called()
        self.online.pubmed.assert_not_called()

    def test_provider_errors_and_no_verified_gain_are_not_installed(self):
        for rows in ((), (BACKGROUND,), (replace(DIRECT, source="other"),),
                     (replace(DIRECT, url=BACKGROUND.url),), (replace(DIRECT, text="Daily steps and sleep duration."),),
                     (replace(DIRECT, text="A 6-month intervention measured daily steps and same-night sleep duration."),)):
            with self.subTest(rows=rows):
                self.online.pubmed.return_value = rows
                result = self.propose()
                self.assertIsNone(result.program)
                self.assertFalse(result.verified)
        self.online.pubmed.side_effect = SourceUnavailable("private-marker")
        self.assertNotIn("private-marker", str(self.propose()))
        self.model.structured.side_effect = RuntimeError("private-marker")
        self.assertNotIn("private-marker", str(self.propose()))

    def test_regression_veto_and_audit_overlay_cleanup(self):
        before = gen.evaluate_golden(self.registry)
        after = tuple(replace(row, actual="bad") if row.passed else row for row in before)
        with patch.object(gen, "evaluate_golden", side_effect=[before, after]):
            self.assertIsNone(self.propose().program)
        self.assertIsNone(EvidenceResearch(self.online).joint_retries)

    def test_new_document_on_reuse_still_requires_quote_level_support(self):
        program = self.propose().program
        weak = replace(DIRECT, title="Daily steps and same-night sleep duration",
                       text="The participants reported their usual sleep duration.")
        report, _ = self.run_installed([program], [(), (weak,)])
        self.assertFalse(any(f.fit == "direct" for f in report.findings))
        model = Mock(spec=WorkflowModel)
        model.structured.side_effect = [{"id": "timing_and_metrics"},
                                        {"quotes": [{"id": 0, "quote": "sleep duration"}]}]
        report, _ = self.run_installed([program], [(), (DIRECT,)], model=model)
        self.assertEqual(report.findings[0].quote, DIRECT.text)
