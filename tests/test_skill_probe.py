"""All documents and prompts here are synthetic. No provider or model is constructed."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from health_agent import skill_probe
from health_agent.domain import Metric
from health_agent.evidence import EvidenceResearch, EvidenceScope, _searches
from health_agent.evidence_sources import EvidenceDocument, EvidenceSources, SourceUnavailable
from health_agent.skill_policy import EvidenceSkillPolicy
from health_agent.skill_probe import probe_retry
from health_agent.skills import SkillRegistry


def paper(number, text, title="Synthetic paper"):
    return EvidenceDocument("PubMed", title, f"https://pubmed.ncbi.nlm.nih.gov/{number}/", text)


SCOPE = EvidenceScope.from_question(Metric.SLEEP, "合成隐私标记 当晚睡眠", joint=True)
DIRECT = paper(1, "The diary paired daily steps with same-night sleep duration.")
CONTEXT = paper(2, "A survey compared physical activity and sleep duration.")
DEEP = paper(3, "We paired daily step counts with deep sleep on the following night.")


def trace(first=(), retry=(CONTEXT,), scope=SCOPE):
    initial, followup = _searches(scope, EvidenceSkillPolicy())
    return (initial[0], first), (followup[0], retry)


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.registry = SkillRegistry()
        self.online = Mock(spec=EvidenceSources)
        self.online.pubmed.return_value = (DIRECT,)

    def test_empty_first_round_uses_only_one_extra_query_and_real_replays(self):
        run = EvidenceResearch.run
        paths = []

        def watch(engine, scope, **kwargs):
            report = run(engine, scope, **kwargs)
            if scope is SCOPE:
                self.assertIsNone(engine.model)
                self.assertIsNot(engine.sources, self.online)
                paths.append([(s.query, s.status) for s in report.investigations])
            return report

        with (patch.object(EvidenceResearch, "run", watch),
              patch.object(skill_probe, "evaluate_de", wraps=skill_probe.evaluate_de) as dev):
            result = probe_retry(self.registry, SCOPE, trace(), self.online)
        (strict, metrics), (broader, _) = _searches(SCOPE, EvidenceSkillPolicy())
        self.assertEqual(paths, [[(strict.query, "empty"), (broader.query, "ok")],
                                 [(strict.query, "empty"), (metrics.query, "ok")]])
        self.online.pubmed.assert_called_once_with(metrics.query)
        self.assertEqual([c.args[1] for c in dev.call_args_list], ["dev", "dev"])
        self.assertEqual(result.field, "on_empty")
        self.assertEqual(result.policy, EvidenceSkillPolicy().revise(on_empty="metrics"))
        self.assertEqual(self.registry.start().activate("DE").evidence_policy(), EvidenceSkillPolicy())
        self.assertNotIn("合成隐私标记", str(self.online.mock_calls) + result.summary)
        self.assertNotIn(DIRECT.title, result.summary)
        self.assertNotIn(DIRECT.url, result.summary)

    def test_partial_preserves_weights_existing_branch_and_requested_outcome(self):
        policy = EvidenceSkillPolicy().revise(on_empty="metrics", weights=[1, 1, 3, 3, 4, -2])
        registry = self.registry.with_policy(policy)
        scope = replace(SCOPE, outcome="deep_sleep_hours")
        self.online.pubmed.return_value = (DEEP,)
        result = probe_retry(registry, scope, trace((CONTEXT,), (), scope), self.online)
        self.assertEqual(result.field, "on_partial")
        self.assertEqual(result.policy, replace(policy, on_partial="metrics"))
        self.assertEqual(registry.start().activate("DE").evidence_policy(), policy)
        self.online.pubmed.assert_called_once_with(_searches(scope, EvidenceSkillPolicy())[0][1].query)

    def test_ineligible_or_altered_trace_never_contacts_provider(self):
        first, second = trace()
        for scope, attempts in (
            (replace(SCOPE, population=True), trace()), (replace(SCOPE, joint=False), trace()),
            (SCOPE, (first,)), (SCOPE, (first, second, second)), (SCOPE, (second, first)),
            (SCOPE, ((replace(first[0], query="other"), ()), second)),
            (SCOPE, (first, (replace(second[0], tool="web"), ()))),
            (SCOPE, trace((DIRECT,))), (SCOPE, trace((), (DIRECT,))),
            (SCOPE, trace((replace(CONTEXT, source="web"),))),
            (SCOPE, trace(scope=replace(SCOPE, outcome="deep_sleep_hours"))),
        ):
            with self.subTest(scope=scope, attempts=attempts):
                self.assertIsNone(probe_retry(self.registry, scope, attempts, self.online).policy)
        for policy in (EvidenceSkillPolicy("metrics-first"), EvidenceSkillPolicy("retry-without-timing"),
                       EvidenceSkillPolicy().revise(on_empty="metrics")):
            self.assertIsNone(probe_retry(self.registry.with_policy(policy), SCOPE, trace(), self.online).policy)
        self.online.pubmed.assert_not_called()

    def test_only_verified_short_same_night_quotes_for_target_metric_qualify(self):
        for docs in (
            (), (CONTEXT,), (DEEP,), (replace(DIRECT, source="web"),),
            (replace(DIRECT, url="https://pubmed.ncbi.nlm.nih.gov.example/1/"),),
            (replace(DIRECT, url=CONTEXT.url),),
            (paper(4, "The participants recorded daily steps and sleep duration."),),
            (paper(5, "Researchers compared physical activity and same-night sleep duration."),),
            (paper(6, "Daily steps were paired with deep sleep duration on the same night."),),
            (paper(7, "The 12-week intervention tracked daily steps and same-night sleep duration."),),
            (paper(8, "The six-month trial paired daily steps with same-night sleep duration."),),
            (paper(9, "We assessed sleep duration for all participants.", "Daily steps and same-night sleep"),),
            (paper(10, "Daily steps were recorded. We assessed sleep duration on the same night."),),
            (paper(11, "Daily steps and sleep duration " + "word " * 25 + "on the same night."),),
            (paper(12, "The study did not measure daily steps and same-night sleep duration."),),
        ):
            with self.subTest(docs=docs):
                self.online.pubmed.return_value = docs
                result = probe_retry(self.registry, SCOPE, trace(), self.online)
                self.assertIsNone(result.policy)
                self.assertIn("保留原策略", result.summary)
        self.assertTrue(self.online.pubmed.called)

    def test_null_observed_association_still_counts_as_a_measurement(self):
        self.online.pubmed.return_value = (
            paper(13, "Daily steps were not associated with same-night sleep duration."),)
        self.assertIsNotNone(probe_retry(self.registry, SCOPE, trace(), self.online).policy)

    def test_source_error_is_not_disclosed_and_does_not_retry(self):
        self.online.pubmed.side_effect = SourceUnavailable("private details")
        result = probe_retry(self.registry, SCOPE, trace(), self.online)
        self.assertIsNone(result.policy)
        self.assertIn("不可用", result.summary)
        self.assertNotIn("private details", result.summary)
        self.online.pubmed.assert_called_once()

    def test_substituted_quote_fails_even_when_metrics_match(self):
        with patch("health_agent.evidence._excerpt", return_value="Daily steps predicted same-night sleep duration."):
            result = probe_retry(self.registry, SCOPE, trace(retry=()), self.online)
        self.assertIsNone(result.policy)
        self.assertIn("核验", result.summary)

    def test_reject_policy_substitution_before_probing(self):
        with patch.object(self.registry, "with_policy", return_value=self.registry):
            self.assertIsNone(probe_retry(self.registry, SCOPE, trace(), self.online).policy)
        self.online.pubmed.assert_not_called()

    def test_one_previously_passing_case_lost_is_a_veto_even_if_net_score_improves(self):
        for name, args in (("evaluate_golden", ()), ("evaluate_de", ("dev",))):
            baseline = getattr(skill_probe, name)(self.registry, *args)
            first_pass = next(item for item in baseline if item.passed)
            candidate = tuple(replace(item, actual="incorrect" if item is first_pass else item.expected)
                              for item in baseline)
            self.assertGreater(sum(r.passed for r in candidate), sum(r.passed for r in baseline))
            with self.subTest(gate=name), patch.object(skill_probe, name, side_effect=[baseline, candidate]):
                result = probe_retry(self.registry, SCOPE, trace(), self.online)
                self.assertIsNone(result.policy)
                self.assertIn("回归", result.summary)
