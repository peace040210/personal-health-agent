"""Exercise the consumer chat endpoint with synthetic records and offline sources."""
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from health_agent.evidence import EvidenceResearch
from health_agent.evidence_sources import EvidenceDocument, EvidenceSources

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

if TestClient is not None:
    from health_agent.web import WebConfig, create_app


PAPER = EvidenceDocument("PubMed", "Paired observations", "https://example.invalid/study",
                         "Daily steps were paired with same-night sleep duration and deep sleep.")


@unittest.skipUnless(TestClient is not None, "requires the web and test extras")
class QibuJointTest(unittest.TestCase):
    def setUp(self):
        app = create_app()
        self.client = self.enterContext(TestClient(app))
        self.sources = Mock(spec=EvidenceSources, web_key="")
        self.sources.pubmed.return_value = (PAPER,)
        self.sources.medlineplus.return_value = ()
        app.state.demo.sources = self.sources
        # Keep the real ranking, scope checks and quotation extraction.
        self.research = self.enterContext(patch.object(
            EvidenceResearch, "run", autospec=True, side_effect=EvidenceResearch.run))

    def chat(self, message, session=None):
        self.research.reset_mock()
        self.sources.reset_mock()
        response = self.client.post("/api/qibu/chat", json={"message": message, "session_id": session or str(uuid4())})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_public_questions_retain_both_axes_and_cite_the_matching_paper(self):
        for question, outcome in (
            ("关于每天步数和睡眠时长，有哪些论文？", "sleep_hours"),
            ("步数影响睡眠吗？有没有文献？", "sleep_hours"),
            ("每天步数对睡眠时长有什么影响？", "sleep_hours"),
            ("有研究同时记录步数与当晚的深睡吗？", "deep_sleep_hours"),
            ("计步器和深度睡眠有什么关系？", "deep_sleep_hours"),
            ("别分析我的数据，只查走路和深睡的研究", "deep_sleep_hours"),
        ):
            with self.subTest(question=question):
                reply = self.chat(question)
                self.assertEqual(reply["intent"], "knowledge")
                self.assertEqual(reply["agents"], ["DE"])
                self.assertEqual(reply["decision"]["metrics"], ["steps", outcome])
                self.research.assert_called_once()
                scope = self.research.call_args.args[1]
                self.assertTrue(scope.joint)
                self.assertEqual(scope.outcome, outcome)
                self.assertNotIn("我的数据", scope.question)
                self.assertEqual(self.research.call_args.kwargs["skill"].metadata.role, "DE")
                self.sources.pubmed.assert_called_once()
                query = self.sources.pubmed.call_args.args[0]
                self.assertIn('"daily steps"', query)
                self.assertIn('"deep sleep"' if outcome == "deep_sleep_hours" else '"sleep duration"', query)
                self.assertIn('"same night"', query)
                self.assertEqual(reply["sources"][0], {"title": "[1] " + PAPER.title, "url": PAPER.url})
                self.assertIn("[1] 直接匹配", reply["lines"][0])
                self.assertIn(PAPER.text, reply["lines"][0])
                self.assertIn("不能据此判断", "".join(reply["lines"]))

    def test_indirect_evidence_preserves_scope_and_causal_limits(self):
        self.sources.pubmed.return_value = (EvidenceDocument(
            "PubMed", "Survey", "https://example.invalid/survey",
            "Daily steps and typical sleep duration were recorded in a survey."),)
        reply = self.chat("查每日步数与当晚睡眠时长的研究")
        self.assertEqual(self.sources.pubmed.call_count, 2)
        lines = "".join(reply["lines"])
        self.assertNotIn("直接匹配", lines)
        for text in ("背景资料", "当晚时间顺序", "不能据此判断"):
            self.assertIn(text, lines)

    def test_no_joint_lookup_for_medical_negated_or_incompatible_requests(self):
        for question in ("胸痛时请查步数与当晚睡眠的研究", "查步数与睡眠的论文，能治失眠吗？",
                         "别查步数和睡眠的文献",
                         "如果需要再查步数和深睡的证据", "查步数与当晚睡眠的论文，别联网",
                         "步数多少与第二晚睡眠相关吗，有论文吗", "查前一晚睡眠和次日步数的研究",
                         "查昨天步数和今天睡眠的关系", "步数与睡眠效率有什么关系？"):
            with self.subTest(question=question):
                reply = self.chat(question)
                self.assertEqual(reply["intent"], "unknown")
                self.research.assert_not_called()
                self.assertFalse(self.sources.mock_calls)

    def test_personal_comparison_and_independent_measurements_stay_distinct(self):
        summary = self.chat("查上周步数和睡眠")
        self.assertEqual(summary["agents"], ["DS"])
        self.research.assert_not_called()
        comparison = self.chat("过去七天我步数高的日子，当晚睡眠时长更长吗？")
        self.assertEqual(comparison["intent"], "compare")
        self.research.assert_called_once()
        self.assertTrue(self.research.call_args.args[1].joint)
        for question in ("只看我最近七天的步数与当晚睡眠的关系", "分析上周步数和当晚深睡，别联网",
                         "只分析上周步数和当晚睡眠，不查文献"):
            with self.subTest(question=question):
                self.assertEqual(self.chat(question)["intent"], "compare")
                self.research.assert_not_called()
                self.assertFalse(self.sources.mock_calls)

    def test_mixed_goal_request_cannot_write_or_trigger_evidence(self):
        sid = str(uuid4())
        self.assertEqual(self.chat("查步数与当晚睡眠的文献并把步数目标设为9000步", sid)["intent"], "unknown")
        self.research.assert_not_called()
        self.assertEqual(self.chat("确认设置", sid)["decision"]["operation"], "no_pending_goal")
        self.assertEqual(self.chat("上周步数目标和睡眠目标都达标了吗？")["intent"], "review_goal")
        self.research.assert_not_called()


@unittest.skipUnless(TestClient is not None, "requires the web and test extras")
class QibuRetryTest(unittest.TestCase):
    def test_learned_retry_preserves_citations_and_cannot_override_explicit_exclusions(self):
        context = (EvidenceDocument("PubMed", "Survey", "https://pubmed.ncbi.nlm.nih.gov/234/",
                                    "Daily steps and usual sleep duration were recorded."),)
        direct = (EvidenceDocument("PubMed", "Diary", "https://pubmed.ncbi.nlm.nih.gov/567/",
                                   "Participants paired daily steps with same-night sleep duration."),)
        for initial in ((), context):
            # No credentials, HTTP, or model. Only the provider boundary is replaced.
            sources = Mock(spec=EvidenceSources, web_key="")
            sources.pubmed.side_effect = [initial, context, direct, initial, direct]
            with (self.subTest(empty=not initial),
                  patch.object(EvidenceSources, "from_environment", return_value=sources),
                  TestClient(create_app(WebConfig(online_evidence=True))) as client):
                for question in ("步数与当晚睡眠有哪些研究？", "想了解每天走路步数对睡眠时长的影响"):
                    response = client.post("/api/qibu/chat", json={"session_id": str(uuid4()), "message": question})
                    self.assertEqual(response.status_code, 200)
                    reply = response.json()
                    self.assertIn("直接匹配", reply["lines"][0])
                    self.assertIn(direct[0].text, reply["lines"][0])
                    self.assertEqual(reply["sources"][0]["url"], direct[0].url)
                    self.assertIn("不能据此判断", "".join(reply["lines"]))
                    self.assertNotIn("未核实到", "".join(reply["lines"]))
                strict, broader, probe, repeat, retry = [call.args[0] for call in sources.pubmed.call_args_list]
                self.assertIn('"same night"', strict)
                self.assertIn("walking[tiab]", broader)
                self.assertIn('"step count"', probe)
                self.assertNotIn('"same night"', probe)
                self.assertEqual((repeat, retry), (strict, probe))
                sources.reset_mock()
                for question in ("只看我上周的步数与当晚睡眠的关系", "查步数和睡眠的研究，别联网",
                                 "步数与睡眠的研究能否指导我停药？"):
                    response = client.post("/api/qibu/chat", json={"session_id": str(uuid4()), "message": question})
                    self.assertEqual(response.status_code, 200)
                    self.assertFalse(response.json()["sources"])
                    self.assertFalse(sources.mock_calls)
