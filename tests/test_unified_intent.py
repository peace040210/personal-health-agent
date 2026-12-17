import unittest
from contextlib import closing
from datetime import date
from pathlib import Path
from uuid import uuid4

from health_agent.domain import BusinessIntent, Context, Status
from health_agent.measurements import _metric_summary
from health_agent.orchestrator import Orchestrator
from health_agent.router import Router
from health_agent.store import Store

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

if TestClient:
    from health_agent.web import WebConfig, create_app


TODAY = date(2024, 12, 15)
CASES = [
    ("昨晚睡了多久？", "query", "value"),
    ("过去7天我的静息心率最高是多少？", "analyze", "max"),
    ("对比这周和上周的步数", "compare", "compare"),
    ("解释我的睡眠数据", "explain", "interpret"),
    ("什么是睡眠分期？", "knowledge", "lookup"),
    ("我想改善睡眠，有什么建议？", "plan", "plan"),
    ("这周我的睡眠目标达标了吗？", "review_goal", "review_goal"),
    ("把步数目标设为每天8000步", "manage_goal", "set_goal"),
    ("我工作日午休只有十分钟", "memory", "propose"),
    ("我想和你说睡眠的事", "unknown", ""),
]


class UnexpectedModel:
    def choose(self, *args):
        raise AssertionError("An explicit intent must not use the five-label model")


class SharedIntentTest(unittest.TestCase):
    def test_ten_intents_with_and_without_fallback(self):
        self.assertEqual(set(BusinessIntent), {intent for _, intent, _ in CASES})
        for model in (None, UnexpectedModel()):
            router = Router(model)
            for text, intent, op in CASES:
                with self.subTest(text=text, model=model):
                    d = router.plan(text, Context(None, None, (), {}), TODAY).decision
                    self.assertEqual((d.intent, d.operation), (intent, op))

    def test_qualified_requests_never_write(self):
        with closing(Store(":memory:")) as store:
            agent = Orchestrator(store, intent_model=UnexpectedModel())
            for text, expected in [("不要把步数目标设为每天9000步", Status.NEGATED),
                                   ("把睡眠目标设为每天7小时，别真的设置", Status.NEGATED),
                                   ("把步数目标设为每天-100步", Status.UNCERTAIN),
                                   ("如果没达标，就把步数目标改成每天6000步", Status.DEFERRED)]:
                result = agent.run(text, "safe", TODAY)
                self.assertEqual(result.route.decision.status, expected)
                self.assertEqual(store.goals(), {})

    def test_same_period_and_metric_survive_between_cli_invocations(self):
        with closing(Store(":memory:")) as store:
            store.import_csv(Path(__file__).resolve().parents[1] / "examples/google_pha/summary.csv")
            Orchestrator(store).run("过去7天我的静息心率是多少？", "same", TODAY)
            followup = Orchestrator(store).run("那最高的是哪一天？", "same", TODAY)
            self.assertEqual(followup.route.decision.operation, "argmax")
            self.assertIn("2024-12-13，静息心率最高值 69.3 次/分", followup.reply)
            self.assertNotIn("69.3", Orchestrator(store).run("那最高的是哪一天？", "other", TODAY).reply)

    def test_trend_and_extremes_use_real_dates(self):
        days = (date(2024, 11, 2), date(2024, 11, 4), date(2024, 11, 7))
        self.assertIn("+2.00 毫秒", _metric_summary("hrv_ms", "走势", (2, 6, 12), dates=days))
        self.assertIn("至少三个", _metric_summary("hrv_ms", "趋势", (2, 6), dates=days[:2]))
        tied = _metric_summary("steps", "哪天最低", (0, 6, 0), dates=days)
        self.assertEqual(tied, "2024-11-02、2024-11-07，步数最低值 0 步")


@unittest.skipUnless(TestClient, "requires web and test extras")
class UnifiedWebTest(unittest.TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(create_app(WebConfig(intent_model=UnexpectedModel()))))

    def ask(self, text, sid=None, endpoint="/api/qibu/chat"):
        body = {"session_id": sid or str(uuid4()), "message": text}
        response = self.client.post(endpoint, json=body)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_shared_decision_in_workbench_and_consumer(self):
        session = self.client.get("/api/qibu/session", params={"session_id": str(uuid4())}).json()
        self.assertEqual(set(session["intent_labels"]), set(BusinessIntent))
        for text, intent, op in CASES:
            with self.subTest(text=text):
                result = self.ask(text)
                other = self.ask(text, endpoint="/api/chat")
                self.assertEqual(result["intent"], intent)
                self.assertEqual(result["decision"]["operation"], op)
                self.assertEqual(result["decision"], other["details"]["route"]["decision"])

    def test_punctuation_does_not_change_coaching(self):
        for separator in ("", ",", "，", "， "):
            result = self.ask("我想改善睡眠" + separator + "有什么建议？")
            self.assertEqual(result["intent"], "plan")
            self.assertEqual(result["agents"], ["HC"])
            self.assertIsNone(result["draft"])

    def test_optional_knowledge_fallback_also_uses_the_shared_route(self):
        class Provider:
            def structured(self, system, payload, schema, *, max_tokens=512):
                if "意图与参数提取器" in system:
                    return {"intent": "knowledge", "area": "sleep_stages"}

        with TestClient(create_app(WebConfig(model=Provider()))) as client:
            results = []
            for endpoint in ("/api/chat", "/api/qibu/chat"):
                reply = client.post(endpoint, json={"session_id": str(uuid4()), "message": "睡到哪种阶段才算沉"}).json()
                results.append(reply["details"]["route"]["decision"] if "details" in reply else reply["decision"])
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0]["source"], "model")
        self.assertEqual(results[0]["intent"], "knowledge")

    def test_health_measurements_and_followups(self):
        sid = str(uuid4())
        query = self.ask("过去7天静息心率是多少？", sid)
        self.assertIn("63.6", query["title"])
        peak = self.ask("那最高的是哪一天？", sid)
        self.assertEqual(peak["decision"]["metrics"], ["resting_hr_bpm"])
        self.assertEqual(peak["decision"]["windows"], query["decision"]["windows"])
        self.assertIn("2024-12-13，静息心率最高值 69.3", peak["title"])
        self.assertIn("每天 -2.10 毫秒", self.ask("那HRV趋势呢？", sid)["title"])
        unsupported = self.ask("查过去七天 HRV 和静息心率的关系", sid)
        self.assertEqual(unsupported["decision"]["status"], "uncertain")
        self.assertFalse(unsupported["agents"])

    def test_pending_query_keeps_its_operation_and_date(self):
        for name in ("睡眠", "静息心率"):
            sid = str(uuid4())
            self.assertEqual(self.ask("帮我查上周的平均值", sid)["decision"]["operation"], "clarify_metric")
            result = self.ask(name, sid)
            self.assertEqual(result["decision"]["operation"], "mean")
            self.assertIn("2024-12-02 至 2024-12-08", result["lines"][0])
            self.assertIn("2024-12-09 至 2024-12-15", self.ask("本周呢？", sid)["lines"][0])

    def test_statistic_survives_missing_slots_and_resets_after_completion(self):
        sid = str(uuid4())
        self.ask("那最高是哪天？", sid)
        self.ask("步数", sid)
        peak = self.ask("上周", sid)
        self.assertEqual(peak["decision"]["operation"], "argmax")
        self.assertIn("11,950 步", peak["title"])
        self.assertEqual(self.ask("那今天呢？", sid)["decision"]["operation"], "value")
        sid = str(uuid4())
        self.ask("我有几天睡眠不足420分钟", sid)
        self.assertIn("不足420分钟的有 3 天", self.ask("过去7天", sid)["title"])

    def test_metric_and_operation_are_independent(self):
        result = self.ask("今天走路多少步？")
        self.assertEqual(result["intent"], "query")
        self.assertIsNone(result["draft"])
        self.assertIn("7,380 步", result["title"])
        result = self.ask("平均睡眠时长怎么计算？")
        self.assertEqual(result["intent"], "explain")
        self.assertIn("实际有记录的天数", result["lines"][0])
        result = self.ask("查上周睡眠和步数")
        self.assertEqual(set(result["decision"]["metrics"]), {"steps", "sleep_hours"})
        self.assertIn("步数", result["lines"][0])
        self.assertIn("睡眠时长", result["lines"][0])

    def test_explicit_goals_require_fresh_confirmation(self):
        sid = str(uuid4())
        proposal = "把步数目标设为每天8000步"
        self.assertIn("确认设置", self.ask(proposal, sid)["lines"][0])
        self.assertIn("还没有保存", self.ask("这周步数达标了吗", sid)["lines"][0])
        self.assertEqual(self.ask("确认设置", sid)["decision"]["operation"], "no_pending_goal")
        self.assertIn("还没有保存", self.ask("这周步数达标了吗", sid)["lines"][0])
        self.ask(proposal, sid)
        self.assertIn("已保存", self.ask("确认设置", sid)["lines"][0])
        self.assertIn("8000", self.ask("这周步数达标了吗", sid)["lines"][0])
        self.assertEqual(self.ask("确认设置", sid)["decision"]["operation"], "no_pending_goal")

    def test_pending_draft_does_not_capture_measurement_thresholds(self):
        sid = str(uuid4())
        self.ask("今天午休十分钟", sid)
        result = self.ask("过去7天有几天我的睡眠时长不足420分钟？", sid)
        self.assertEqual(result["decision"]["operation"], "count_if")
        self.assertIsNone(result["draft"])

    def test_negative_preference_cannot_create_proposals(self):
        result = self.ask("别记住我工作日午休只有十分钟")
        self.assertEqual(result["decision"]["status"], "negated")
        self.assertIsNone(result["memory_draft"])
        self.assertIsNone(result["draft"])

    def test_conditional_action_never_creates_a_draft(self):
        result = self.ask("如果下雨，明天再安排午休十分钟")
        self.assertEqual(result["decision"]["status"], "deferred")
        self.assertIsNone(result["draft"])
