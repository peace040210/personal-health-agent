"""Regression cases for the shared intent decision, independently of benchmark labels."""
import unittest
from datetime import date
from unittest.mock import Mock
from uuid import uuid4

from health_agent.domain import Context, Metric, Status, Window
from health_agent.measurements import MeasurementReader, _metric_summary
from health_agent.router import Router

try:
    from fastapi.testclient import TestClient
    from health_agent.web import create_app
except ImportError:
    TestClient = None


TODAY = date(2024, 12, 15)


def span(start, end):
    return Window(date(2024, 12, start), date(2024, 12, end))


def plan(message, previous=None):
    model = Mock()
    model.choose.side_effect = AssertionError("明确的请求不应调用意图模型")
    context = Context(None, None, (), {Metric.SLEEP: 7, Metric.STEPS: 9000})
    return Router(model, coaching=True, evidence=True).plan(
        message, context, TODAY, state={"last_query": previous})


class SlotTest(unittest.TestCase):
    def test_anchor_is_inclusive_and_survives_a_pause(self):
        for phrase in ("从2024-12-03起七天", "从12月3日开始的一周", "12月3日至9日", "12月3日到12月9日"):
            with self.subTest(phrase=phrase):
                d = plan(phrase + "，静息心率低于66.5次/分的有几天？").decision
                self.assertEqual((d.intent, d.metric, d.operation), ("analyze", "resting_hr_bpm", "count_if"))
                self.assertEqual((d.windows, d.threshold), ((span(3, 9),), "低于66.5次/分"))
        self.assertEqual(plan("上周二到周四的步数").decision.windows, (span(3, 5),))
        self.assertEqual(plan("上周日均步数是多少").decision.windows, (span(2, 8),))

    def test_relative_comparison_uses_anchor_and_history(self):
        for phrase in ("2024-12-10和前一天相比，我的深睡有变化吗", "比起前一日，12月10日深睡多了多少"):
            d = plan(phrase).decision
            self.assertEqual((d.intent, d.metric, d.windows), ("compare", "deep_sleep_hours", (span(9, 9), span(10, 10))))
        history = {"metric": "hrv_ms", "start": "2024-12-04", "end": "2024-12-06"}
        d = plan("和上一个周期相比呢", history).decision
        self.assertEqual(d.windows, (span(1, 3), span(4, 6)))
        self.assertEqual(d.metric, "hrv_ms")

    def test_bad_dates_and_units_do_not_become_default_queries(self):
        invalid = plan("近七天 HRV 高于50步的有几天")
        self.assertEqual((invalid.decision.operation, invalid.decision.status), ("count_if", Status.UNCERTAIN))
        self.assertIn("单位", invalid.clarification)
        for text in ("查2024-02-30步数", "从12月8日到12月2日的步数", "从12月9日起零天睡眠",
                     "12月10日到32日睡眠", "最近一百天的步数", "比较上周的HRV", "最近一周HRV超过40分钟的天数",
                     "上周有几天步数超过五千步又低于一万步"):
            with self.subTest(text=text):
                route = plan(text)
                self.assertEqual(route.decision.status, Status.UNCERTAIN)
                self.assertFalse(route.tasks)
                self.assertTrue(route.clarification)

    def test_quantities_and_goal_safety(self):
        for text, target in (("步数目标改为每天0.85万步", 8500), ("步数目标调高到一万三千步", 13000),
                             ("帮我把步数目标从七千步改到九千步", 9000),
                             ("把睡眠目标改为七个半小时", 7.5), ("把睡眠目标改为七小时三十分", 7.5),
                             ("请设置步数目标，每天八千五百步", 8500)):
            with self.subTest(text=text):
                d = plan(text).decision
                self.assertEqual((d.intent, d.operation, d.target), ("manage_goal", "set_goal", target))
        for text in ("步数目标设为八千到九千步", "睡眠目标改成7小时90分", "睡眠目标设为25小时",
                     "把步数目标设为一万二步", "我没打算把睡眠目标改为八小时", "如果下雨就把步数目标设为六千步"):
            with self.subTest(text=text):
                self.assertFalse(any(task.status is Status.ACTIVE for task in plan(text).tasks))
        self.assertEqual(plan("对照我的步数目标，昨天还差多少？").decision.intent, "review_goal")

    def test_duration_needs_an_unambiguous_owner_and_value(self):
        self.assertEqual(plan("今天下午休息十分钟").decision.action, "rest")
        self.assertEqual(plan("今天中午休息十分钟").decision.action, "rest")
        self.assertEqual(plan("今天中午午休十分钟").decision.action, "nap")
        d = plan("请记住我周一至周五午休上限为一刻钟").decision
        self.assertEqual((d.intent, d.minutes), ("memory", 15))
        for text in ("朋友工作日午休只能二十分钟", "我工作日午休最多十到二十分钟", "今天午休十五到二十分钟",
                     "先别记住我工作日中午只有半小时", "怎么安排今天的散步比较合适？"):
            with self.subTest(text=text):
                d = plan(text).decision
                self.assertIsNone(d.minutes)
                self.assertNotEqual(d.intent, "memory")

    def test_thresholds_keep_metric_units_and_boundary(self):
        for metric, condition, values, expected in (
                ("steps", "步数至少八千步", (0, 7999, 8000, 8300), 2),
                ("deep_sleep_hours", "深睡超过75分钟", (1.25, 1.5), 1),
                ("awake_minutes", "夜间清醒不足1小时", (60, 59, 61), 1),
                ("hrv_ms", "HRV低于40.5毫秒", (40, 40.5, 41), 1),
                ("resting_hr_bpm", "静息心率不超过66次/分", (65, 66, 67), 2)):
            with self.subTest(condition=condition):
                self.assertIn(f"有 {expected} 天", _metric_summary(metric, "有几天" + condition, values))

    def test_streak_counts_adjacent_transitions_only(self):
        days = tuple(date(2024, 12, day) for day in (1, 2, 3, 5, 6, 7))
        result = _metric_summary("steps", "步数连续上升几天", (1, 2, 3, 4, 5, 5), dates=days)
        self.assertIn("连续增加 2 天", result)
        self.assertIn("相邻", _metric_summary("steps", "连续下降", (5, 4), dates=(days[0], days[-1])))
        d = plan("从12月1日开始我的步数连续下降了几天").decision
        self.assertEqual((d.operation, d.windows), ("streak_down", (span(1, 15),)))
        self.assertEqual(plan("从2019-12-01开始步数连续下降几天").decision.status, Status.UNCERTAIN)

    def test_ratio_direction_zero_and_missing_data(self):
        reader = MeasurementReader(Mock())
        reader.provenance = Mock(return_value=None)
        d = plan("前天的步数是昨天的几倍").decision
        self.assertEqual(d.comparison, "ratio")
        for value, expected in ((5, "2.00 倍"), (0, "无法计算比例"), (None, "数据不足")):
            points = () if value is None else ((date(2024, 12, 14), value),)
            reader.points = Mock(side_effect=[((date(2024, 12, 13), 10),), points])
            reply, _ = reader.read(d, "")
            self.assertIn(expected, reply.title)


@unittest.skipUnless(TestClient, "requires web and test extras")
class ReadIntegrationTest(unittest.TestCase):
    def test_goal_review_and_confirmation_use_different_context(self):
        with TestClient(create_app()) as client:
            sid = str(uuid4())

            def ask(message):
                return client.post("/api/qibu/chat", json={"session_id": sid, "message": message}).json()

            self.assertEqual(ask("我上周目标进度如何")["decision"]["status"], "uncertain")
            review = ask("步数")
            self.assertEqual(review["intent"], "review_goal")
            self.assertIn("2024-12-02 至 2024-12-08", review["lines"][0])
            self.assertEqual(ask("今天的天气是什么")["intent"], "unknown")
            self.assertEqual(ask("步数目标设为一万步")["decision"]["target"], 10000)
            self.assertEqual(ask("保存吧")["decision"]["operation"], "repeat_confirmation")
            self.assertIn("已保存", ask("确认设置")["lines"][0])
            self.assertEqual(ask("确认设置")["decision"]["operation"], "no_pending_goal")

    def test_same_result_in_chat_and_workbench(self):
        with TestClient(create_app()) as client:
            for message, line in (("从12月4日起一周，步数超过八千步的有几天？", "有 3 天"),
                                  ("2024年12月8日步数比前一天高多少", "低 540 步"),
                                  ("最近七天步数连续上升了几天", "连续增加 2 天")):
                for url in ("/api/qibu/chat", "/api/chat"):
                    with self.subTest(url=url, message=message):
                        response = client.post(url, json={"session_id": str(uuid4()), "message": message})
                        self.assertEqual(response.status_code, 200)
                        data = response.json()
                        self.assertIn(line, data.get("title") or data["reply"])
