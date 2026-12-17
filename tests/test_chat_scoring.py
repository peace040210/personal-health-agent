"""Golden arithmetic and deliberately inconsistent chat replies, independent of the split files."""
import json
import unittest
from uuid import uuid4

from experiments.live_chat_benchmark.score import score

try:
    from fastapi.testclient import TestClient
    from health_agent.web import create_app
except ImportError:
    TestClient = None


def case(metric="steps", operation="value", start=14, end=14, **kwargs):
    return dict(metric=metric, operation=operation, start=f"2024-12-{start:02d}",
                end=f"2024-12-{end:02d}", **kwargs)


def answer(prompt, title, **slots):
    start, end = prompt["start"], prompt["end"]
    decision = {"metrics": [prompt["metric"]], "operation": prompt["operation"],
                "windows": [{"start": start, "end": end}], "status": "active", "intent": "query", **slots}
    period = start if start == end else f"{start} 至 {end}"
    n = int(end[-2:]) - int(start[-2:]) + 1
    return {"decision": decision, "title": title,
            "lines": [f"日期 {period}，有 {n} 条记录，窗口共 {n} 天。"]}


class ScoreTest(unittest.TestCase):
    def test_decision_and_display_must_agree(self):
        c = case()
        ok = answer(c, "全天步数 6,803 步")
        self.assertTrue(score(c, ok)["passed"])
        for invalid in ({"metrics": ["hrv_ms"]}, {"metrics": ["steps", "sleep_hours"]},
                        {"windows": [{"start": c["start"], "end": "2024-12-15"}]},
                        {"operation": "compare"}, {"status": "uncertain"}, {"intent": "unknown"}):
            self.assertFalse(score(c, answer(c, ok["title"], **invalid))["passed"])
        for bad in ({}, {"title": "6,803 步"}, {**ok, "lines": ["日期 2024-12-12，有 1 条记录。"]},
                    {**ok, "title": "全天步数 6,803 毫秒"}, {**ok, "title": "全天步数 6,804 步"},
                    {**ok, "title": "当晚深睡 6,803 步"}, {**ok, "title": "这个日期范围没有相关记录",
                     "lines": ok["lines"] + ["来源：6803 步"]}):
            self.assertFalse(score(c, bad)["passed"])

    def test_threshold_both_decision_and_visible_exclude_equality(self):
        # 2024-12-12 has exactly 420 minutes. Three other nights exceed 420.
        c = case("sleep_hours", "count_if", 8, threshold=420, relation="gt")
        title = "睡眠时长超过7小时的有 3 天"
        ok = answer(c, title, threshold="高于420分钟")
        result = score(c, ok)
        self.assertTrue(result["passed"])
        self.assertEqual((result["actual"], result["unit"], result["tolerance"]), (3, "天", 0))
        for wrong in ("至少7小时", "低于7小时", "超过7分钟", "超过7小时1分", "超过420步"):
            self.assertFalse(score(c, answer(c, title, threshold=wrong))["threshold_ok"])
            self.assertFalse(score(c, {**ok, "title": title.replace("超过7小时", wrong)})["threshold_ok"])
        self.assertFalse(score(c, {**ok, "title": title.replace("3 天", "4 天")})["value_ok"])
        # Deliberate decoys: the threshold, date and number of records may contain the expected count.
        z = case("awake_minutes", "count_if", 8, threshold=0, relation="lt")
        self.assertTrue(score(z, answer(z, "睡眠期间清醒低于0分钟的有 0 天", threshold="低于0分钟"))["passed"])
        self.assertFalse(score(z, answer(z, "睡眠期间清醒低于0分钟的有 1 天", threshold="低于0分钟"))["passed"])

    def test_duration_rounding_and_multi_day_implicit_mean(self):
        c = case("sleep_hours", "mean", 8)
        r = score(c, answer(c, "睡眠日均 6 小时 54 分", operation="value"))
        self.assertTrue(r["passed"])
        self.assertAlmostEqual(r["expected"], 2900 / 7)
        self.assertEqual((r["actual"], r["tolerance"]), (414, .5))
        self.assertFalse(score(c, answer(c, "睡眠合计 414 分钟"))["passed"])
        self.assertFalse(score(c, answer(c, "睡眠日均 5 小时 114 分"))["passed"])
        self.assertFalse(score(c, answer(c, "睡眠日均 6 小时 55 分"))["passed"])
        total = {**c, "operation": "sum"}
        self.assertTrue(score(total, answer(total, "睡眠合计 48 小时 20 分"))["passed"])
        self.assertFalse(score(total, answer(total, "睡眠合计 48 小时 20 分", operation="mean"))["passed"])

    def test_hrv_heart_rate_and_missing_records(self):
        for metric, display, raw in (("hrv_ms", "HRV 34.6 毫秒", "34.6"), ("resting_hr_bpm", "静息心率 66.2 次/分", "66.2")):
            c = case(metric)
            headline = c["start"] + " " + display
            r = score(c, answer(c, headline))
            self.assertTrue(r["passed"])
            self.assertEqual(r["tolerance"], .05)
            self.assertFalse(score(c, answer(c, headline.replace(raw, str(float(raw) + .1))))["passed"])
            self.assertFalse(score(c, answer(c, headline.replace("12-14", "12-13")))["passed"])
        with self.assertRaises(ValueError):
            score(case("hrv_ms", "value", 7, 7), {})
        with self.assertRaises(ValueError):
            score(case("resting_hr_bpm", "mean", 4), {})

    def test_extremes_require_every_tie_only_in_answer_title(self):
        c = case("deep_sleep_hours", "argmin", 8)
        ok = answer(c, "2024-12-09、2024-12-10，深睡最低值 45 分")
        self.assertTrue(score(c, ok)["passed"])
        for title in ("2024-12-09，深睡最低值 45 分", "深睡最低值 45 分", "2024-12-09、2024-12-10，深睡最低值 46 分",
                      "2024-12-09、2024-12-11，深睡最低值 45 分", "2024-12-09、2024-12-10，深睡最高值 45 分"):
            self.assertFalse(score(c, {**ok, "title": title})["passed"])

    def test_signed_difference_verifies_both_daily_values(self):
        c = case("steps", "compare", 13)
        decision = answer(c, "", intent="compare", comparison="difference", focus_first=False,
                          windows=[{"start": day, "end": day} for day in (c["start"], c["end"])])
        lines = ["2024-12-13 至 2024-12-13 日均 8,782 步，有记录 1/1 天。",
                 "2024-12-14 至 2024-12-14 日均 6,803 步，有记录 1/1 天。"]
        ok = {**decision, "lines": lines, "title": "后一时段步数日均比前一时段低 1,979 步"}
        self.assertEqual(score(c, ok)["actual"], -1979)
        self.assertTrue(score(c, ok)["passed"])
        reverse = {**ok, "title": "前一时段步数日均比后一时段高 1,979 步",
                   "decision": {**ok["decision"], "focus_first": True}}
        self.assertTrue(score(c, reverse)["passed"])
        self.assertFalse(score(c, {**ok, "title": ok["title"].replace("低", "高")})["passed"])
        self.assertFalse(score(c, {**ok, "lines": lines[::-1]})["passed"])
        self.assertFalse(score(c, {**ok, "lines": [lines[0].replace("8,782", "8,781"), lines[1]]})["passed"])

    @unittest.skipUnless(TestClient, "requires web/test extras")
    def test_public_sample_through_actual_chat_endpoint(self):
        examples = (
            ("2024-12-14的步数", case(), 6803),
            ("2024-12-14 有多少浅睡", case("light_sleep_hours"), 217),
            ("2024-12-14 快速眼动睡眠有多久", case("rem_sleep_hours"), 91),
            ("12月8日至14日哪天步数最高", case("steps", "argmax", 8), 12065),
            ("12月8日至14日静息心率高于65次/分的天数",
             case("resting_hr_bpm", "count_if", 8, threshold=65, relation="gt"), 2),
        )
        with TestClient(create_app()) as client:
            for text, c, value in examples:
                reply = client.post("/api/qibu/chat", json={"session_id": str(uuid4()), "message": text}).json()
                result = score(c, reply)
                self.assertTrue(result["passed"], json.dumps(result, ensure_ascii=False))
                self.assertEqual(result["actual"], value)
