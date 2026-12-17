"""End-to-end tests for the Qibu opt-in, correction and verified read-only skill path."""

import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

if TestClient is not None:
    from health_agent.web import WebConfig, create_app


QUESTION = "从2024-01-06开始的7天里，哪天我的深睡时长最长？具体是多少？"
CORRECTION = "2024-01-06至2024-01-12深睡哪天最高"
SHIFTED = QUESTION.replace("01-06", "01-13")
# The public demo CSV has 74 minutes on Jan 9 and 81 minutes on Jan 14.
FIRST_ANSWER = "2024-01-09，深睡最高值 1 小时 14 分"
NEXT_ANSWER = "2024-01-14，深睡最高值 1 小时 21 分"


class FakeModel:
    """The test double supplies only a program. The application must compute the answer."""

    MODEL = "offline-test-model"

    def __init__(self):
        self.payloads = []
        self.override = {}
        self.error = None
        self.before_return = None

    def structured(self, system, payload, schema, *, max_tokens):
        self.payloads.append(deepcopy(payload))
        if self.before_return:
            self.before_return()
        if self.error:
            raise self.error
        program = dict(
            name="连续一周内的最长时长",
            diagnosis="原查询未区分深睡和总睡眠。",
            instructions="从起点连续查询七天，取指定指标的最大值和对应日期。",
            pattern=payload["failed_pattern"], metric="M", operation="argmax",
            windows=["D:D+6"], predicate="",
        )
        if not payload["detected_metric"]:
            program.update(name="个人步数说法", diagnosis="指标名称不明确。",
                           instructions="查询这个时段的步数。", metric="steps",
                           operation="value", windows=["D:Z"])
        elif payload["quantity_unit"]:
            program.update(name="统计达标天数", diagnosis="比较条件与纠正不一致。",
                           instructions="按纠正后的比较条件统计天数。",
                           operation="count_if", windows=["D:Z"], predicate="至少")
        return program | self.override


@unittest.skipUnless(TestClient is not None, "requires web and test extras")
class AIFeedbackTest(unittest.TestCase):
    base = "/api/qibu/"

    def setUp(self):
        self.model = FakeModel()
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.server = self.enterContext(ExitStack())
        self.start(self.model)

    def start(self, model, cookies=None, *, intent=None, online=False):
        self.server.close()
        app = create_app(WebConfig(qibu_dir=self.directory, skill_model=model, intent_model=intent,
                                   online_evidence=online))
        self.client = self.server.enter_context(TestClient(app))
        if cookies:
            self.client.cookies.update(cookies)
        self.session = str(uuid4())
        self.read("session")

    def read(self, endpoint="learning"):
        response = self.client.get(self.base + endpoint, params={"session_id": self.session})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def post(self, endpoint, **fields):
        return self.client.post(self.base + endpoint, json={"session_id": self.session, **fields})

    def ask(self, message=QUESTION, turn=None):
        response = self.post("chat", message=message, turn_id=turn or str(uuid4()))
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def change(self, operation):
        response = self.post("learning", operation=operation, version=self.read()["version"])
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def offer(self):
        turn = str(uuid4())
        reply = self.ask(turn=turn)
        self.assertEqual(reply["feedback"]["turn_id"], turn)
        self.assertNotEqual(reply["title"], FIRST_ANSWER)
        self.assertFalse(self.model.payloads)
        return turn

    def correct(self, turn):
        response = self.post("feedback", turn_id=turn, correction=CORRECTION)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["reply"]["title"], FIRST_ANSWER)
        self.assertEqual(result["learning"], self.read())
        return result["learning"]

    def test_unconfigured_server_cannot_opt_in(self):
        self.start(None)
        status = self.read()
        self.assertFalse(status["ai"]["available"] or status["ai"]["enabled"])
        response = self.post("learning", operation="enable_ai", version=status["version"])
        self.assertEqual(response.status_code, 409)
        self.assertFalse(self.read()["ai"]["enabled"])

    def test_correction_without_consent_and_explicit_opt_out_never_contact_the_model(self):
        initial = self.read()
        self.assertTrue(initial["ai"]["available"])
        self.assertEqual(initial["ai"]["model"], self.model.MODEL)
        self.assertFalse(initial["ai"]["enabled"])
        self.correct(self.offer())
        enabled = self.change("enable_ai")
        self.assertTrue(enabled["ai"]["enabled"])
        stale = self.post("learning", operation="disable_ai", version=initial["version"])
        self.assertEqual(stale.status_code, 409)
        self.assertTrue(self.read()["ai"]["enabled"])
        self.assertFalse(self.change("disable_ai")["ai"]["enabled"])
        self.ask("昨天的步子是多少")
        self.assertFalse(self.model.payloads)

    def test_explicit_feedback_updates_one_turn_and_rebinds_dates_in_a_new_chat(self):
        turn = self.offer()
        self.change("enable_ai")
        status = self.correct(turn)
        self.assertEqual(status["ai"]["latest"]["status"], "accepted")
        self.assertTrue(status["rules"] and status["can_rollback"])
        history = self.read("session")["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["reply"]["title"], FIRST_ANSWER)
        self.assertNotIn("feedback", history[0]["reply"])
        self.assertEqual(self.post("feedback", turn_id=turn, correction=CORRECTION).status_code, 409)
        self.assertEqual(self.ask(turn=turn)["title"], FIRST_ANSWER)
        self.session = str(uuid4())
        next_reply = self.ask(SHIFTED)
        self.assertEqual(next_reply["title"], NEXT_ANSWER)
        self.assertEqual(next_reply["understanding"], "deepseek_skill")
        self.assertEqual(next_reply["decision"]["windows"], [{"start": "2024-01-13", "end": "2024-01-19"}])
        self.assertEqual(len(self.model.payloads), 1)

    def test_automatic_detection_pause_and_rollback(self):
        self.change("enable_ai")
        first = self.ask()
        self.assertEqual(first["title"], FIRST_ANSWER)
        self.assertEqual(first["understanding"], "deepseek_skill")
        self.assertIsNone(self.model.payloads[0]["correction"])
        status = self.read()
        self.assertEqual(status["ai"]["latest"]["status"], "accepted")
        self.assertTrue(self.change("pause")["ai"]["enabled"])
        self.assertEqual(self.ask(SHIFTED)["title"], NEXT_ANSWER)
        rolled = self.change("rollback")
        self.assertFalse(rolled["enabled"] or rolled["rules"] or rolled["can_rollback"])
        self.assertTrue(rolled["ai"]["enabled"])
        self.session = str(uuid4())
        self.assertNotEqual(self.ask(SHIFTED)["understanding"], "deepseek_skill")
        self.assertEqual(len(self.model.payloads), 1)

    def test_unconfirmed_alias_remains_pending_and_does_not_replace_manual_repair(self):
        self.change("enable_ai")
        first = self.ask("昨天的步子是多少")
        state = self.read()
        self.assertEqual(state["ai"]["latest"]["status"], "pending")
        self.assertEqual(state["ai"]["pending"], 1)
        self.assertFalse(state["rules"] or state["can_rollback"])
        self.assertIn("steps", {item["metric"] for item in first["repair"]["options"]})
        self.assertIn("[N]", self.model.payloads[0]["failed_pattern"])
        self.assertNotIn("步子", str(self.model.payloads))
        repaired = self.post("repair", turn_id=first["repair"]["turn_id"], metric="steps")
        self.assertEqual(repaired.status_code, 200, repaired.text)
        confirmed = repaired.json()["learning"]["ai"]
        self.assertEqual(confirmed["latest"]["status"], "accepted")
        self.assertEqual(confirmed["pending"], 0)
        self.assertEqual(self.ask("前天的步子是多少")["understanding"], "deepseek_skill")
        self.change("disable_ai")
        self.session = str(uuid4())
        self.assertNotEqual(self.ask("昨天的橘子是多少")["understanding"], "deepseek_skill")
        self.assertEqual(len(self.model.payloads), 1)

    def test_learned_rule_and_diagnostics_are_isolated_by_browser(self):
        self.change("enable_ai")
        self.ask()
        self.assertTrue(self.read()["rules"])
        self.client.cookies.clear()
        self.session = str(uuid4())
        self.assertNotEqual(self.ask(SHIFTED)["understanding"], "deepseek_skill")
        state = self.read()
        self.assertFalse(state["rules"] or state["recent"] or state["ai"]["enabled"])
        self.assertNotIn("latest", state["ai"])
        self.assertEqual(len(self.model.payloads), 1)

    def test_verified_program_runs_after_restart_without_a_model(self):
        self.change("enable_ai")
        self.ask()
        self.change("disable_ai")
        self.start(None, cookies=dict(self.client.cookies))
        reply = self.ask(SHIFTED)
        self.assertEqual(reply["understanding"], "deepseek_skill")
        self.assertEqual(reply["title"], NEXT_ANSWER)
        self.assertFalse(self.read()["ai"]["available"])
        self.assertEqual(len(self.model.payloads), 1)

    def test_unknown_words_are_masked_and_do_not_share_local_rules(self):
        self.change("enable_ai")
        self.ask("王小明在上海浦东新区" + QUESTION)
        payload, = self.model.payloads
        self.assertIn("[N]", payload["failed_pattern"])
        with closing(sqlite3.connect(self.directory / "account.sqlite3")) as db:
            programs = db.execute("SELECT program FROM ai_trial UNION ALL SELECT value FROM learning_rule").fetchall()
        self.assertTrue(programs)
        for word in ("王小明", "上海", "浦东", "新区"):
            self.assertNotIn(word, str((payload, self.read(), programs)))
        self.change("disable_ai")
        self.session = str(uuid4())
        self.assertEqual(self.ask("王小明在上海浦东新区" + SHIFTED)["title"], NEXT_ANSWER)
        self.assertNotEqual(self.ask("张小明在上海浦东新区" + SHIFTED)["understanding"], "deepseek_skill")
        self.assertEqual(len(self.model.payloads), 1)

    def test_threshold_is_private_and_correction_cannot_overwrite_an_explicit_comparator(self):
        # The public demo has exactly 8782 steps on Dec 13, so > and >= differ by one day.
        query = "过去7天有几天步数超过8782步"
        first = self.ask(query)
        self.assertIn("3 天", first["title"])
        self.change("enable_ai")
        result = self.post("feedback", turn_id=first["feedback"]["turn_id"],
                           correction=query.replace("超过", "至少"))
        self.assertEqual(result.status_code, 200, result.text)
        self.assertIn("4 天", result.json()["reply"]["title"])
        payload, = self.model.payloads
        self.assertIn("[Q]", payload["failed_pattern"])
        self.assertEqual(payload["quantity_unit"], "步")
        self.assertEqual(payload["correction"]["condition"], "至少")
        self.assertNotIn("8782", str(payload))
        status = result.json()["learning"]
        self.assertEqual(status["ai"]["latest"]["status"], "rejected")
        self.assertFalse(status["rules"])
        self.assertEqual(self.ask(query)["title"], first["title"])

    def test_no_raw_questions_answers_identifiers_or_dates_reach_the_model(self):
        turn = self.offer()
        original = self.read("session")["history"][0]["reply"]
        self.change("enable_ai")
        status = self.correct(turn)
        payload, = self.model.payloads
        self.assertIn("[D]", payload["failed_pattern"])
        self.assertIn("[M]", payload["failed_pattern"])
        self.assertEqual(payload["correction"]["metric"], "deep_sleep_hours")
        self.assertEqual(payload["correction"]["operation"], "argmax")
        self.assertEqual(payload["correction"]["relative_bounds"], [[0, 6]])
        outbound = json.dumps(payload, ensure_ascii=False)
        for marker in (self.session, turn, QUESTION, CORRECTION, FIRST_ANSWER, original["title"],
                       "2024-", "Google PHA", "data_source", "synced_at", "Asia/Shanghai"):
            self.assertNotIn(marker, outbound)
        for marker in (self.session, turn, QUESTION, CORRECTION, FIRST_ANSWER, "2024-01-06"):
            self.assertNotIn(marker, str(status["ai"]))

    def test_cannot_correct_another_browser_or_a_superseded_turn(self):
        turn = self.offer()
        self.change("enable_ai")
        cookies = dict(self.client.cookies)
        self.client.cookies.clear()
        self.assertEqual(self.post("feedback", turn_id=turn, correction=CORRECTION).status_code, 404)
        owner_session, self.session = self.session, str(uuid4())
        self.ask()
        self.assertFalse(self.read()["ai"]["enabled"])
        self.assertFalse(self.read()["rules"])
        self.client.cookies.clear()
        self.client.cookies.update(cookies)
        self.session = owner_session
        self.ask("昨天走了多少步")
        self.assertEqual(self.post("feedback", turn_id=turn, correction=CORRECTION).status_code, 409)
        self.assertFalse(self.model.payloads)

    def test_invalid_or_write_feedback_never_generates_a_skill_or_changes_history(self):
        turn = self.offer()
        self.change("enable_ai")
        before = self.read("session")
        for text in ("", "查" * 161):
            self.assertEqual(self.post("feedback", turn_id=turn, correction=text).status_code, 422)
        for text in ("设置步数目标为八千步", "我叫小明，请查昨天的步数"):
            with self.subTest(text=text):
                self.assertEqual(self.post("feedback", turn_id=turn, correction=text).status_code, 409)
        current = self.read("session")
        self.assertEqual(current["actions"], before["actions"])
        self.assertEqual(current["history"], before["history"])
        self.assertFalse(self.model.payloads)

    def test_model_outage_preserves_local_recalculation_and_redacts_error(self):
        turn = self.offer()
        self.change("enable_ai")
        self.model.error = TimeoutError("private-provider-error")
        state = self.correct(turn)
        self.assertEqual(state["ai"]["latest"]["status"], "failed")
        self.assertFalse(state["rules"] or state["can_rollback"])
        self.assertNotIn("private-provider-error", str((state, self.read("session"))))

    def test_generated_write_operation_cannot_modify_actions_or_be_installed(self):
        turn = self.offer()
        self.change("enable_ai")
        self.model.override = {"operation": "set_goal"}
        status = self.correct(turn)
        self.assertIn(status["ai"]["latest"]["status"], ("failed", "rejected"))
        self.assertFalse(status["rules"] or status["can_rollback"])
        self.assertEqual(self.read("session")["actions"], [])

    def test_wrong_window_is_rejected_even_when_it_has_the_same_maximum(self):
        turn = self.offer()
        self.change("enable_ai")
        self.model.override = {"windows": ["D:D+5"]}
        status = self.correct(turn)
        self.assertEqual(status["ai"]["latest"]["status"], "rejected")
        self.assertTrue(status["ai"]["latest"]["reason"])
        self.assertFalse(status["rules"] or status["can_rollback"])

    def assert_requery_only(self, correction, override, expected):
        turn = self.offer()
        self.change("enable_ai")
        self.model.override = override
        result = self.post("feedback", turn_id=turn, correction=correction)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(result.json()["reply"]["title"], expected)
        state = result.json()["learning"]
        self.assertEqual(state["ai"]["latest"]["status"], "rejected")
        self.assertFalse(state["rules"] or state["can_rollback"])
        self.change("disable_ai")
        self.assertNotEqual(self.ask(SHIFTED)["understanding"], "deepseek_skill")

    def test_correction_cannot_teach_longest_to_mean_shortest(self):
        self.assert_requery_only(CORRECTION.replace("最高", "最低"), {"operation": "argmin"},
                                 "2024-01-07，深睡最低值 48 分")

    def test_correction_cannot_teach_seven_days_to_mean_five(self):
        self.assert_requery_only(CORRECTION.replace("01-12", "01-10"), {"windows": ["D:D+4"]}, FIRST_ANSWER)

    def test_real_classifier_split_must_be_one_read_only_task_without_the_classifier(self):
        classifier = Mock()
        classifier.choose.return_value = "review_goal"
        self.start(self.model, intent=classifier)
        self.change("enable_ai")
        response = self.ask(QUESTION)
        self.assertEqual(response["title"], FIRST_ANSWER)
        self.assertEqual(response["understanding"], "deepseek_skill")
        self.assertEqual(self.model.payloads[0]["old_decision"]["operation"], "multiple")
        self.assertIsNone(self.model.payloads[0]["correction"])
        self.session = str(uuid4())
        self.assertNotEqual(self.ask(QUESTION + "再帮我复盘目标。")["understanding"], "deepseek_skill")
        self.assertEqual(len(self.model.payloads), 1)

    def test_model_cue_applies_only_when_metric_and_operation_are_independently_verified(self):
        self.model.override = {"cue": "哪天我的[M]时长最长"}
        self.change("enable_ai")
        self.ask()
        self.change("pause")
        self.session = str(uuid4())
        changed = SHIFTED.replace("开始的7天", "算起的一周")
        self.assertEqual(self.ask(changed)["title"], NEXT_ANSWER)
        self.session = str(uuid4())
        self.assertNotEqual(self.ask(changed.replace("一周", "五天"))["understanding"], "deepseek_skill")
        self.assertEqual(len(self.model.payloads), 1)

    def test_new_alias_revision_is_sent_previous_skill_and_rollback_restores_it(self):
        self.change("enable_ai")
        self.model.override = {"cue": "的[N]是多少"}
        initial = self.ask("昨天的脚力是多少")
        self.assertEqual(self.post("repair", turn_id=initial["repair"]["turn_id"], metric="steps").status_code, 200)
        self.session = str(uuid4())
        old = self.ask("前天的脚力是多少")
        self.assertEqual(old["title"], "全天步数 8,782 步")
        self.model.override = {"name": "活动时间查询", "metric": "active_minutes"}
        result = self.post("feedback", turn_id=old["feedback"]["turn_id"], correction="前天的活跃分钟是多少")
        self.assertEqual(result.status_code, 200)
        self.assertIn("修订", result.json()["reply"]["learning_note"])
        self.assertEqual(self.model.payloads[-1]["prior_skill"]["metric"], "steps")
        self.assertNotIn("脚力", str(self.model.payloads))
        self.assertEqual(len(self.read()["rules"]), 1)
        self.session = str(uuid4())
        self.assertEqual(self.ask("昨天的脚力是多少")["decision"]["metrics"], ["active_minutes"])
        self.change("rollback")
        self.session = str(uuid4())
        self.assertEqual(self.ask("昨天的脚力是多少")["title"], "全天步数 6,803 步")

    def test_closed_loop_revises_a_constant_metric_once_without_an_answer_key(self):
        self.change("enable_ai")
        self.model.before_return = lambda: setattr(self.model, "override", (
            {"metric": "deep_sleep_hours"} if len(self.model.payloads) == 1 else {}))
        result = self.ask()
        self.assertEqual(result["title"], FIRST_ANSWER)
        self.assertIn("改写", result["learning_note"])
        first, retry = self.model.payloads
        self.assertIsNone(first["correction"])
        self.assertIsNone(retry["correction"])
        self.assertIn("常量", retry["old_decision"]["validation_error"])
        self.assertEqual(retry["prior_skill"]["metric"], "deep_sleep_hours")
        self.assertNotIn("2024", str(retry))
        self.assertEqual(self.read()["ai"]["latest"]["plan"]["metric"], "M")
        self.assertEqual(self.read()["failures"], 1)

    def test_two_incorrect_plans_do_not_promote_or_loop(self):
        self.change("enable_ai")
        self.model.override = {"windows": ["D:D+4"]}
        self.ask()
        self.assertEqual(len(self.model.payloads), 2)
        self.assertEqual(self.read()["ai"]["latest"]["status"], "rejected")
        self.assertFalse(self.read()["rules"])

    def test_joint_chat_uses_a_verified_model_expansion_and_compiles_it_again_on_reuse(self):
        from health_agent.evidence_sources import EvidenceDocument, EvidenceSources
        model, source = Mock(MODEL="offline"), Mock(web_key="")
        model.structured.return_value = dict(name="补充计步表述", diagnosis="未找到时序对应的原文",
                                             instructions="补充手环计步与整夜睡眠表述",
                                             step_terms=["ambulatory step volume"], sleep_terms=["nightly sleep duration"])
        direct = EvidenceDocument("PubMed", "Synthetic study", "https://pubmed.ncbi.nlm.nih.gov/42/",
                                  "Daily steps were paired with same-night sleep duration in adults.")
        source.pubmed.side_effect = lambda q: (direct,) if "ambulatory step volume" in q else ()
        with patch.object(EvidenceSources, "from_environment", return_value=source):
            self.start(model, online=True)
        self.change("enable_ai")
        request = "查每日步数和当晚睡眠时长的研究"
        self.assertIn("直接匹配", self.ask(request)["lines"][0])
        self.assertEqual(self.read()["ai"]["latest"]["status"], "accepted")
        self.assertEqual(source.pubmed.call_count, 3)
        self.change("pause")
        self.session = str(uuid4())
        self.assertIn("直接匹配", self.ask(request)["lines"][0])
        self.assertEqual(source.pubmed.call_count, 5)
        self.assertEqual(model.structured.call_count, 1)

    def test_consent_revoked_in_second_chat_while_model_is_running(self):
        turn = self.offer()
        active = self.change("enable_ai")
        other = self.post("conversations").json()["id"]
        started, release = Event(), Event()

        def hold_model():
            started.set()
            if not release.wait(10):
                raise TimeoutError("test did not release fake model")

        self.model.before_return = hold_model
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.post, "feedback", turn_id=turn, correction=CORRECTION)
            try:
                self.assertTrue(started.wait(5))
                disabled = self.post("learning", session_id=other, operation="disable_ai", version=active["version"])
                self.assertEqual(disabled.status_code, 200, disabled.text)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=5).status_code, 409)
        state = self.read()
        self.assertFalse(state["ai"]["enabled"] or state["rules"])
        self.assertNotEqual(self.read("session")["history"][-1]["reply"]["title"], FIRST_ANSWER)
