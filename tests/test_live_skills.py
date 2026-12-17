"""Consumer chat, persistence, ownership and failure-driven learning, without network access."""

import json
import sqlite3
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from health_agent.evidence_sources import EvidenceDocument, EvidenceSources, SourceUnavailable
from health_agent.skill_experience import pubmed_query_kind

try:
    from fastapi.testclient import TestClient
except ImportError:
    TestClient = None

if TestClient is not None:
    from health_agent.web import create_app, WebConfig


class FixtureSources:
    """Synthetic PubMed-shaped responses. Never dereference the identifiers."""
    web_key = ""

    def __init__(self):
        self.calls = []
        self.fail = False
        self.useful = True

    def pubmed(self, query):
        kind = pubmed_query_kind(query)
        self.calls.append(kind)
        if self.fail:
            raise SourceUnavailable("private-error-marker")
        deep = '"deep sleep"' in query
        if kind == "strict" and not deep:
            return ()
        if kind == "metrics" and self.useful:
            target = "deep sleep" if deep else "sleep duration"
            return (EvidenceDocument("PubMed", "Synthetic observation", "https://pubmed.ncbi.nlm.nih.gov/42/",
                                     f"Daily steps were paired with same-night {target} for each participant."),)
        return (EvidenceDocument("PubMed", "Synthetic survey", "https://pubmed.ncbi.nlm.nih.gov/43/",
                                 "We measured walking and sleep habits in adults."),)

    def medlineplus(self, query):
        return ()


@unittest.skipUnless(TestClient is not None, "requires web and test extras")
class LiveLearningTest(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.session = str(uuid4())
        self.base = "/api/qibu/"
        self.sources = FixtureSources()
        self.enterContext(patch.object(EvidenceSources, "from_environment", return_value=self.sources))
        self.start()

    def start(self, online=False):
        self.app = create_app(WebConfig(qibu_dir=self.directory, online_evidence=online))
        self.client = self.enterContext(TestClient(self.app))

    def ask(self, message, turn=None):
        q = dict(session_id=self.session, turn_id=turn or str(uuid4()), message=message)
        r = self.client.post(self.base + "chat", json=q)
        self.assertEqual(r.status_code, 200)
        return r.json()

    def status(self):
        return self.client.get(self.base + "learning", params=dict(session_id=self.session)).json()

    def change(self, operation, version):
        return self.client.post(self.base + "learning", json=dict(
            operation=operation, version=version, session_id=self.session))

    def repair(self, turn, metric="steps"):
        return self.client.post(self.base + "repair", json=dict(
            session_id=self.session, turn_id=turn, metric=metric))

    def test_readonly_correction_replays_current_calendar_then_generalizes_without_copying_values(self):
        turn = str(uuid4())
        first = self.ask("昨天的步子是多少", turn)
        self.assertIn("steps", {o["metric"] for o in first["repair"]["options"]})
        self.assertEqual(self.ask("昨天的步子是多少", turn), first)
        self.assertEqual(self.status()["failures"], 1)
        self.assertEqual(self.repair(turn, "set_goal").status_code, 409)
        fixed = self.repair(turn).json()
        self.assertEqual(fixed["reply"]["title"], "全天步数 6,803 步")
        self.assertEqual(self.repair(turn).json(), fixed)
        self.assertEqual(self.repair(turn, "sleep_hours").status_code, 409)
        self.assertEqual(self.status()["version"], 1)
        self.assertEqual(self.ask("昨天的步子是多少", turn)["title"], fixed["reply"]["title"])
        history = self.client.get(self.base + "session", params={"session_id": self.session}).json()["history"]
        self.assertEqual(len(history), 1)
        self.assertNotIn("repair", history[0]["reply"])
        cookie = dict(self.client.cookies)
        self.client.close()
        self.start()
        self.client.cookies.update(cookie)
        self.session = str(uuid4())
        self.ask("昨天的睡眠时长")
        recovered = self.ask("前天的步子是多少")
        self.assertEqual(recovered["understanding"], "personal_skill")
        self.assertEqual(recovered["title"], "全天步数 8,782 步")
        self.assertIn("8,865", self.ask("最近七天的步子平均多少")["title"])
        self.assertNotIn("learning_note", self.ask("前天的睡眠时长"))
        self.assertEqual(self.status()["failures"], 1)
        with closing(sqlite3.connect(self.directory / "account.sqlite3")) as db:
            records = str([db.execute("SELECT * FROM learning_" + table).fetchall()
                           for table in ("rule", "event", "state")])
        for fragment in ("步子", "6,803", "8,782", "2024-12-14"):
            self.assertNotIn(fragment, records)

    def test_spoken_correction_and_pause_retain_verified_skill_but_rollback_disables_learning(self):
        self.ask("查一下昨天的脚力")
        self.assertEqual(self.ask("步数")["understanding"], "user_correction")
        self.assertEqual(self.change("pause", 1).json()["enabled"], False)
        self.session = str(uuid4())
        self.assertIn("8,782", self.ask("前天的脚力是多少")["title"])
        self.assertEqual(self.ask("什么是 SE")["intent"], "unknown")
        self.assertEqual(self.change("rollback", 1).status_code, 409)
        status = self.change("rollback", 2).json()
        self.assertFalse(status["enabled"] or status["can_rollback"])
        self.session = str(uuid4())
        self.assertNotIn("repair", self.ask("昨天的脚力是多少"))
        self.assertTrue(self.change("resume", 3).json()["enabled"])
        self.assertIn("repair", self.ask("昨天的脚力是多少"))

    def test_parallel_corrections_have_one_winner_and_no_partial_history(self):
        offers = []
        for _ in range(6):
            self.session = str(uuid4())
            offered = self.ask("昨天的步子是多少")["repair"]
            offers.append(dict(session_id=self.session, turn_id=offered["turn_id"], metric="steps"))
        with ThreadPoolExecutor(max_workers=len(offers)) as workers:
            results = list(workers.map(lambda q: self.client.post(self.base + "repair", json=q), offers))
        self.assertCountEqual([r.status_code for r in results], [200, 409, 409, 409, 409, 409])
        for result, q in zip(results, offers, strict=True):
            history = self.client.get(self.base + "session", params={"session_id": q["session_id"]}).json()["history"]
            self.assertEqual("correction" in history[-1]["reply"], result.status_code == 200)
        self.assertEqual(self.status()["version"], 1)
        self.assertEqual(self.status()["failures"], len(offers))

    def test_expired_or_cross_owner_corrections_cannot_teach(self):
        turn = self.ask("昨天的步子是多少")["repair"]["turn_id"]
        device = dict(self.client.cookies)
        self.client.cookies.clear()
        self.assertEqual(self.repair(turn).status_code, 404)
        self.assertEqual(self.change("pause", 0).status_code, 404)
        session, self.session = self.session, str(uuid4())
        self.ask("昨天睡了多久")
        self.assertEqual(self.status()["failures"], 0)
        self.session = session
        self.client.cookies.update(device)
        self.ask("昨天睡了多久")
        self.assertEqual(self.repair(turn).status_code, 409)
        self.session = str(uuid4())
        next_turn = self.ask("昨天的走动量是多少")
        tid = next_turn["repair"]["turn_id"]
        self.change("pause", 0)
        self.change("resume", 1)
        self.assertEqual(self.repair(tid).status_code, 409)
        self.assertFalse(self.status()["rules"])

    def test_clarification_medical_writes_negated_and_missing_data_do_not_teach(self):
        for q in ("今天日期", "今天星期几", "今天几号", "帮我查上周的平均值", "看昨天的记录", "上周的最高值", "昨天的心跳是多少",
                  "诊断昨天的胸痛", "给我设置步数目标为八千步", "确认设置", "昨天步数是多少",
                  "查一下昨天的睡眠和步数", "不要查昨天的脚力", "2034-01-01的脚力是多少"):
            self.session = str(uuid4())
            self.assertNotIn("repair", self.ask(q), q)
        self.assertEqual(self.status()["failures"], 0)
        self.assertEqual(self.status()["version"], 0)
        self.assertFalse(self.sources.calls)

    def test_automatic_definition_after_previous_metric_rechecks_source_and_bypasses_failed_route(self):
        self.ask("昨天走了多少步")
        learned = self.ask("什么是 SE？")
        self.assertIn("睡眠效率", learned["lines"][0])
        self.assertIn("学会", learned["learning_note"])
        self.assertTrue(learned["sources"][0]["url"].startswith("https://"))
        self.session = str(uuid4())
        with patch("health_agent.router.Router.plan", side_effect=AssertionError("should reuse learned skill")):
            alias = self.ask("sleep efficiency 是什么意思")
        self.assertIn("命中", alias["learning_note"])
        self.assertEqual(alias["lines"], learned["lines"])
        self.assertEqual(self.status()["version"], 1)
        self.assertEqual(self.status()["failures"], 1)
        with closing(sqlite3.connect(self.app.state.demo.knowledge.path)) as db, db:
            db.execute("DELETE FROM kb_sources WHERE id='mesa-nsrr_ttleffsp_f1'")
        self.assertEqual(self.ask("什么是 SE")["intent"], "unknown")
        self.assertEqual(self.ask("什么是 madeupterm")["intent"], "unknown")
        self.assertEqual(self.status()["version"], 1)
        self.assertFalse(self.sources.calls)

    def test_live_pubmed_repairs_both_branches_then_reuses_them_and_rolls_back_one(self):
        self.start(online=True)
        first = "查每日步数和当晚睡眠时长的研究"
        second = "查每日步数和当晚深睡时长的研究"
        for i, question in enumerate((first, second), 1):
            self.session = str(uuid4())
            self.sources.calls.clear()
            result = self.ask(question)
            self.assertEqual(self.sources.calls, ["strict", "broader", "metrics"])
            self.assertIn("直接匹配", result["lines"][0])
            self.assertIn("不能据此判断", "".join(result["lines"]))
            self.assertIn("补查新增", result["learning_note"])
            self.assertEqual(self.status()["version"], i)
        for q in ("步数和深睡的研究有哪些", "步数和睡眠时长的研究有哪些"):
            self.session = str(uuid4())
            self.sources.calls.clear()
            self.assertIn("直接匹配", self.ask(q)["lines"][0])
            self.assertEqual(self.sources.calls, ["strict", "metrics"])
        self.assertEqual(self.status()["failures"], 2)
        self.assertEqual(len(self.change("rollback", 2).json()["rules"]), 1)
        self.sources.calls.clear()
        self.ask(second)
        self.ask(first)
        self.assertEqual(self.sources.calls, ["strict", "broader", "strict", "metrics"])
        self.client.cookies.clear()
        self.session = str(uuid4())
        self.sources.calls.clear()
        self.ask(first)
        self.assertEqual(self.sources.calls, ["strict", "broader", "metrics"])

    def test_source_outage_and_unsuccessful_probe_cannot_promote_a_rule(self):
        self.start(online=True)
        self.sources.fail = True
        self.ask("步数和睡眠有研究吗")
        self.assertEqual(self.status()["failures"], 0)
        self.assertNotIn("private-error-marker", str(self.status()))
        self.sources.fail = self.sources.useful = False
        turn = str(uuid4())
        r = self.ask("步数和睡眠有研究吗", turn)
        self.assertIn("保留原策略", r["learning_note"])
        self.assertEqual(self.ask("步数和睡眠有研究吗", turn), r)
        self.assertEqual(self.status()["failures"], 1)
        self.assertFalse(self.status()["rules"])
        self.assertEqual(self.status()["version"], 0)
