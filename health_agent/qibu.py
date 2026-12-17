"""User-facing Agent decisions and the database tools that execute them."""

import json
import re
import sqlite3
from dataclasses import replace
from datetime import date, timedelta
from uuid import uuid4

from .domain import BusinessIntent as Kind, Decision, Intent, Metric, Route, Status
from .evidence import EvidenceResearch, EvidenceScope
from .intent import _ABS_DATE, _DURATION, _LUNCH, _RECALL_REQUEST, _number
from .live_skills import LiveSkills
from .measurements import MeasurementReader, Reply
from .orchestrator import Orchestrator
from .skills import SkillRegistry
from .store import Store

_LABELS = {"nap": "午休", "walk": "散步", "rest": "休息", "sleep": "睡前放松"}
_SLEEP_LINK = "https://www.cdc.gov/sleep/about/index.html"


class ActionConflict(ValueError):
    pass


class QibuTools:
    """Per-session SQLite backed query state and explicit action operations."""

    def __init__(self, store: Store):
        self.store = store
        self.db = store.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS qibu_context (
                id INTEGER PRIMARY KEY CHECK (id = 1), value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS qibu_actions (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, minutes INTEGER NOT NULL,
                day TEXT NOT NULL, days INTEGER NOT NULL, state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS qibu_checkins (
                action_id TEXT NOT NULL REFERENCES qibu_actions(id), day TEXT NOT NULL,
                PRIMARY KEY (action_id, day)
            );
            CREATE TABLE IF NOT EXISTS qibu_history (
                id INTEGER PRIMARY KEY, message TEXT NOT NULL, reply TEXT NOT NULL, turn_id TEXT
            );
        """)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not any(column[1] == "turn_id" for column in self.db.execute("PRAGMA table_info(qibu_history)")):
                self.db.execute("ALTER TABLE qibu_history ADD COLUMN turn_id TEXT")
            self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS qibu_history_turn ON qibu_history(turn_id)")

    def context(self) -> dict:
        row = self.db.execute("SELECT value FROM qibu_context WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else {}

    def recent_for_intent(self) -> tuple[tuple[str, str], ...]:
        rows = self.db.execute("SELECT message, reply FROM qibu_history ORDER BY id DESC LIMIT 2").fetchall()
        return tuple((text[:80], json.loads(reply)["title"][:60]) for text, reply in reversed(rows))

    def remember(self, state: dict) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO qibu_context VALUES (1, ?)", (json.dumps(state),))

    def record(self, message: str, reply: dict, turn_id: str | None) -> None:
        with self.db:
            self.db.execute("INSERT INTO qibu_history(message, reply, turn_id) VALUES (?, ?, ?)",
                            (message, json.dumps(reply, ensure_ascii=False), turn_id))

    def previous_reply(self, message: str, turn_id: str | None) -> dict | None:
        if turn_id is None:
            return None
        row = self.db.execute("SELECT message, reply FROM qibu_history WHERE turn_id = ?", (turn_id,)).fetchone()
        if row is None:
            return None
        if row[0] != message:
            raise ActionConflict("这次重试的消息已改变，请重新发送。")
        return json.loads(row[1])

    def reply_state(self, reply: dict, today: date, memory_status: dict[str, str]) -> dict:
        if draft := reply.get("draft"):
            current = self._action(draft["id"])
            if current and (current["state"] != "draft" or current["day"] == today.isoformat()):
                reply["draft_status"] = current["state"]
            else:
                reply["draft_status"] = "expired"
        if draft := reply.get("memory_draft"):
            reply["memory_status"] = memory_status.get(draft["id"], "expired")
        return reply

    def history(self, today: date, memory_status: dict[str, str]) -> list[dict]:
        history = []
        for message, raw in self.db.execute(
                "SELECT message, reply FROM (SELECT * FROM qibu_history ORDER BY id DESC LIMIT 100) ORDER BY id"):
            history.append({"message": message, "reply": self.reply_state(json.loads(raw), today, memory_status)})
        return history

    def current_draft_id(self, today: date) -> str | None:
        row = self.db.execute("SELECT id FROM qibu_actions WHERE state = 'draft' AND day = ?",
                              (today.isoformat(),)).fetchone()
        return row[0] if row else None

    def _action(self, action_id: str) -> dict | None:
        row = self.db.execute(
            "SELECT id, kind, minutes, day, days, state FROM qibu_actions WHERE id = ?", (action_id,)
        ).fetchone()
        if not row:
            return None
        item = dict(zip(("id", "kind", "minutes", "day", "days", "state"), row))
        item["label"] = f"{_LABELS[item['kind']]} {item['minutes']} 分钟"
        item["checked"] = [day for day, in self.db.execute(
            "SELECT day FROM qibu_checkins WHERE action_id = ? ORDER BY day", (action_id,)
        )]
        return item

    def abandon_draft(self) -> None:
        with self.db:
            self.db.execute("UPDATE qibu_actions SET state = 'cancelled' WHERE state = 'draft'")

    def propose(self, kind: str, minutes: int, today: date, days: int) -> dict:
        action_id = str(uuid4())
        with self.db:
            self.db.execute("UPDATE qibu_actions SET state = 'cancelled' WHERE state = 'draft'")
            self.db.execute("INSERT INTO qibu_actions VALUES (?, ?, ?, ?, ?, 'draft')",
                            (action_id, kind, minutes, today.isoformat(), days))
        return self._action(action_id)

    def actions(self, today: date) -> list[dict]:
        ids = [item[0] for item in self.db.execute("""
            SELECT id FROM qibu_actions WHERE state = 'active'
            AND day <= ? AND date(day, '+' || (days - 1) || ' days') >= ? ORDER BY rowid
        """, (today.isoformat(), today.isoformat()))]
        return [self._action(action_id) for action_id in ids]

    def change(self, action_id: str, operation: str, today: date, day: date | None = None) -> dict:
        item = self._action(action_id)
        if not item:
            raise LookupError("找不到这项行动。")
        start = date.fromisoformat(item["day"])
        if operation == "confirm":
            if item["state"] == "active":
                return item
            if item["state"] != "draft" or start != today:
                raise ActionConflict("这项提议已经更新或过期，请重新提议。")
            with self.db:
                self.db.execute("UPDATE qibu_actions SET state = 'active' WHERE id = ?", (action_id,))
        elif operation == "remove":
            with self.db:
                self.db.execute("UPDATE qibu_actions SET state = 'cancelled' WHERE id = ?", (action_id,))
        else:
            if (item["state"] != "active" or day is None or day > today
                    or not start <= day < start + timedelta(days=item["days"])):
                raise ActionConflict("请选择这项行动中已到达的日期。")
            with self.db:
                if operation == "complete":
                    self.db.execute("INSERT OR IGNORE INTO qibu_checkins VALUES (?, ?)", (action_id, day.isoformat()))
                else:
                    self.db.execute("DELETE FROM qibu_checkins WHERE action_id = ? AND day = ?", (action_id, day.isoformat()))
        return self._action(action_id)


def _age_guidance(text: str) -> tuple[str, ...] | None:
    if match := re.search(r"([0-9]+|[一二两三四五六七八九十]+)\s*(?:个)?\s*(月|岁)", text):
        number = _number(match[1])
        if match[2] == "月" and number <= 12:
            return ("0–3 个月每天 14–17 小时。",) if number < 4 else ("4–12 个月每天 12–16 小时，含小睡。",)
        years = number if match[2] == "岁" else number // 12
        ranges = ((2, "11–14 小时，含小睡"), (5, "10–13 小时，含小睡"), (12, "9–12 小时"),
                  (17, "8–10 小时"), (60, "至少 7 小时"), (64, "7–9 小时"), (120, "7–8 小时"))
        return next(((f"{years} 岁每天建议睡 {hours}。",) for bound, hours in ranges if 1 <= years <= bound), None)
    if re.search(r"婴儿|宝宝|新生儿", text):
        return ("0–3 个月每天 14–17 小时。", "4–12 个月每天 12–16 小时，含小睡。", "宝宝几个月大？")
    return None


class QibuAgent:
    def __init__(self, tools: QibuTools, core: Orchestrator, evidence: EvidenceResearch,
                 skills: SkillRegistry, lunch_budget: int | None = None, learning: LiveSkills | None = None):
        self.learning = learning
        self.tools, self.core, self.evidence, self.skills = tools, core, evidence, skills
        self.lunch_budget = lunch_budget

    def run(self, text: str, session: str, as_of: date, today: date) -> Reply:
        state = self.tools.context()
        context = replace(self.tools.store.context(session), recent=self.tools.recent_for_intent(),
                          last_metric=None, pending_message=state.pop("pending_query", None))
        if self.learning:
            try:
                known = self.learning.known_definition(text, self.evidence.knowledge)
            except (sqlite3.Error, ValueError):
                known = None
            if known:
                self.tools.remember({})
                return known
            if self.learning.independent_question(text):
                state.pop("last_query", None)
                state.pop("intent_metric", None)
                context = replace(context, pending_message=None, last_query=None)
        route = self.core.router.plan(text, context, as_of, state=state)
        if self.learning:
            try:
                route, recovered = self.learning.adapt(route, text, self.evidence)
            except (sqlite3.Error, ValueError):
                self.learning.note = "未能核实本地资料，保留原处理方式。"
                recovered = None
            if recovered:
                self.tools.remember({})
                return recovered
        # Re-prompting for explicit confirmation preserves the proposal. Other turns discard it.
        decision = route.decision
        if decision.operation != "repeat_confirmation":
            state.pop("pending_goal", None)
        reply, updated = self._respond(route, text, state, session, as_of, today)
        if route.pending_message and decision.operation == "clarify_metric":
            updated = {**updated, "pending_query": route.pending_message}
        self.tools.remember(updated)
        return replace(reply, intent=decision.intent.value, understanding=decision.source, decision=decision)

    def _respond(self, route: Route, text: str, state: dict, session: str, as_of: date,
                 today: date) -> tuple[Reply, dict]:
        d = route.decision
        if d.operation == "medical":
            return Reply("这个问题适合向专业人士咨询", ("我可以提供有出处的日常健康信息，也可以帮你查看记录。",)), state
        if d.operation == "close":
            self.tools.abandon_draft()
            return Reply("好的，先聊到这里。"), {}
        if d.operation == "clarify_metric" and not route.pending_message:
            return Reply("目前只记录静息心率和 HRV，不是所有心率或心跳数据", (route.clarification,)), state
        if d.operation == "clarify_date":
            return Reply("需要确认日期", (route.clarification,)), state
        if d.operation == "acknowledge":
            if re.search(r"查|数据|多久|几分钟|记录", text) and d.action == "nap":
                return Reply("样例数据里没有单独的午休记录"), state
            return Reply("我明白了。", ("如果想标记一项已安排的行动，可以打开「我的计划」。",)), state
        if d.operation == "draft_action" and d.status != Status.DEFERRED:
            return self._draft_action(d, text, state, today)
        if d.status == Status.DEFERRED:
            return Reply("好的，这次先不处理。"), state
        if d.intent is Kind.UNKNOWN or d.status != Status.ACTIVE:
            return Reply(route.clarification or "你想查记录、了解健康知识，还是安排一项行动？"), state
        if d.intent is Kind.MEMORY:
            return Reply(f"记住工作日午休最多 {d.minutes} 分钟？",
                         ("确认后，之后的会话可以用这个限制安排午休或午间行动。",)), state
        active = [task for task in route.tasks if task.status is Status.ACTIVE]
        writes = [task for task in active if task.intent is Intent.SET_GOAL]
        if writes:
            if len(active) != 1 or writes[0].target is None:
                return Reply("请单独说明要设置的指标、数值和单位。"), state
            if d.operation != "confirm_goal":
                goal = writes[0]
                metric = goal.metrics[0]
                pending = {"metric": metric.value, "target": goal.target}
                return Reply(f"把{metric.label}目标设为每天 {goal.target:g} {metric.unit}？",
                             ("回复“确认设置”后保存，其他回复将取消本次设置。",)), {"pending_goal": pending}
        if len(active) <= 1 and len(d.metrics) <= 1 and (
                d.intent in {Kind.QUERY, Kind.ANALYZE} or d.comparison):
            return MeasurementReader(self.tools.store).read(d, text)
        if len(active) <= 1 and (d.intent is Kind.KNOWLEDGE or (d.intent is Kind.EXPLAIN and d.area)):
            if active and active[0].evidence_joint:
                return self._explain(d, active[0].evidence_question or text, state, joint=True)
            return self._explain(d, text, state)
        # The route is also used for compound requests. No second call to a classifier.
        turn = self.core.run(text, session, as_of, prepared_route=route)
        agents = tuple(dict.fromkeys(item.agent for item in turn.trace))
        title = {Kind.MANAGE: "目标设置", Kind.REVIEW: "目标复盘", Kind.PLAN: "一起安排下一步",
                 Kind.EXPLAIN: "数据解读"}.get(d.intent, "数据分析")
        updated = state if d.intent == Kind.EXPLAIN else {"intent_metric": d.metric}
        return Reply(title, (turn.reply or "请再具体说一下你的需求。",), agents=agents), updated

    def _draft_action(self, decision: Decision, text: str, state: dict, today: date) -> tuple[Reply, dict]:
        if decision.status == Status.NEGATED:
            self.tools.abandon_draft()
            return Reply("可以先不安排。"), {}
        if re.search(r"已经|刚刚|刚才|昨天|昨晚|前天", text):
            return Reply("这听起来是已经发生的事。",
                         ("如果想打卡，可以在「我的计划」标记已安排的行动。",)), state
        pending = state.get("pending_action") or {}
        action = decision.action
        explicit_date = re.search(_ABS_DATE, text)
        explicit_today = re.search(r"今天|今日|待会|等会", text) or (explicit_date and explicit_date[0] == today.isoformat())
        if (re.search(r"明天|明早|明晚|后天|下周", text) or (explicit_date and explicit_date[0] != today.isoformat())):
            return Reply("请选择今天的一次行动，或从今天开始的一周计划。"), {}
        if re.search(r"一周|每周|每天|七天|7\s*天", text):
            days = 7
        elif explicit_today:
            days = 1
        else:
            days = pending.get("days", 1)
        if not action:
            return Reply("你想安排午休、散步，还是睡前放松？"), {"pending_action": {"days": days}}
        # Recover the reported duration from the actual words to avoid inventing one.
        minutes = decision.minutes
        recalled = False
        lunch_context = re.search(_LUNCH, text) or (action == "nap" and re.search(_RECALL_REQUEST, text))
        if (minutes is None and not re.search(_DURATION, text) and self.lunch_budget
                and action in {"nap", "walk", "rest"} and days == 1 and today.weekday() < 5 and lunch_context):
            minutes, recalled = self.lunch_budget, True
        if not minutes:
            self.tools.abandon_draft()
            return Reply(f"想安排几分钟{_LABELS[action]}？"), {"pending_action": {"kind": action, "days": days}}
        draft = self.tools.propose(action, minutes, today, days)
        label = "一周计划" if days == 7 else "今日行动"
        details = ("已使用你确认过的工作日午休时间限制。",) if recalled else ()
        return Reply(f"{_LABELS[action]} {minutes} 分钟", (*details, f"确认后加入{label}。"), agents=("HC",), draft=draft), {
            "pending_action": {"kind": action, "days": days},
        }

    def _explain(self, decision: Decision, text: str, state: dict, *, joint: bool = False) -> tuple[Reply, dict]:
        if decision.area == "sleep_by_age":
            lines = _age_guidance(text)
            if lines is None:
                return Reply("你问的是几个月或几岁的人？"), {"awaiting_age": True}
            return Reply("按年龄的睡眠时长建议", lines, agents=("DE",),
                         sources=({"title": "CDC 睡眠时长建议", "url": _SLEEP_LINK},)), {
                "awaiting_age": len(lines) > 1,
            }
        if decision.area not in {"sleep_stages", "sleep_quality", "activity"}:
            return Reply("这个问题缺少可核实的资料",
                         ("可以具体说说你想了解的是睡眠时长、睡眠分期还是日常活动。",)), {}
        metric = Metric.STEPS if decision.area == "activity" else Metric.SLEEP
        outcome = "deep_sleep_hours" if decision.area == "sleep_stages" else None
        scope = EvidenceScope.from_question(metric, text, joint=joint, outcome=outcome)
        result = self.evidence.run(scope, skill=self.skills.start().activate("DE"))
        if not result.findings:
            return Reply("这轮没有查到可核实的资料", tuple(result.limitations), agents=("DE",)), {}
        if joint:
            label = "深睡时长" if scope.outcome == "deep_sleep_hours" else "总睡眠时长"
            lines, sources = [], []
            for i, item in enumerate(result.findings, 1):
                fit = {"direct": "直接匹配", "context": "背景资料", "population": "群体统计"}[item.fit]
                title = f"{item.title} · {item.section}" if item.section else item.title
                sources.append({"title": f"[{i}] {title}", "url": item.url})
                lines.append(f"[{i}] {fit}（{item.source}）「{item.quote}」")
                if item.scope_notes:
                    lines.append("，".join(item.scope_notes))
            return Reply(f"每日步数与当晚{label}", (*lines, *result.limitations),
                         agents=("DE",), sources=tuple(sources)), {}
        return Reply("健康资料", tuple(item.quote for item in result.findings if item.quote),
                     agents=("DE",), sources=tuple(
                         {"title": f"{item.title} · {item.section}" if item.section else item.title, "url": item.url}
                         for item in result.findings
                     )), {}
