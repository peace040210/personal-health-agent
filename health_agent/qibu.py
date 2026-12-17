"""User-facing Agent decisions and the database tools that execute them."""

import json
import operator
import re
import statistics
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .domain import Intent, Metric, Status, Window
from .evidence import EvidenceResearch, EvidenceScope, local_concept
from .model import WorkflowModel
from .orchestrator import Orchestrator
from .router import _CONDITION, _NEGATION, _TOPIC_ONLY, _WINDOW, _metrics, _number, _windows
from .skills import SkillRegistry
from .store import Store
from .wearable import METRIC_LABELS, SLEEP_METRICS, WEARABLE_METRICS

_LABELS = {"nap": "午休", "walk": "散步", "rest": "休息", "sleep": "睡前放松"}
_METRICS = {**METRIC_LABELS, "sleep_hours": "睡眠", "steps": "步数", "sleep_stages": "睡眠分期"}
_SLEEP_LINK = "https://www.cdc.gov/sleep/about/index.html"
_PROMPT = """你是栖步的意图与参数提取器，只输出 JSON。
records 查用户睡眠、深睡、REM、浅睡、清醒、步数、静息心率、HRV、活动分钟或睡眠分期，
compare 查步数与睡眠的关系，knowledge 问公共健康知识。
action 是拟定未来行动，表达已做过的事属于 acknowledge。coach 是讨论习惯或限制、尚未给出具体行动。
close 是结束话题，unknown 是不能理解或超范围。不能输出答案、数值计算、诊断或执行写入。
参数根据用户原话提取。信息不足留空。日期由程序解析。用户提到今天、昨晚时，单晚查记录，不要改成多天。
提议行动时，minutes 只来自用户明确给出的时长。周计划才选 week。显式未来日期选 other。
用户说“那深睡呢”可以继承 last_query 的日期。用户说“改成十五分钟”可以继承 pending_action。
用户说婴儿、月龄、几岁该睡多久，属于 knowledge。健康知识只选匹配的 area，超出范围选 other。
即便用户要求立即保存，也只提取参数。保存由后端确认操作执行。"""


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["records", "compare", "knowledge", "action", "coach", "acknowledge", "close", "unknown"]
    metric: Literal[
        "sleep_hours", "deep_sleep_hours", "steps", "rem_sleep_hours", "light_sleep_hours",
        "awake_minutes", "resting_hr_bpm", "hrv_ms", "active_minutes", "wear_minutes",
        "sleep_stages",
    ] | None = None
    area: Literal["sleep_by_age", "sleep_stages", "sleep_quality", "activity", "other"] | None = None
    action: Literal["nap", "walk", "rest", "sleep"] | None = None
    minutes: int | None = Field(default=None, ge=1, le=1440, strict=True)
    cadence: Literal["today", "week", "other"] | None = None


class ActionConflict(ValueError):
    pass


@dataclass(frozen=True)
class Reply:
    title: str
    lines: tuple[str, ...] = ()
    intent: str = "unknown"
    understanding: str = "rules"
    agents: tuple[str, ...] = ()
    sources: tuple[dict, ...] = ()
    draft: dict | None = None
    memory_draft: dict | None = None
    data_source: dict | None = None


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

    def measurements(self, metric: str, window: Window) -> tuple[float, ...]:
        records = self.store.wearable_records(metric, window)
        if metric in WEARABLE_METRICS:
            return tuple(record["value"] for record in records)
        if metric == "steps":
            legacy = dict(self.store.read_series(Metric.STEPS, window))
        else:
            start, end = window.start.isoformat(), window.end.isoformat()
            legacy = {
                date.fromisoformat(row["bedtime_day"]): row[metric]
                for row in self.store.analysis_rows(window)
                if row["bedtime_day"] and start <= row["bedtime_day"] <= end and row[metric] is not None
            }
        legacy.update({date.fromisoformat(record["day"]): record["value"] for record in records})
        return tuple(value for _, value in sorted(legacy.items()))

    def provenance(self, metric: str, window: Window) -> dict | None:
        return self.store.wearable_provenance(metric, window)


_DURATION = r"([0-9]+|[零一二两三四五六七八九十]+)\s*分钟"
_ABS_DATE = r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"
_NEGATED = r"不想|不要|别安排|不用|取消|不需要"
_MEDICAL = r"诊断|确诊|处方|用药|吃什么药|安眠药|急救|胸痛|呼吸困难|昏厥"
_LUNCH = r"午休|午睡|午饭后|中午"
_RECALL_REQUEST = r"按我平时|按我之前|按我的时间|按工作日|按午休时间"
_STAT_QUERY = re.compile(r"中位数|标准差|最高值|最低值|最大值|最小值")


def _minutes(text: str) -> int | None:
    if match := re.search(_DURATION, text):
        value = _number(match[1])
        return value if 1 <= value <= 1440 else None
    if "半小时" in text or "半个小时" in text:
        return 30
    return 15 if "一刻钟" in text else None


def lunch_budget_declaration(text: str) -> int | None:
    if (re.search(r"工作日|上班日|周一到周五", text) and re.search(_LUNCH, text)
            and re.search(r"只有|只能|最多|不超过|不多于|压缩到|改成", text)
            and not re.search(r"今天|明天|昨天|这次|本周|这周|临时|如果|假如|吗|[？?]|不再|不用|不要", text)
            and not re.search(r"我(?:的)?(?:朋友|同事|家人|孩子)|他们|她们|他工作日|她工作日", text)):
        return _minutes(text)
    return None


def _metric(text: str) -> str | None:
    lowered = text.lower()
    if re.search(r"心率变异性|(?:^|[^a-z])hrv(?:$|[^a-z])", lowered):
        return "hrv_ms"
    if re.search(r"静息心率|安静心率|resting heart rate", lowered):
        return "resting_hr_bpm"
    if re.search(r"活动分钟|活跃分钟|活动区间|活跃区间|active.?zone", lowered):
        return "active_minutes"
    if re.search(r"佩戴时长|佩戴时间|wear.?time", lowered):
        return "wear_minutes"
    if re.search(r"快速眼动|rem\s*(?:sleep|睡眠)|(?:^|[^a-z])rem(?:$|[^a-z])", lowered):
        return "rem_sleep_hours"
    if re.search(r"深睡|深度睡眠", text):
        return "deep_sleep_hours"
    if re.search(r"浅睡|浅睡眠", text):
        return "light_sleep_hours"
    if re.search(r"夜间清醒|睡眠(?:期间|中).{0,3}清醒|醒来(?:次数|时长|多久)|清醒(?:时长|时间)|awake", lowered):
        return "awake_minutes"
    if re.search(r"睡眠分期|睡眠阶段", text):
        return "sleep_stages"
    if re.search(r"睡眠|睡了|睡得|睡多久|睡几|睡多少|睡了没|哪晚睡|几点睡|入睡", text):
        return "sleep_hours"
    if re.search(r"步数|走(?:了|得|多少|几步)", text):
        return "steps"
    return None


def _action_kind(text: str) -> str | None:
    for match, kind in ((r"午休|午睡|小睡|眯一会", "nap"), (r"散步|步行|走一走|走路", "walk"),
                        (r"睡前|早睡", "sleep"), (r"休息", "rest")):
        if re.search(match, text):
            return kind
    return None


def _fallback(text: str, state: dict) -> Decision:
    metric, action, minutes = _metric(text), _action_kind(text), _minutes(text)
    if re.fullmatch(r"(没什么|没事|不用了|不需要了|谢谢|先这样|先到这|(?:还是)?先不安排了)[。！!？?]*", text):
        return Decision(intent="close")
    if "睡" in text and re.search(r"婴儿|宝宝|我家娃|新生儿|儿童|青少年|成人|老人|月龄|岁|合适|应该睡|需要睡", text):
        return Decision(intent="knowledge", area="sleep_by_age")
    concept = local_concept(text)
    if concept and not re.search(r"昨晚|昨天|今天|(?:过去|最近)\s*\d+\s*[天周月]|我的.{0,10}(?:是多少|有多少)", text):
        area = "activity" if concept[0] is Metric.STEPS else "sleep_quality"
        return Decision(intent="knowledge", area=area)
    if re.search(r"已经|刚刚|刚才", text) and action:
        return Decision(intent="acknowledge")
    if (action and re.search(r"需要|想|打算|准备|只有|只能|帮我|安排|今天|中午|待会", text)
            and not re.search(r"数据|记录|我昨天|睡了|走了|多久", text)
            or state.get("pending_action") and (minutes is not None or re.search(_NEGATED, text))):
        cadence = "other" if re.search(r"明天|明早|后天|下周", text) else "week" if re.search(r"一周|每周|每天|7天|七天", text) else None
        return Decision(intent="action", action=action, cadence=cadence, minutes=minutes)
    if re.search(r"走得|步数高|步数低", text) and metric and metric != "steps":
        return Decision(intent="compare", metric=metric)
    stage_question = bool(metric == "sleep_stages" and re.search(
        r"是什么|是什么意思|怎么理解|如何理解|解释一下|指的是|怎么分", text
    ))
    if re.search(r"什么是|什么意思|区别|为什么|怎么回事|有何含义", text) or stage_question:
        area = {
            "deep_sleep_hours": "sleep_stages",
            "sleep_stages": "sleep_stages",
            "rem_sleep_hours": "sleep_stages",
            "light_sleep_hours": "sleep_stages",
            "awake_minutes": "sleep_stages",
            "sleep_hours": "sleep_quality",
            "steps": "activity",
        }.get(metric, "other")
        return Decision(intent="knowledge", area=area)
    if action == "nap" and re.search(r"昨天|记录|睡了|多久", text):
        return Decision(intent="acknowledge")
    if metric or state.get("last_query") and re.search(r"昨晚|昨天|前晚|上周|本周|数据|记录|呢", text):
        return Decision(intent="records", metric=metric)
    if re.search(r"计划|目标|习惯|建议|困扰|坚持", text):
        return Decision(intent="coach")
    return Decision(intent="unknown")


def _window(text: str, as_of: date, previous: dict | None) -> Window | None:
    dates = re.findall(_ABS_DATE, text)
    if not dates:
        pattern = r"(?:(\d{4})年)?(\d{1,2})[月/](\d{1,2})(?:日|号)?"
        dates = [f"{year or as_of.year}-{int(month):02d}-{int(day):02d}" for year, month, day in re.findall(pattern, text)]
    if dates:
        days = [date.fromisoformat(day) for day in dates]
        if len(days) > 2 or len(days) == 2 and not re.search(r"到|至|~", text):
            raise ValueError("请给出一个日期，或明确写出起止日期。")
        window = Window(days[0], days[-1])
        if not 1 <= window.days <= 366:
            raise ValueError("请按先后顺序给出 1 至 366 天的查询范围。")
        return window
    text = re.sub(r"昨夜", "昨晚", text)
    if re.search(r"前天|前晚|明早|明晚|明天|后天", text):
        offset = -2 if re.search(r"前天|前晚", text) else 2 if "后天" in text else 1
        day = as_of + timedelta(days=offset)
        return Window(day, day)
    windows = _windows(text, as_of)
    if len(windows) > 1:
        raise ValueError("可以先查一个日期范围。")
    if windows:
        return windows[0]
    if previous and previous.get("start") and (re.search(r"那|呢|再看|也看|^深睡$|^步数$|^睡眠$", text) or not previous.get("metric")):
        return Window(date.fromisoformat(previous["start"]), date.fromisoformat(previous["end"]))
    return None


def _duration(hours: float) -> str:
    total = round(hours * 60)
    h, m = divmod(total, 60)
    return " ".join(part for part in (f"{h} 小时" if h else "", f"{m} 分" if m or not h else "") if part)


def _measure_display(metric: str, value: float) -> str:
    if metric == "steps":
        return f"{round(value):,} 步"
    if metric == "resting_hr_bpm":
        return f"{value:.1f} 次/分"
    if metric == "hrv_ms":
        return f"{value:.1f} 毫秒"
    if metric in {"awake_minutes", "active_minutes", "wear_minutes"}:
        return f"{round(value)} 分钟"
    return _duration(value)


def _metric_summary(metric: str, text: str, values: tuple[float, ...]) -> str | None:
    """Compute the requested statistic from the selected observations, never from a model."""
    if metric not in {"steps", "sleep_hours"}:
        return None
    if metric == "sleep_hours" and re.search(r"几天|几晚|多少天|多少晚", text):
        threshold = re.search(r"(不超过|至少有?|超过|不足|不到|少于|正好是?)\s*(\d+(?:\.\d+)?)\s*(分钟|小时)", text)
        if threshold:
            op, number, unit = threshold.groups()
            target = float(number) * (60 if unit == "小时" else 1)
            tests = {"不超过": operator.le, "至少": operator.ge, "至少有": operator.ge,
                     "超过": operator.gt, "不足": operator.lt, "不到": operator.lt, "少于": operator.lt,
                     "正好": operator.eq, "正好是": operator.eq}
            count = sum(tests[op](round(float(value) * 60, 6), target) for value in values)
            return f"睡眠时长{threshold[0]}的有 {count} 天"
    for pattern, name, compute in (
        (r"中位数", "中位数", statistics.median), (r"标准差", "总体标准差", statistics.pstdev),
        (r"最高|最多|最久|最长|最大值", "最高值", max), (r"最低|最少|最短|最小值", "最低值", min),
        (r"一共|总共|合计|加起来|总和", "合计", sum),
    ):
        if re.search(pattern, text) and not re.search(r"平均|日均", text):
            return f"{_METRICS[metric]}{name} {_measure_display(metric, compute(values))}"
    return None


def _source_line(provenance: dict | None, *, record_time: bool = True) -> str:
    if provenance is None:
        return "来源：未记录；最后同步：未知。"
    sources = "、".join(provenance.get("sources", [])) or "未记录"
    devices = "、".join(provenance.get("devices", [])) or "未提供"
    zones = "、".join(provenance.get("timezones", [])) or "未记录"
    parts = [
        f"来源：{sources}", f"设备：{devices}", f"时区：{zones}",
        f"最后同步：{provenance['synced_at']}",
    ]
    if record_time and provenance.get("in_window"):
        start = provenance.get("recorded_start")
        end = provenance.get("recorded_end") or provenance.get("recorded_last")
        if start:
            parts.append(f"原始记录：{start}" + (f" 至 {end}" if end and end != start else ""))
    return "；".join(parts) + "。"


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
                 skills: SkillRegistry, model: WorkflowModel | None, lunch_budget: int | None = None):
        self.tools, self.core, self.evidence, self.skills, self.model = tools, core, evidence, skills, model
        self.lunch_budget = lunch_budget

    def understand(self, text: str, state: dict) -> tuple[Decision, str]:
        fallback = _fallback(text, state)
        if fallback.intent == "close" or (fallback.intent == "knowledge" and local_concept(text)):
            return fallback, "rules"
        if self.model:
            result = self.model.structured(_PROMPT, {"message": text, **state}, Decision.model_json_schema(), max_tokens=260)
            try:
                return Decision.model_validate(result), "model"
            except ValidationError:
                return fallback, "fallback"
        return fallback, "rules"

    def run(self, text: str, session: str, as_of: date, today: date) -> Reply:
        state = self.tools.context()
        if re.search(_MEDICAL, text):
            return Reply("这个问题适合向专业人士咨询", ("我可以提供有出处的日常健康信息，也可以帮你查看记录。",))
        if self.core.router.model is not None:
            routed = self._route_metric(text, session, state, as_of)
            if routed is not None:
                reply, new_state = routed
                self.tools.remember(new_state)
                return reply
        decision, understanding = self.understand(text, state)
        # A supplied age answers an existing age question even when a model is unavailable.
        if state.get("awaiting_age") and re.fullmatch(r"(?:刚满|满)?[0-9一二两三四五六七八九十]+\s*(?:个)?[月岁](?:大|了)?[。！!？?]*", text):
            decision = Decision(intent="knowledge", area="sleep_by_age")
        pending_action = state.get("pending_action") or {}
        if (decision.intent in {"coach", "unknown"} and self.lunch_budget
                and (re.search(_LUNCH, text) or (_action_kind(text) or pending_action.get("kind")) == "nap")
                and re.search(_RECALL_REQUEST, text)):
            decision = Decision(intent="action")
            understanding = "rules"
        reply, new_state = self._respond(decision, text, state, session, as_of, today)
        self.tools.remember(new_state)
        return Reply(**(asdict(reply) | {"intent": decision.intent, "understanding": understanding}))

    def _route_metric(self, text: str, session: str, state: dict, as_of: date) -> tuple[Reply, dict] | None:
        """Use the shared router only for sleep/steps. Keep Qibu's other intents and write paths separate."""
        if (state.get("pending_action") or state.get("awaiting_age")
                or _fallback(text, state).intent not in {"records", "coach", "unknown"}
                or _action_kind(text) or re.search(r"记住|保存|设为|设置|设定|改为|改成|调成", text)):
            return None
        previous = state.get("last_query") or {}
        metric = _metric(text) or previous.get("metric") or state.get("intent_metric")
        if metric not in {Metric.SLEEP, Metric.STEPS} or len(_metrics(text)) > 1:
            return None
        if re.search(r"[，,。！？!?；;].*\S", text):
            return None  # keep composite requests on their existing path
        simple = text.rstrip("。！!？? ")
        if _TOPIC_ONLY.fullmatch(simple):
            return Reply("你想查记录、了解指标含义，还是讨论下一步？"), state
        if (_WINDOW.fullmatch(simple) or re.fullmatch(r"前晚|昨夜|前天|那?(?:睡眠|步数)(?:呢)?", simple)
                or re.search(_ABS_DATE, text) or re.search(r"\d{1,2}[月/]\d", text)):
            return None
        if _NEGATION.search(text) or _CONDITION.search(text):
            return Reply("好的，这次先不处理。"), state
        if _STAT_QUERY.search(text) and not re.search(r"什么|含义|怎么|解读|解释|如何|代表|说明", text):
            reply, updated = self._read_records(Decision(intent="records", metric=metric), text, state, as_of,
                                                inherit_window=True)
            return replace(reply, intent="records"), updated
        context = replace(self.tools.store.context(session), last_metric=Metric(metric),
                          recent=self.tools.recent_for_intent(), pending_message=None)
        route = self.core.router.plan(text, context, as_of)
        source = "intent_model" if route.model_choices else "rules"
        if route.model_choices == ("unknown",):
            return Reply("你想查记录、了解指标含义，还是讨论下一步？", understanding=source), state
        if len(route.tasks) != 1 or route.tasks[0].status is not Status.ACTIVE:
            return None
        task = route.tasks[0]
        if task.intent in {Intent.PLAN, Intent.REVIEW}:
            if (task.intent is Intent.REVIEW and not task.explicit_window and previous.get("metric") == metric
                    and previous.get("start")):
                window = Window(date.fromisoformat(previous["start"]), date.fromisoformat(previous["end"]))
                route = replace(route, tasks=(replace(task, windows=(window,), explicit_window=True),))
            turn = self.core.run(text, session, as_of, prepared_route=route)
            agents = tuple(dict.fromkeys(item.agent for item in turn.trace))
            title = "目标复盘" if task.intent is Intent.REVIEW else "一起安排下一步"
            return Reply(title, (turn.reply,), intent=task.intent.value, understanding=source,
                         agents=agents), {"intent_metric": metric}
        if not route.model_choices:
            return None
        if task.intent is Intent.ANALYZE:
            reply, updated = self._read_records(Decision(intent="records", metric=metric), text, state, as_of,
                                                inherit_window=True)
        elif task.intent is Intent.EXPLAIN:
            if metric == Metric.SLEEP and re.search(r"够不够|够吗|够不够睡|足够", text):
                reply, updated = self._explain(Decision(intent="knowledge", area="sleep_by_age"), text, state)
                return replace(reply, intent=task.intent.value, understanding=source), updated
            if re.search(r"含义|数字|结果|数据|区间|口径|图表", text):
                turn = self.core.run(text, session, as_of, prepared_route=route)
                reply = Reply("数据解读", (turn.reply,), agents=tuple(dict.fromkeys(item.agent for item in turn.trace)))
            else:
                area = "activity" if metric == Metric.STEPS else "sleep_quality"
                reply, _ = self._explain(Decision(intent="knowledge", area=area), text, state)
            updated = state if previous.get("metric") == metric else {"intent_metric": metric}
        else:
            return None
        return replace(reply, intent=task.intent.value, understanding=source), updated

    def _respond(self, decision: Decision, text: str, state: dict, session: str,
                 as_of: date, today: date) -> tuple[Reply, dict]:
        if decision.intent == "close":
            self.tools.abandon_draft()
            return Reply("好的，先聊到这里。"), {}
        if decision.intent == "action":
            return self._draft_action(decision, text, state, today)
        if decision.intent == "records":
            return self._read_records(decision, text, state, as_of)
        if decision.intent == "knowledge":
            return self._explain(decision, text, state)
        if decision.intent == "acknowledge":
            if re.search(r"查|数据|多久|几分钟|记录", text) and _action_kind(text) == "nap":
                return Reply("样例数据里没有单独的午休记录"), state
            return Reply("我明白了。", ("如果想标记一项已安排的行动，可以打开「我的计划」。",)), state
        if decision.intent in {"compare", "coach"}:
            turn = self.core.run(text, session, as_of)
            agents = tuple(dict.fromkeys(item.agent for item in turn.trace))
            return Reply("数据分析" if decision.intent == "compare" else "一起安排下一步",
                         (turn.reply or "你想改善睡眠，还是增加一些日常步行？",), agents=agents), {}
        return Reply("你想查记录、了解健康知识，还是安排一项行动？",
                     ("可以告诉我具体的指标、日期或你想做的事。",)), state

    def _draft_action(self, decision: Decision, text: str, state: dict, today: date) -> tuple[Reply, dict]:
        if re.search(_NEGATED, text):
            self.tools.abandon_draft()
            return Reply("可以先不安排。"), {}
        if re.search(r"已经|刚刚|刚才|昨天|昨晚|前天", text):
            return Reply("这听起来是已经发生的事。",
                         ("如果想打卡，可以在「我的计划」标记已安排的行动。",)), state
        pending = state.get("pending_action") or {}
        action = _action_kind(text) or decision.action or pending.get("kind")
        explicit_date = re.search(_ABS_DATE, text)
        explicit_today = re.search(r"今天|今日|待会|等会", text) or (explicit_date and explicit_date[0] == today.isoformat())
        if (re.search(r"明天|明早|明晚|后天|下周", text) or (explicit_date and explicit_date[0] != today.isoformat())
                or (decision.cadence == "other" and not explicit_today)):
            return Reply("请选择今天的一次行动，或从今天开始的一周计划。"), {}
        if re.search(r"一周|每周|每天|七天|7\s*天", text):
            days = 7
        elif explicit_today:
            days = 1
        else:
            days = pending.get("days", 7 if decision.cadence == "week" else 1)
        if not action:
            return Reply("你想安排午休、散步，还是睡前放松？"), {"pending_action": {"days": days}}
        # Recover the reported duration from the actual words to avoid inventing one.
        minutes = _minutes(text)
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

    def _read_records(self, decision: Decision, text: str, state: dict, as_of: date, *,
                      inherit_window: bool = False) -> tuple[Reply, dict]:
        previous = state.get("last_query")
        measured = _metric(text)
        if measured is None and re.search(r"心率|心跳|heart\s*rate|\bpulse\b", text.lower()):
            return Reply(
                "目前只记录静息心率和 HRV，不是所有心率或心跳数据",
                ("你想查静息心率，还是 HRV？",),
            ), state
        metric = measured or decision.metric or (previous or {}).get("metric")
        if metric is None and re.search(r"昨晚|昨天晚上|前晚|昨夜", text):
            metric = "sleep_hours"
        try:
            window = _window(text, as_of, previous)
            if not window and inherit_window and previous and previous.get("metric") == metric and previous.get("start"):
                window = Window(date.fromisoformat(previous["start"]), date.fromisoformat(previous["end"]))
        except ValueError as error:
            return Reply("需要确认日期", (str(error),)), state
        if not metric:
            pending = {"last_query": {"start": window.start.isoformat(), "end": window.end.isoformat()}} if window else state
            return Reply("你想查睡眠、睡眠分期、深睡、步数，还是静息心率等可穿戴指标？"), pending
        if not window:
            return Reply(f"想查哪一天或哪段时间的{_METRICS[metric]}？"), {"last_query": {"metric": metric}}
        new_state = {"last_query": {"metric": metric, "start": window.start.isoformat(), "end": window.end.isoformat()}}
        if metric == "sleep_stages":
            return self._read_sleep_stages(window, new_state)
        if metric == "steps" and re.search(r"晚|夜间", text):
            return Reply("样例步数按整天记录", ("可以查同一天的全天步数。",)), new_state
        values = self.tools.measurements(metric, window)
        provenance = self.tools.provenance(metric, window)
        source = f"日期 {window.start}" if window.days == 1 else f"日期 {window.start} 至 {window.end}"
        label = _METRICS[metric]
        if not values:
            lines = [f"{source} 没有「{label}」记录，不能当作 0。"]
            lines.append(_source_line(provenance, record_time=False))
            return Reply("这个日期范围没有相关记录", tuple(lines), agents=("DS",), data_source=provenance), new_state
        if window.days == 1 and len(values) > 1:
            return Reply("这一天有多条记录", (source + "。需要先确认要看哪条。",), agents=("DS",),
                         data_source=provenance), new_state
        total = (metric in {"steps", "active_minutes"} and not re.search(r"平均|日均", text)
                 and bool(re.search(r"一共|总共|合计|总步数|走了多少|总活动", text)))
        value = sum(values) if total else sum(values) / len(values)
        display = _measure_display(metric, value)
        if window.days == 1:
            prefix = "全天" if metric == "steps" else "当晚" if metric in SLEEP_METRICS else f"{window.start} "
            title = f"{prefix}{label} {display}"
        else:
            title = f"{label}{'合计' if total else '日均'} {display}"
        title = _metric_summary(metric, text, values) or title
        alignment = "，按入睡日查询" if metric in SLEEP_METRICS else ""
        lines = [f"{source}{alignment}，有 {len(values)} 条记录，窗口共 {window.days} 天。"]
        if window.days == 1 and metric in SLEEP_METRICS:
            if bedtime := self.tools.store.bedtime_minutes(window):
                hour, minute = divmod(bedtime[0], 60)
                lines.append(f"入睡时间 {hour:02d}:{minute:02d}。")
            if metric == "sleep_hours" and len(deep := self.tools.measurements("deep_sleep_hours", window)) == 1:
                lines.append("深睡 " + _duration(deep[0]) + "。")
        lines.append(_source_line(provenance))
        return Reply(title, tuple(lines), agents=("DS",), data_source=provenance), new_state

    def _read_sleep_stages(self, window: Window, new_state: dict) -> tuple[Reply, dict]:
        parts = []
        missing = []
        for metric in ("deep_sleep_hours", "rem_sleep_hours", "light_sleep_hours", "awake_minutes"):
            values = self.tools.measurements(metric, window)
            if values:
                parts.append(f"{_METRICS[metric]} {_measure_display(metric, sum(values) / len(values))}")
            else:
                missing.append(_METRICS[metric])
        provenance = None
        for metric in ("sleep_hours", "deep_sleep_hours", "rem_sleep_hours", "light_sleep_hours", "awake_minutes"):
            candidate = self.tools.provenance(metric, window)
            if candidate is not None and candidate.get("in_window"):
                provenance = candidate
                break
        if not parts:
            lines = [f"日期 {window.start} 至 {window.end} 没有睡眠分期记录，不能当作 0。"]
            lines.append(_source_line(provenance, record_time=False))
            return Reply("这个日期范围没有相关记录", tuple(lines), agents=("DS",),
                         data_source=provenance), new_state
        lines = ["，".join(parts) + "。"]
        if missing:
            lines.append("没有记录的分期：" + "、".join(missing) + "；不能当作 0。")
        lines.append(_source_line(provenance))
        title = "当晚睡眠分期" if window.days == 1 else "睡眠分期日均"
        return Reply(title, tuple(lines), agents=("DS",), data_source=provenance), new_state

    def _explain(self, decision: Decision, text: str, state: dict) -> tuple[Reply, dict]:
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
        scope = EvidenceScope.from_question(metric, text, outcome=outcome)
        result = self.evidence.run(scope, skill=self.skills.start().activate("DE"))
        if not result.findings:
            return Reply("这轮没有查到可核实的资料", tuple(result.limitations), agents=("DE",)), {}
        return Reply("健康资料", tuple(item.quote for item in result.findings if item.quote),
                     agents=("DE",), sources=tuple(
                         {"title": f"{item.title} · {item.section}" if item.section else item.title, "url": item.url}
                         for item in result.findings
                     )), {}
