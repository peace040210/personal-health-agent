"""Read-only Qibu repairs. Eligible input is a single dated lookup or a term definition."""

import hashlib
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date

from .domain import BusinessIntent as Kind, Decision, Metric, Status
from .intent import _CONDITION, _MEDICAL, _NEGATION, metric_names, operation, reading
from .knowledge import KnowledgeBase
from .measurements import MeasurementReader, Reply
from .periods import _WINDOW
from .wearable import METRIC_LABELS

# Leave the calendar and statistic to the production slot reader. Only the noun varies.
_METRICS = {"steps": "步数", "sleep_hours": "睡眠时长", "deep_sleep_hours": "深睡",
            **{k: METRIC_LABELS[k] for k in ("resting_hr_bpm", "hrv_ms", "active_minutes",
                                             "wear_minutes", "light_sleep_hours", "rem_sleep_hours", "awake_minutes")}}
_LOOKUP = re.compile(
    r"(?:请|能不能)?(?:帮我)?(?:查一下|查查?|看看?|看一下|查询|统计一下|统计)?(?:我的?)?@(?:我的?|的)?"
    r"(?:平均|日均|总共|合计|最高|最低)?(?P<noun>[\u3400-\u9fff]{2,8}?)"
    r"(?:的?(?:平均值?|日均|总共|合计|最高值?|最低值?)?(?:是|有|为)?(?:多少|几次|几个|几小时|多久)|呢|记录|数据)?"
    r"[？?。！!]*"
)
_UNSAFE = re.compile(r"目标|安排|计划|修改|设置|添加|删除|确认|提醒|记住|保存|取消|复盘|建议|分析|比较|"
                     r"心率|心跳|血压|血糖|体重|病|心脏|症状|头晕|呼吸|发烧|不适|疼|痛|治疗|药|诊|达标|阈值|超过|大于|小于|低于|高于|"
                     r"和|或者|还有|同时|分别|能否|不用|不要|暂时|不是|没|别|[早午晚夜]|趋势|连续|几天")
_GENERIC = re.compile(r"(?:这些|那个|全部|所有|健康|其他|具体|个人|相关|总共|一共|合计|平均|最高|最低|总量|最多|最少|"
                      r"多少|我的?|记录|数据|情况|结果|指标|统计|查询|数值|数目|次数|是多少|小时|分钟|时间|时长|"
                      r"日期|几号|几月|星期几|周几|礼拜几|星期|日子|天气|总数|数字|数量|总计|总和|总共|最高值?|最低值?|最大值?|最小值?|中位数|均值|平均值|值|是|有|的)+")


def lookup_alias(text: str) -> str:
    windows = list(_WINDOW.finditer(text))
    if (len(windows) != 1 or metric_names(text) or _NEGATION.search(text) or _CONDITION.search(text)
            or re.search(_MEDICAL, text) or "@" in text):
        return ""
    template = _WINDOW.sub("@", text).replace(" ", "")
    match = _LOOKUP.fullmatch(template)
    if not match or _UNSAFE.search(template) or re.search("晚|夜", windows[0][0]):
        return ""
    noun = match["noun"]
    return "" if _GENERIC.fullmatch(noun) or operation(noun, None) != "value" else noun


def lookup_decision(text: str, metric: str, as_of: date) -> Decision | None:
    if metric not in _METRICS or not lookup_alias(text):
        return None
    try:
        decision = reading(text, metric, as_of, {}, "personal_skill")
    except ValueError:
        return None
    if (decision.status is not Status.ACTIVE or len(decision.windows) != 1
            or decision.operation not in {"value", "mean", "max", "min", "sum"}
            or decision.operation == "sum" and metric in ("resting_hr_bpm", "hrv_ms")):
        return None
    return decision


def available_metrics(reader: MeasurementReader, text: str, as_of: date) -> dict[str, str]:
    available = {}
    for key, label in _METRICS.items():
        decision = lookup_decision(text, key, as_of)
        if decision:
            points = reader.points(key, decision.windows[0])
            if points and len(points) == len({day for day, _ in points}):
                available[key] = label
    return available


_TERM = r"[A-Za-z][A-Za-z0-9]{1,19}(?: [A-Za-z]{1,20}){0,5}"
_DEFINITION = re.compile(rf"(?:请问)?(?:什么是\s*({_TERM})|({_TERM})\s*(?:是什么意思|是什么|是啥|什么意思|啥意思))呢?[?？。!！]*")
_PAIR = re.compile(rf"(?P<name>[\u3400-\u9fff]{{2,12}})[（(](?P<term>{_TERM})(?:[，,]\s*(?P<short>[A-Z]{{2,8}}))?"
                   r"(?:，也称[\u3400-\u9fff]{2,10})?[）)]")
_TOPIC = re.compile(r"睡眠|深睡|入睡|卧床|步数|步行|身体活动|计步|运动|睡觉")


def definition_term(text: str) -> str:
    match = _DEFINITION.fullmatch(" ".join(text.split()))
    return (match[1] or match[2]).casefold() if match else ""


@dataclass(frozen=True)
class Definition:
    key: str
    terms: tuple[str, ...]
    name: str
    reply: Reply


def verify_definition(kb: KnowledgeBase, term: str, source: str = "") -> Definition | None:
    """Find an explicit bilingual definition, rejecting ambiguous or stale source matches.

    A learned lookup requires the same source fingerprint and an unambiguous match. No cached answer,
    classifier, embedding service, network access or user-authored prompt is involved.
    """
    if not re.fullmatch(_TERM, term):
        return None
    with closing(sqlite3.connect(kb.path.as_uri() + "?mode=ro", uri=True)) as db:
        # Exact whole words, including short abbreviations. Never accept a truncated search.
        rows = db.execute("""
            SELECT s.id, s.fingerprint, s.title, s.url, p.text FROM kb_terms
            JOIN kb_passages p ON kb_terms.rowid=p.id JOIN kb_sources s ON s.id=p.source_id
            WHERE kb_terms MATCH ? LIMIT 33
        """, ('"' + term + '"',)).fetchall()
    if len(rows) > 32:
        return None
    valid = []
    for key, fingerprint, title, url, body in rows:
        if not url.startswith("https://") or not _TOPIC.search(title):
            continue
        for quote in re.findall(r"[^。！？\n]+。", body):
            if len(quote) > 180 or len(quote.split()) > 25:
                continue
            for pair in _PAIR.finditer(quote):
                name = pair["name"].split("的")[-1]
                terms = tuple(t.casefold() for t in (pair["term"], pair["short"]) if t)
                if (term not in terms or len(name) < 2 or name not in title
                        or not _TOPIC.search(name) or len(quote) - pair.end() < 5):
                    continue
                identity = hashlib.sha256((key + fingerprint + pair[0]).encode()).hexdigest()
                metric = Metric.STEPS if re.search("步数|活动|运动", name) else Metric.SLEEP
                decision = Decision(Kind.KNOWLEDGE, (metric.value,), "lookup", source="personal_skill",
                                    area="activity" if metric is Metric.STEPS else "sleep_quality")
                answer = Reply(f"资料中的{name}", (quote,), intent=decision.intent.value, decision=decision,
                               understanding=decision.source, agents=("DE",), sources=({"title": title, "url": url},))
                valid.append(Definition(identity, terms, name, answer))
    if len(valid) == 1 and (not source or valid[0].key == source):
        return valid[0]
    return None
