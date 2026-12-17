"""Business intent slots shared by the user app, workbench and CLI."""
import re
from datetime import date

from .domain import BusinessIntent as Kind, Decision, Status, Window
from .periods import _ABS_DATE, _number, _window, prior_window
from .quantities import _DURATION, _NUMBER, _THRESHOLD, count_threshold

_NEGATION = re.compile(r"不是让|没想|没打算|没说要|还没决定|暂时不|不用|无需|不需要|不想|不要|不必|(?<![区差分特])别|暂不|先不|(?<!要)不(?:看|查|比较|复盘|分析|解释|改|设置|制定)")
_CONDITION = re.compile(r"如果|假如|要是|除非|^(?:若|等到|等我)|(?:以后|稍后|之后|明天|下周|下次)再")
_TOPIC_ONLY = re.compile(r"(?:我)?(?:想|打算)?(?:和你|跟你)?(?:说说?|聊聊?|谈谈?)(?:一下)?(?:我的)?(?:睡眠|步数)(?:的事|这个话题)?[吧呢]?")
_MEDICAL = r"诊断|确诊|处方|用药|吃什么药|安眠药|急救|胸痛|呼吸困难|昏厥"
_LUNCH = r"(?<![上下])午休|午睡|午饭后|中午|午间"
_RECALL_REQUEST = r"按我平时|按我之前|按我的时间|按工作日|按午休时间"


def _minutes(text: str) -> int | None:
    if (re.search(rf"(?:[负−.\-]|{_NUMBER}\s*(?:到|至|或|~))\s*{_NUMBER}\s*分钟", text)
            or len(re.findall(_DURATION + r"|半个?小时|一刻钟", text)) > 1):
        return None
    if match := re.search(_DURATION, text):
        value = _number(match[1])
        return value if 1 <= value <= 1440 else None
    if "半小时" in text or "半个小时" in text:
        return 30
    return 15 if "一刻钟" in text else None


def lunch_budget_declaration(text: str) -> int | None:
    weekday = re.search(r"工作日|上班|周一[到至]周五|周内|平日|平时", text)
    limit = re.search(r"只有|只能|最多|不超过|不多于|压缩到|改成|上限|封顶|限定|为限|仅能|预算|只留", text)
    remember = re.search(r"记[住着得下牢]|记一下|记成|保存|存.*(?:偏好|习惯)|别忘|更新偏好", text)
    if (weekday and re.search(_LUNCH, text) and (limit or remember)
            and not (_NEGATION.search(text.replace("别忘了", "").replace("别排超过", "")) or _CONDITION.search(text))
            and not re.search(r"今天|明天|昨天|这次|本周|这周|临时|吗|[？?]|不再|取消|忘掉|删除", text)
            and not re.search(r"朋友|同事|家人|孩子|他|她|别人", text)):
        return _minutes(text)
    return None


# More specific measurements take priority over a containing phrase such as
# 睡眠分期. Keep all explicit fields for multi-metric questions.
_METRIC_NAMES = {
    "hrv_ms": r"心率变异性|(?<![a-z])hrv(?![a-z])",
    "resting_hr_bpm": r"静息心率|安静心率|resting heart rate",
    "active_minutes": r"活动分钟|活跃分钟|活跃了|活动时长|活动区间|活跃区间|active.?zone",
    "wear_minutes": r"佩戴时长|佩戴时间|手表.{0,8}戴了|wear.?time",
    "rem_sleep_hours": r"快速眼动|(?<![a-z])rem(?![a-z])",
    "deep_sleep_hours": r"深睡|深度睡眠",
    "light_sleep_hours": r"浅睡|浅睡眠",
    "awake_minutes": r"夜间清醒|睡眠(?:期间|中).{0,3}清醒|醒来(?:时长|多久)|清醒的?(?:时长|时间)|awake",
    "sleep_stages": r"睡眠分期|睡眠阶段",
    "sleep_hours": r"睡眠|睡觉|睡得|睡了|睡多久|睡多长|睡着|睡不到|睡够|多睡|睡几|睡多少|哪晚睡|几点睡|入睡",
    "steps": r"步数|走路|走了|走得|走多少|走几步|走够|多走|多少步|几步|步行|[\d一二两三四五六七八九十百千万]\s*步(?!数)",
}
_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in _METRIC_NAMES.items()}


def metric_names(text: str) -> tuple[str, ...]:
    found = [name for name, pattern in _PATTERNS.items() if pattern.search(text)]
    # A wrong threshold unit (e.g. HRV 高于 50 步) is not a second data series.
    if len(found) > 1 and "steps" in found and not _PATTERNS["steps"].search(_THRESHOLD.sub("", text)):
        found.remove("steps")
    if "sleep_hours" in found and any(name in found for name in (
            "sleep_stages", "light_sleep_hours", "deep_sleep_hours", "rem_sleep_hours", "awake_minutes")):
        if not re.search(r"总睡眠|睡眠总时长|(?<!动)睡眠时长和(?!前)|和睡眠时长", text):
            found.remove("sleep_hours")
    return tuple(found)


def metric_selection(text: str) -> bool:
    selection = re.sub(r"^(?:那|就|看看?|查查?|选)?\s*(?:我的)?", "", text).rstrip("吧呢。！!？? ")
    return any(pattern.fullmatch(selection) for pattern in _PATTERNS.values())


def _action_kind(text: str) -> str | None:
    for match, kind in ((r"(?<![上中下])午休|午睡|小睡|眯一会", "nap"), (r"散步|步行|走一走|走路", "walk"),
                        (r"睡前|早睡", "sleep"), (r"休息", "rest")):
        if re.search(match, text):
            return kind
    return None


_HEART = re.compile(r"心率|心跳|heart\s*rate|\bpulse\b", re.I)
_AGE = re.compile(r"(?:刚满|满)?[0-9一二两三四五六七八九十]+\s*(?:个)?[月岁](?:大|了)?[。！!？?]*")
_STATS = (
    (r"中位数|中间值|正中间", "median"), (r"标准差", "stddev"),
    (r"最高|最多|最久|最长|最大|峰值", "max"), (r"最低|最少|最短|最小值", "min"),
    (r"趋势|走势|上升还是下降|有什么变化|有变化吗|越来越|涨还是跌", "trend"),
    (r"平均|日均|均值|每天摊|每天通常", "mean"),
    (r"一共|总共|合计|加起来|总和|总步数|累计|累加|总量|加在一起|加到一起|合在一块", "sum"),
)


def operation(text: str, metric: str | None) -> str:
    if direction := re.search(r"连续(?:几天|多少天)?(增加|上升|增长|下降|减少|降低)", text):
        return "streak_up" if direction[1] in {"增加", "上升", "增长"} else "streak_down"
    if re.search(r"几[天晚日次]|多少[天晚日次]|数一数|天数|晚数", text) and re.search(
            r"超过|过了|睡够|走够|高于|低于|至少|少于|多于|不足|不到|正好|达到|等于|大于|小于|最多", text):
        return "count_if"
    for pattern, op in _STATS:
        if re.search(pattern, text):
            if op in {"max", "min"} and re.search(r"哪(?:一)?[天晚日]|那天|几号|日期|什么时候", text):
                return "arg" + op
            return op
    return "value"


def knowledge_area(metric: str | None) -> str:
    if metric in {"deep_sleep_hours", "sleep_stages", "rem_sleep_hours", "light_sleep_hours", "awake_minutes"}:
        return "sleep_stages"
    if metric == "steps":
        return "activity"
    return "sleep_quality" if metric == "sleep_hours" else "other"


def control(text: str, state: dict) -> Decision | None:
    """Keep write proposals, confirmations and conversation controls out of classifiers."""
    if re.search(_MEDICAL, text):
        return Decision(Kind.UNKNOWN, operation="medical", status=Status.UNCERTAIN)
    if re.fullmatch(r"(没什么|没事|算了|不用了|不需要了|谢谢|先这样|先到这|(?:还是)?先不安排了)[。！!？?]*", text):
        return Decision(Kind.UNKNOWN, operation="close", status=Status.NEGATED)
    if state.get("awaiting_age") and _AGE.fullmatch(text):
        return Decision(Kind.KNOWLEDGE, ("sleep_hours",), "lookup", area="sleep_by_age")
    if ("睡" in text and not re.search(r"研究|比例|论文|人群|证据|达标|目标", text)
            and re.search(r"婴儿|宝宝|我家娃|新生儿|儿童|青少年|成人|成年人|老人|月龄|岁|小学|应该睡|需要睡|睡多久合适", text)):
        if _NEGATION.search(text) or _CONDITION.search(text):
            return None
        return Decision(Kind.KNOWLEDGE, ("sleep_hours",), "lookup", area="sleep_by_age")
    if minutes := lunch_budget_declaration(text):
        return Decision(Kind.MEMORY, operation="propose", minutes=minutes)
    pending = state.get("pending_action") or {}
    action, minutes = _action_kind(text), _minutes(text)
    if action and _CONDITION.search(text) and not re.search(r"建议|改善|怎么|如何|方案|办法", text):
        return Decision(Kind.MANAGE, operation="draft_action", status=Status.DEFERRED, action=action)
    if action and (minutes and re.search(r"已经|刚刚|刚才|刚睡|过了", text) or
                   action == "nap" and re.search(r"昨天|记录|睡了|多久", text)):
        return Decision(Kind.MANAGE, operation="acknowledge", status=Status.BACKGROUND, action=action)
    request = re.search(r"打算|准备|安排|排个(?=一周|七天|每天)|加入|待会|计划表|想(?:去)?(?:午休|午睡|散步|休息)", text)
    timed_action = minutes and re.search(r"(?:今天|今日|中午|午饭后|每天|每周|明天)|^(?:午休|午睡|散步|休息)", text)
    wants_action = (action and (timed_action or request)
                    and not re.search(r"数据|记录|我昨天|睡了|走了|多久|多少|几步|步数|达标|建议|改善|训练|损伤|受伤|膝盖|"
                                      r"怎么|如何|怎样|为什么|方法|方案|好处|目标|偏好|记住|保存|[？?]|工作日.{0,6}只有", text))
    cancelled = bool(_NEGATION.search(text) or "取消" in text)
    revision = pending and not metric_names(text) and (
        re.fullmatch(r"(?:那就|还是)?(?:改成|改为|调整为|换成|就|只要|只需|缩短到)?(?:每天)?\s*(?:" + _DURATION +
                     r"|半个?小时|一刻钟)(?:好了)?[吧。！! ]*", text) or
        cancelled and re.search(r"安排|行动|午休|散步|取消|不[想要]了", text))
    if wants_action and re.search(r"朋友|同事|别人|她|他们|家人|取消记忆", text):
        return None
    if wants_action or revision:
        status = Status.NEGATED if cancelled else Status.ACTIVE
        return Decision(Kind.MANAGE, operation="draft_action", status=status,
                        action=action or pending.get("kind"), minutes=minutes)
    return None


def reading(text: str, metric: str | None, today: date, previous: dict, source: str,
            *, analysis: bool = False) -> Decision:
    op = operation(text, metric)
    metrics = (metric,) if metric else ()
    window = _window(text, today, previous)
    threshold = None
    if op == "count_if":
        conditions = list(_THRESHOLD.finditer(text))
        if len(conditions) != 1:
            return Decision(Kind.ANALYZE, metrics, op, Status.UNCERTAIN, source=source)
        threshold = conditions[0][0]
    if op.startswith("streak_") and window and window.days == 1 and re.search(r"开始|起", text):
        if not 1 <= (today - window.start).days <= 365:
            return Decision(Kind.ANALYZE, metrics, op, Status.UNCERTAIN, windows=(window,), source=source)
        window = Window(window.start, today)
    # Carry an unfinished statistic only while the user supplies a missing slot.
    if (op == "value" and previous.get("operation") and previous.get("metric") in (None, metric)
            and (metric_selection(text) or window and not metric_names(text))):
        op, threshold = previous["operation"], previous.get("threshold")
    if op == "count_if" and metric and not count_threshold(threshold or "", metric, ()):
        return Decision(Kind.ANALYZE, metrics, op, Status.UNCERTAIN, source=source)
    if not window and previous.get("start") and previous.get("metric") == metric and (
            analysis or op != "value" or text.startswith(("那", "再", "换成"))):
        window = prior_window(previous)
    if (op == "value" and metric in ("steps", "active_minutes") and window and window.days > 1
            and re.search(r"走了多少|总活动", text)):
        op = "sum"
    kind = Kind.ANALYZE if analysis or op != "value" else Kind.QUERY
    return Decision(kind, metrics, op, windows=(window,) if window else (), source=source, threshold=threshold)


def semantic_decision(provider, text: str) -> Decision | None:
    """Optional read-only fallback. No model can supply dates, goals or writes."""
    areas = ("sleep_by_age", "sleep_stages", "sleep_quality", "activity")
    schema = {
        "type": "object", "additionalProperties": False, "required": ["intent", "area"],
        "properties": {"intent": {"enum": ["knowledge", "unknown"]}, "area": {"enum": [*areas, None]}},
    }
    try:
        result = provider.structured(
            "你是栖步的意图与参数提取器。仅在明确询问年龄与睡眠、睡眠分期、睡眠质量、日常活动知识时"
            "选择 knowledge 和对应 area，其余选择 unknown 和 null。只输出 JSON。",
            {"message": text}, schema, max_tokens=96,
        )
    except (RuntimeError, OSError, ValueError):
        return None
    if not isinstance(result, dict) or set(result) != {"intent", "area"}:
        return None
    if result["intent"] == "knowledge" and result["area"] in areas:
        metric = "steps" if result["area"] == "activity" else "sleep_hours"
        return Decision(Kind.KNOWLEDGE, (metric,), "lookup", area=result["area"], source="model")
    return None
