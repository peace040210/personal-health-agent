"""Business intent slots shared by the user app, workbench and CLI."""
import re
from datetime import date, timedelta

from .domain import BusinessIntent as Kind, Decision, Status, Window

_NEGATION = re.compile(r"不用|无需|不需要|不想|不要|不必|(?<![区差分特])别|暂不|先不|不(?:看|查|比较|复盘|分析|解释|改|设置|制定)")
_CONDITION = re.compile(r"如果|假如|要是|除非|^(?:若|等到|等我)|(?:以后|稍后|之后|明天|下周|下次)再")
_TOPIC_ONLY = re.compile(r"(?:我)?(?:想|打算)?(?:和你|跟你)?(?:说说?|聊聊?|谈谈?)(?:一下)?(?:我的)?(?:睡眠|步数)(?:的事|这个话题)?[吧呢]?")
_WINDOW = re.compile(r"最近(?:两|二|2)周|上上周|上周|本周|这周|这(?:两|二|2)周|(?:过去|最近)一周|上个月|(?:最近|过去|近)\s*(\d+|[一二两三四五六七八九十]+)\s*天|昨天|昨晚|今天")


def _number(text: str) -> int:
    if text.isdigit():
        return int(text)
    digits = dict(zip("一二三四五六七八九", range(1, 10))) | {"两": 2}
    if "十" in text:
        left, _, right = text.partition("十")
        return 10 * digits.get(left, 1) + digits.get(right, 0)
    return digits.get(text, 0)


def _windows(text: str, today: date) -> tuple[Window, ...]:
    monday = today - timedelta(days=today.weekday())
    windows = []
    for match in _WINDOW.finditer(text):
        token = match[0]
        if match[1]:
            days = _number(match[1])
            if not 1 <= days <= 90:
                raise ValueError("请指定 1 到 90 天的时间范围。")
            windows.append(Window(today - timedelta(days=days - 1), today))
        elif token == "上上周":
            windows.append(Window(monday - timedelta(days=14), monday - timedelta(days=8)))
        elif token == "上周":
            windows.append(Window(monday - timedelta(days=7), monday - timedelta(days=1)))
        elif token in {"本周", "这周"}:
            windows.append(Window(monday, today))
        elif token in {"过去一周", "最近一周"}:
            windows.append(Window(today - timedelta(days=6), today))
        elif token == "上个月":
            end = today.replace(day=1) - timedelta(days=1)
            windows.append(Window(end.replace(day=1), end))
        elif token.startswith("最近"):
            if re.search(r"比较|对比", text):
                windows.append(Window(today - timedelta(days=13), today - timedelta(days=7)))
                windows.append(Window(today - timedelta(days=6), today))
            else:
                windows.append(Window(today - timedelta(days=13), today))
        elif token.startswith("这"):
            windows.extend((Window(monday - timedelta(days=7), monday - timedelta(days=1)), Window(monday, today)))
        else:
            day = today if token == "今天" else today - timedelta(days=1)
            windows.append(Window(day, day))
    return tuple(sorted(set(windows), key=lambda window: (window.start, window.end)))


_DURATION = r"([0-9]+|[零一二两三四五六七八九十]+)\s*分钟"
_ABS_DATE = r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"
_MEDICAL = r"诊断|确诊|处方|用药|吃什么药|安眠药|急救|胸痛|呼吸困难|昏厥"
_LUNCH = r"午休|午睡|午饭后|中午"
_RECALL_REQUEST = r"按我平时|按我之前|按我的时间|按工作日|按午休时间"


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
            and not (_NEGATION.search(text) or _CONDITION.search(text))
            and not re.search(r"今天|明天|昨天|这次|本周|这周|临时|吗|[？?]|不再|取消", text)
            and not re.search(r"我(?:的)?(?:朋友|同事|家人|孩子)|他们|她们|他工作日|她工作日", text)):
        return _minutes(text)
    return None


# More specific measurements take priority over a containing phrase such as
# 睡眠分期. Keep all explicit fields for multi-metric questions.
_METRIC_NAMES = {
    "hrv_ms": r"心率变异性|(?<![a-z])hrv(?![a-z])",
    "resting_hr_bpm": r"静息心率|安静心率|resting heart rate",
    "active_minutes": r"活动分钟|活跃分钟|活动区间|活跃区间|active.?zone",
    "wear_minutes": r"佩戴时长|佩戴时间|wear.?time",
    "rem_sleep_hours": r"快速眼动|(?<![a-z])rem(?![a-z])",
    "deep_sleep_hours": r"深睡|深度睡眠",
    "light_sleep_hours": r"浅睡|浅睡眠",
    "awake_minutes": r"夜间清醒|睡眠(?:期间|中).{0,3}清醒|醒来(?:时长|多久)|清醒(?:时长|时间)|awake",
    "sleep_stages": r"睡眠分期|睡眠阶段",
    "sleep_hours": r"睡眠|睡觉|睡得|睡了|睡多久|睡多长|睡几|睡多少|哪晚睡|几点睡|入睡",
    "steps": r"步数|走路|走了|走得|走多少|走几步|步行|\d\s*(?:万)?步",
}
_PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in _METRIC_NAMES.items()}


def metric_names(text: str) -> tuple[str, ...]:
    found = [name for name, pattern in _PATTERNS.items() if pattern.search(text)]
    if "sleep_hours" in found and any(name in found for name in (
            "sleep_stages", "light_sleep_hours", "deep_sleep_hours", "rem_sleep_hours", "awake_minutes")):
        if not re.search(r"总睡眠|睡眠总时长|睡眠时长和|和睡眠时长", text):
            found.remove("sleep_hours")
    return tuple(found)


def metric_selection(text: str) -> bool:
    selection = re.sub(r"^(?:那|就|看看?|查查?|选)?\s*(?:我的)?", "", text).rstrip("吧呢。！!？? ")
    return any(pattern.fullmatch(selection) for pattern in _PATTERNS.values())


def _action_kind(text: str) -> str | None:
    for match, kind in ((r"午休|午睡|小睡|眯一会", "nap"), (r"散步|步行|走一走|走路", "walk"),
                        (r"睡前|早睡", "sleep"), (r"休息", "rest")):
        if re.search(match, text):
            return kind
    return None


def _window(text: str, as_of: date, previous: dict | None) -> Window | None:
    dates = re.findall(_ABS_DATE, text)
    if not dates:
        pattern = r"(?:(\d{4})年)?(\d{1,2})[月/](\d{1,2})(?:日|号)?"
        dates = [f"{year or as_of.year}-{int(month):02d}-{int(day):02d}" for year, month, day in re.findall(pattern, text)]
    if dates:
        try:
            days = [date.fromisoformat(day) for day in dates]
        except ValueError as error:
            raise ValueError("请检查日期是否有效。") from error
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


_HEART = re.compile(r"心率|心跳|heart\s*rate|\bpulse\b", re.I)
_AGE = re.compile(r"(?:刚满|满)?[0-9一二两三四五六七八九十]+\s*(?:个)?[月岁](?:大|了)?[。！!？?]*")
_THRESHOLD = re.compile(r"(不超过|至少有?|超过|不足|不到|少于|正好是?)\s*(\d+(?:\.\d+)?)\s*(分钟|小时)")
_STATS = (
    (r"中位数", "median"), (r"标准差", "stddev"),
    (r"最高|最多|最久|最长|最大值|峰值", "max"), (r"最低|最少|最短|最小值", "min"),
    (r"趋势|走势|上升还是下降|有什么变化|有变化吗", "trend"), (r"平均|日均|均值", "mean"),
    (r"一共|总共|合计|加起来|总和|总步数|累计", "sum"),
)


def operation(text: str, metric: str | None) -> str:
    if metric == "sleep_hours" and re.search(r"几天|几晚|多少天|多少晚", text) and _THRESHOLD.search(text):
        return "count_if"
    for pattern, op in _STATS:
        if re.search(pattern, text):
            if op in {"max", "min"} and re.search(r"哪(?:一)?[天晚日]|几号|日期|什么时候", text):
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
    if "睡" in text and re.search(r"婴儿|宝宝|我家娃|新生儿|儿童|青少年|成人|老人|月龄|岁|合适|应该睡|需要睡", text):
        return Decision(Kind.KNOWLEDGE, ("sleep_hours",), "lookup", area="sleep_by_age")
    if minutes := lunch_budget_declaration(text):
        return Decision(Kind.MEMORY, operation="propose", minutes=minutes)
    pending = state.get("pending_action") or {}
    action, minutes = _action_kind(text), _minutes(text)
    if action and _CONDITION.search(text):
        return Decision(Kind.MANAGE, operation="draft_action", status=Status.DEFERRED, action=action)
    if action and (re.search(r"已经|刚刚|刚才", text) or
                   action == "nap" and re.search(r"昨天|记录|睡了|多久", text)):
        return Decision(Kind.MANAGE, operation="acknowledge", status=Status.BACKGROUND, action=action)
    wants_action = (action and re.search(r"需要|想|打算|准备|只有|只能|帮我|安排|今天|中午|待会", text)
                    and not re.search(r"数据|记录|我昨天|睡了|走了|多久|多少|几步|步数|达标|建议|改善", text))
    cancelled = bool(_NEGATION.search(text) or "取消" in text)
    revision = pending and not metric_names(text) and (
        re.fullmatch(r"(?:那就|改成|改为|调整为|换成|就|只要|只需|缩短到)?\s*(?:" + _DURATION +
                     r"|半个?小时|一刻钟)[吧。！! ]*", text) or
        cancelled and re.search(r"安排|行动|午休|散步|取消|不[想要]了", text))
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
        threshold = _THRESHOLD.search(text)[0]
    # Carry an unfinished statistic only while the user supplies a missing slot.
    if (op == "value" and previous.get("operation") and previous.get("metric") in (None, metric)
            and (metric_selection(text) or window and not metric_names(text))):
        op, threshold = previous["operation"], previous.get("threshold")
    if not window and previous.get("start") and previous.get("metric") == metric and (
            analysis or op != "value" or text.startswith(("那", "再", "换成"))):
        window = Window(date.fromisoformat(previous["start"]), date.fromisoformat(previous["end"]))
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
