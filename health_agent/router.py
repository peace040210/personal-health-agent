import logging
import re
from dataclasses import replace
from datetime import date, timedelta
from functools import lru_cache
from hashlib import md5
from math import sqrt

from .coaching import coaching_route
from .domain import BusinessIntent as Kind, Context, Decision, Intent, Journey, Metric, Route, Status, Task, Window
from .evidence import asks_public_evidence, local_concept, needs_evidence
from .intent import (
    _CONDITION, _HEART, _NEGATION, _TOPIC_ONLY, metric_names,
    control, knowledge_area, metric_selection, operation, reading, semantic_decision,
)
from .model import IntentModel, WorkflowModel
from .periods import _COMPARE, _WINDOW, _PREVIOUS, _windows
from .quantities import goal_value


INTENT_SYSTEM = (
    "你是睡眠时长与步数助手的意图分类器。根据 text 判断本轮要执行的动作。"
    "recent 仅用于补全本轮省略的上下文，examples 是可能相关的参考。\n"
    "analyze：查记录、汇总、比较数据或查看趋势。\n"
    "explain：解释指标、统计口径或已有结果的含义。\n"
    "plan：给出改进行动或制定计划。\n"
    "review_goal：按已有的目标核对进度或完成情况。\n"
    "unknown：当前无明确动作、否定、推迟、假设、要求写入目标，或超出睡眠时长与步数范围。\n"
    '只输出一个 JSON 对象，例如 {"choice":"explain"}。不要输出解释。'
)
INTENT_CHOICES = ("analyze", "explain", "plan", "review_goal", "unknown")

_SENTENCES = re.compile(r"[。！？!?；;\n]+")
_SPLIT = re.compile(r"[，,]+|(?=顺便|另外|同时|但是|但(?=先|不要|不需要|只)|只(?:看|查|分析|比较)|再(?:看|查|比较|复盘|解释|制定))")
_SIGNALS = {
    Intent.SET_GOAL: re.compile(r"(?:设成|设为|改成|改为|改到|定为|调整[至为到]|调整(?=.{0,12}目标[至为到])|设置|设定|更新[为到]|调[低高]到|[上下]调到|存成)(?:我的)?(?:睡眠|步数)?(?:目标)?"),
    Intent.REVIEW: re.compile(r"复盘|达标|达成|进度|目标完成|(?:原定|原先|之前定的|已登记的)(?:目标|标准|门槛).{0,8}(?:差|完成|超过|达到)"),
    Intent.PLAN: re.compile(r"建议|推荐|计划|改善|怎么调|思路|点子|主意|做法|怎么把|怎样才能|制定|定个|目标|方案|办法|怎么安排|怎么做|怎么试|怎样把|先试什么|帮我.{0,12}安排"),
    Intent.EXPLAIN: re.compile(r"解释|解读|为什么|是什么意思|什么意思|怎么算|怎么计算|如何计算|如何(?:正确)?理解|什么是|好不好|正常吗|代表什么|说明[什么啥]|得够吗|算得够|算够吗|影响结论|按哪.{0,6}算|影响平均|拉低|对不上|意味着|怎么读|靠谱吗|算上|算零|算在内|算进去|分母|口径|原因是什么|是按.{1,14}还是|按.{0,10}切开"),
    Intent.ANALYZE: re.compile(r"查|看|分析|比较|对比|趋势|走势|平均|总步数|怎么样|变化|差多少|多久|多少|数据|记录"),
}
_BACKGROUND = re.compile(r"之前|上次|刚才|已经")
_DATA_PREFACE = re.compile(r"^(?:根据|结合|基于|参考|用).*(?:记录|数据)$")
_METHOD = re.compile(r"平均|日均|均值|记录覆盖|统计口径|分母|缺失")
_CANCEL_GOAL = re.compile(r"(?:不要|别|取消|不用|先不|暂不)(?:真的|再|帮我)?(?:设|改|保存|写入)|[，,。](?:还是)?算了")
_CONTINUE = re.compile(r"^(?:那|就|看看?|查查?|选)?\s*(睡眠(?:时长)?|步数)[吧呢。！! ]*$")
_PROMPT = re.compile(r"问|想|请|帮我|看看|查查|复盘|怎么|呢|多少|为什么|说明|啥|什么|[？?]")
_SYMPTOMS = re.compile(r"症状|诊断|胸痛|胸闷|头晕|呼吸困难|吞咽困难|喉咙痛|昏厥")
_HEALTH_OUT_OF_SCOPE = re.compile(r"用药|药量|药物|心率|血压|血糖")
_UNSUPPORTED = re.compile(r"(?:入睡|起床)时间|几点(?:睡|起)|深睡|深度睡眠|睡眠评分|睡眠效率")
_PAIR_PROBE = re.compile(r"关联|相关|关系|高步数|低步数|步数高|步数多|步数目标|步数达标|走得[多少]|当晚|同晚|那一晚|记录日")
_PAIR_SPLIT = re.compile(r"[，,]?\s*(?=顺便|另外|同时(?!记录|测量|观察)|然后|接着|再(?:解释|制定|给|查|复盘))|"
                         r"[，,]\s*(?=不用|不要|别|先别|不查|只(?:查|看|分析|比较|统计))")
_JOINT_COACH = re.compile(r"(?:给|提出|制定|有什么)[^，,]{0,12}(?:建议|计划)|怎么安排|怎么做")
_PERSONAL_PAIR = re.compile(r"我的|我(?:这|最近|昨天|今天|上周)|结合.*记录|根据.*记录|这些记录|个人记录")
_OTHER_NIGHT = re.compile(r"次[日晚夜]|翌[日晚夜]|隔[天日晚夜]|下一?个?[天日晚夜]|第二个?[天日晚夜]|[前后]一[天日晚夜]|"
                          r"前晚|前夜|明晚|后天|(?:\d+|[一二两三四五六七八九十]+)[天日晚夜]后")
_OTHER_OUTCOME = re.compile(r"睡眠(?:效率|评分|质量|分期|阶段)|入睡(?:时间|潜伏期)|起床时间|几点睡|"
                            r"浅睡|快速眼动|夜间清醒|(?<![a-z])REM(?![a-z])", re.I)
_NO_RESEARCH = re.compile(r"(?:不(?:要|用|需要|允许)?|别|禁止|无需|勿)(?:再)?(?:联网|上网|查(?:询)?(?:论文|文献|研究|证据|资料))|"
                          r"(?:只|仅)(?:看|查|分析|比较|统计)(?:个人|本地|我(?:的)?|自己|数据|记录)")
_EXAMPLES = {
    Intent.ANALYZE: ("我上周平均睡了多久", "比较这周和上周的步数", "最近七天的睡眠趋势"),
    Intent.EXPLAIN: ("睡眠平均值怎么算", "为什么少几天记录会影响结论", "这个结果怎么理解"),
    Intent.PLAN: ("根据最近的睡眠记录帮我制定计划", "给一点改善步行规律的建议"),
    Intent.REVIEW: ("根据这周记录复盘我的睡眠目标", "上周有多少天步数达标"),
    Intent.SET_GOAL: ("把睡眠目标设为每天8小时", "请把步数目标改成每天8000步"),
}


@lru_cache(maxsize=256)
def _vector(text: str) -> tuple[float, ...]:
    """EchoMind 的本地字符 1–3 gram 哈希召回，面向新的例句库。"""
    text = re.sub(r"\s+", "", text.lower())
    counts = [0.0] * 256
    grams = {text[i:i + size] for size in (1, 2, 3) for i in range(len(text) - size + 1)}
    for gram in grams:
        digest = md5(gram.encode(), usedforsecurity=False).digest()
        index = int.from_bytes(digest[:4], "big") % len(counts)
        counts[index] += 1 if digest[4] % 2 == 0 else -1
    norm = sqrt(sum(value * value for value in counts)) or 1
    return tuple(value / norm for value in counts)


def _retrieve(text: str, limit: int = 3) -> list[tuple[Intent, str]]:
    query = _vector(text)
    scored = []
    for intent, examples in _EXAMPLES.items():
        score, example = max((sum(a * b for a, b in zip(query, _vector(example))), example) for example in examples)
        if score > 0:
            scored.append((score, intent, example))
    scored.sort(reverse=True)
    return [(intent, example) for _, intent, example in scored[:limit]]


def _metrics(text: str) -> tuple[Metric, ...]:
    names = metric_names(text)
    # The existing joint-analysis executor accepts sleep and steps as its two axes.
    return tuple(metric for metric in Metric if metric.value in names or
                 (metric == Metric.SLEEP and "deep_sleep_hours" in names))


def _is_paired(text: str) -> bool:
    return len(_metrics(text)) == 2 and bool(_PAIR_PROBE.search(text))


def _joint_lookup(text: str) -> bool:
    """A public question can name both axes without specifying a comparison."""
    if not (asks_public_evidence(text) or re.search(
            r"资料|有(?:什么|何)?(?:关系|影响|帮助)|有关吗|影响.{0,12}吗|如何影响|想了解.+影响", text)):
        return False
    names = metric_names(text)
    return (("steps" in names or "计步" in text)
            and ("sleep_hours" in names or "deep_sleep_hours" in names))


def _join_coaching_followups(clauses: list[tuple[int, str]]) -> list[tuple[int, str]]:
    joined: list[tuple[int, str]] = []
    for sentence, clause in clauses:
        if (joined and clause.startswith(("然后", "接着", "再")) and _JOINT_COACH.search(clause)
                and not (_metrics(clause) or _WINDOW.search(clause) or _NEGATION.search(clause))):
            previous_sentence, previous = joined[-1]
            if _is_paired(previous):
                joined[-1] = (previous_sentence, f"{previous}，{clause}")
                continue
        joined.append((sentence, clause))
    return joined


_GOAL_REFERENCE = re.compile(r"目标|标准|门槛|(?:我|自己|原|已|之前).{0,6}定的|设的线|步数线|约好的")
_PROGRESS = re.compile(r"复盘|达标|达成|进度|进展|执行|达到|实现|完成|合格|够|还[差得剩有]|差[几了多]|多远|"
                       r"核对|核实|对一下|做到|走到|过了|近了|距离|快到|快到达")
_SUBJECT = re.compile(r"睡|作息|起床|坐办公室|生物钟|昼夜节律|卧床|打瞌睡|WASO|身体活动|运动|散步|久坐|训练|锻炼|走路", re.I)
_DEFINITION = re.compile(r"什么是|什么叫|何谓|什么意思|有什么区别|是什么|怎么区分|定义|怎么计算|怎么算|如何计算|"
                         r"指什么|指哪|说的是|科普|什么单位|作用|好处|概念|区别|差在哪|包括|算不算|换算|"
                         r"有什么关系|算有运动|是同一个|需要填|怎么理解|解释一下|解释下")
_PERSONAL = re.compile(r"我的|我昨|我今|这个结果|这些数据|这组|为什么我|刚才|影响结论|好不好|正常吗|记录|和手环|我手机|对不上|不一样|这么少")
_BOUNDARY = re.compile(r"[。；;！？!?\n]|顺便|另外|同时|然后|接着|但是|再(?:查|比较|复盘|解释|制定)|"
                       r"[，,]\s*(?:再|又|也要|并且|还要|只(?:看|查|分析|比较)|别|不要|不用|先不|查查?|看下|解释|分析|复盘|算了)")
_OTHER_DOMAIN = re.compile(r"天气|气温|下雨|会议|开会|行程|日历|闹钟|车票|机票|股票|航班|外卖|快递|新闻")
_SPORT = re.compile(r"跑步|越野|跑量|配速|爬楼|骑行|马拉松|游泳|羽毛球|运动强度|健身房|力量训练|有氧训练|减脂|增肌")


def _target(clause: str, metric: Metric) -> float | None:
    value = goal_value(clause, metric)
    return value if value and metric.valid(value) else None


def _review(text: str) -> bool:
    return bool(_SIGNALS[Intent.REVIEW].search(text) or
                _GOAL_REFERENCE.search(text) and _PROGRESS.search(text))


def _intent_hits(clause: str) -> dict:
    """Select the governing verb within a clause. Different tasks keep separate clauses."""
    hits = {intent: match for intent, pattern in _SIGNALS.items() if (match := pattern.search(clause))}
    if Intent.SET_GOAL in hits:
        if "目标" in clause and not re.search(r"(?:已|原|之前|过去)设定的|设定好?的.{0,6}目标", clause):
            return {Intent.SET_GOAL: hits[Intent.SET_GOAL]}
        del hits[Intent.SET_GOAL]
    if _review(clause):
        return {Intent.REVIEW: _PROGRESS.search(clause) or hits[Intent.REVIEW]}
    if Intent.EXPLAIN in hits or Intent.PLAN in hits:
        hits.pop(Intent.ANALYZE, None)
    return hits


def _one_request(text: str) -> bool:
    if not re.search(r"[，,。；;！？!?\n]", text) and (_NEGATION.search(text) or _CONDITION.search(text)):
        return not re.search(r"只(?:查|看|分析|比较)|而是", text)
    if _BOUNDARY.search(text):
        return False
    if re.search(r"[，,]", text):
        if _NEGATION.search(text) or _CONDITION.search(text):
            return False
        parts = re.split(r"[，,]", text)
        if _review(text) and len(metric_names(text)) == 1:
            return True
        if "目标" in text and _SIGNALS[Intent.SET_GOAL].search(text) and len(metric_names(text)) == 1:
            return True
        if sum(bool(metric_names(part)) for part in parts) > 1 and not _COMPARE.search(text):
            return False
    return True


class Router:
    def __init__(self, model: IntentModel | None = None, *, evidence: bool = False, coaching: bool = False,
                 local_knowledge: bool = False, provider: WorkflowModel | None = None):
        self.model = model
        self.provider = provider
        self.evidence = evidence
        self.coaching = coaching
        self.local_knowledge = local_knowledge

    def plan(self, message: str, context: Context, today: date, *, state: dict | None = None) -> Route:
        """Resolve one request. Consumers execute the returned decision without reclassifying."""
        text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", message.strip())
        state = state if state is not None else {"last_query": context.last_query}
        previous = state.get("last_query") or {}
        if state.get("pending_goal") and re.fullmatch(
                r"(?:没问题[，,]?)?(?:就按刚才这个数|确认把这个目标)?(?:保存|存下来)吧?[。！! ]*", text):
            return Route(clarification="如果要保存刚才的目标，请回复“确认设置”。",
                         decision=Decision(Kind.MANAGE, operation="repeat_confirmation", status=Status.UNCERTAIN))
        if re.fullmatch(r"确认设置吧?[。！! ]*", text) or (
                state.get("pending_goal") and re.fullmatch(r"确认[。！! ]*", text)):
            goal = state.get("pending_goal")
            if not goal:
                return Route(clarification="当前没有待确认的目标。请重新说明目标、数值和单位。",
                             decision=Decision(Kind.UNKNOWN, operation="no_pending_goal", status=Status.UNCERTAIN))
            metric = Metric(goal["metric"])
            task = Task(Intent.SET_GOAL, Status.ACTIVE, 0, (metric,), target=goal["target"])
            return Route(tasks=(task,), decision=Decision(Kind.MANAGE, (metric,), "confirm_goal", target=task.target))
        if decision := control(text, state):
            if decision.operation == "medical":
                return Route(clarification="这个问题适合向专业人士咨询。", unsupported_journeys=(Journey.SYMPTOMS,),
                             decision=decision)
            if not (self.coaching and context.coaching and decision.operation == "close"):
                return Route(decision=decision)

        if (context.pending_message and (metric_selection(text) or _CONTINUE.fullmatch(text)) and
                (_review(context.pending_message) or _SIGNALS[Intent.ANALYZE].search(context.pending_message))
                and Intent.SET_GOAL not in _intent_hits(context.pending_message)):
            text = f"{context.pending_message} {text}"
            context = replace(context, pending_message=None, last_metric=None)
        names = metric_names(text)
        measured = names[0] if names else None
        prior = previous.get("metric") or state.get("intent_metric") or context.last_metric
        metric = measured or prior
        if not measured and _OTHER_DOMAIN.search(text) and not _SUBJECT.search(text) and not _SYMPTOMS.search(text):
            return Route(clarification="我可以帮你查看健康记录、解读数据或复盘目标。",
                         decision=Decision(Kind.UNKNOWN, operation="unsupported", status=Status.UNCERTAIN))
        if not metric and re.search(r"昨晚|昨天晚上|前晚|昨夜", text):
            metric = Metric.SLEEP
        if not measured and _HEART.search(text):
            return Route(clarification="你想查静息心率，还是 HRV？",
                         decision=Decision(Kind.UNKNOWN, operation="clarify_metric", status=Status.UNCERTAIN))
        simple = text.rstrip("。！？!? ")
        single = _one_request(simple)
        normalized = re.sub(r"[，,]\s*", "", text) if single else text
        if single and (_NEGATION.search(simple) or _CONDITION.search(simple)):
            status = Status.NEGATED if _NEGATION.search(simple) else Status.DEFERRED
            return Route(clarification="好的，这次先不处理。", decision=Decision(Kind.UNKNOWN, status=status))
        if single and _BACKGROUND.search(text) and re.search(r"(?:查|看|比较|对比|分析)过", text) and not _PROMPT.search(text):
            return Route(clarification="好的，等你有新的问题再继续。", decision=Decision(Kind.UNKNOWN, status=Status.BACKGROUND))
        if _TOPIC_ONLY.fullmatch(simple) or re.search(r"只是随口|只是聊|都挺关心", simple):
            return Route(clarification="你想查记录、了解指标含义，还是讨论下一步？",
                         decision=Decision(Kind.UNKNOWN, status=Status.UNCERTAIN))
        if prior in (Metric.SLEEP, Metric.STEPS):
            context = replace(context, last_metric=Metric(prior))
        elif prior:
            context = replace(context, last_metric=None)

        concept = local_concept(text)
        subject = bool(names or concept or _SUBJECT.search(text))
        definition = bool(concept or subject and (_DEFINITION.search(text) or re.search(r"为什么|解释|想了解.+影响", text)))
        paired = _is_paired(text)
        joint_lookup = self.evidence and _joint_lookup(text)
        public = (asks_public_evidence(text) or joint_lookup) and not _review(text)
        if (paired or joint_lookup) and re.search(r"治疗|治愈|治好|治失眠|停药|换药|服药|吃药|药量|剂量", text):
            return Route(clarification="这个问题适合向专业人士咨询。", unsupported_journeys=(Journey.SYMPTOMS,),
                         decision=Decision(Kind.UNKNOWN, operation="medical", status=Status.UNCERTAIN))
        if (not paired and not public and _SPORT.search(text) and not _SYMPTOMS.search(text)
                and re.search(r"配速|公里|千米|[kK][mM]|[cC][mM]|[kK][gG]|体重|训练负荷|卡路里|心率区间|受伤|有伤|疼痛", text)
                and not re.search(r"查[询查]?|步数目标|睡眠目标", text)):
            return Route(clarification="暂不支持专项训练或体能评估。可以查步数、睡眠或可穿戴记录。",
                         decision=Decision(Kind.UNKNOWN, operation="unsupported", status=Status.UNCERTAIN))
        if single and not (paired or public or _SYMPTOMS.search(text) or context.pending_message):
            if result := self._single_request(text, names, metric, today, previous, definition, concept):
                return result

        route = self._plan_tasks(normalized, context, today)
        if self.coaching and not any(t.intent is Intent.SET_GOAL for t in route.tasks):
            route = coaching_route(route, text, context)
        active = [task for task in route.tasks if task.status is Status.ACTIVE]
        if active:
            return self._task_decision(route, active, text, today, previous, definition)
        return self._unresolved(route, text, metric, bool(measured), today, previous, definition)

    def _single_request(self, text: str, names: tuple[str, ...], metric: str | None, today: date,
                        previous: dict, definition: bool, concept) -> Route | None:
        """Resolve supported requests as a whole before the legacy five-way fallback."""
        extended = metric and metric not in (Metric.STEPS, Metric.SLEEP)
        hits = _intent_hits(text)
        if hits.keys() & {Intent.SET_GOAL, Intent.REVIEW, Intent.PLAN}:
            if extended and names:
                return Route(clarification="这个指标目前支持查询和统计，暂时不能完成这项请求。",
                             decision=Decision(Kind.UNKNOWN, names, "unsupported", Status.UNCERTAIN))
            return None
        if not extended and (_HEALTH_OUT_OF_SCOPE.search(text) or _UNSUPPORTED.search(text) and not definition):
            return None
        personal = _PERSONAL.search(text) or _WINDOW.search(text)
        if definition and not (personal or _METHOD.search(text)):
            topic = metric if names else concept[0] if concept else (
                Metric.SLEEP if re.search(r"睡|起床|卧床|作息|生物钟|节律|WASO", text, re.I) else Metric.STEPS)
            area = knowledge_area(topic)
            axis = Metric.STEPS if topic == Metric.STEPS else Metric.SLEEP
            tasks = ()
            if topic in (Metric.SLEEP, Metric.STEPS) or self.evidence and area == "sleep_stages":
                question = text if self.evidence and (concept or needs_evidence(text) or extended) else None
                tasks = (Task(Intent.EXPLAIN, Status.ACTIVE, 0, (axis,), evidence_question=question),)
            return Route(tasks=tasks, decision=Decision(Kind.KNOWLEDGE, names or (topic,), "lookup", area=area))
        if Intent.EXPLAIN in hits or definition:
            if extended:
                return Route(decision=Decision(Kind.EXPLAIN, (metric,), "interpret", area=knowledge_area(metric)))
            return None
        if extended and len(names) > 1:
            return Route(clarification="这些指标暂不支持联合分析，请先选一个指标。",
                         decision=Decision(Kind.COMPARE, names, "compare", Status.UNCERTAIN))
        if len(names) > 1:
            return None
        separate_dates = re.search(r"各[有是]?多少|分别是多少", text) and len(list(_WINDOW.finditer(text))) == 2
        if metric and (_COMPARE.search(text) or separate_dates):
            return self._comparison(text, metric, today, previous)
        op = operation(text, metric)
        date_selection = text.strip("那呢。！？!? ").removesuffix("这一天").removeprefix("只查")
        calendar = _WINDOW.fullmatch(date_selection) or metric and (_WINDOW.search(text) or _PREVIOUS.search(text))
        statistic = op in {"median", "stddev", "max", "min", "argmax", "argmin", "count_if", "streak_up", "streak_down"}
        wearable = extended and (names or op != "value" or re.search(r"那|呢|记录|数据|再看", text))
        explicit = metric and (op in {"mean", "trend"} or re.search(r"几步|几小时|多长时间|换.*看", text))
        if calendar or statistic or wearable or explicit or metric_selection(text):
            return self._read_route(Route(), text, metric, today, previous)
        return None

    @staticmethod
    def _comparison(text: str, metric: str, today: date, previous: dict) -> Route:
        try:
            periods = _windows(text, today, previous)
            # Keep the periods chronological, but preserve the subject of A 比 B or A 是 B 的几倍.
            subject = re.split(r"(?:相比|比起|比(?!较)|相当于|是|和|跟|与)", text, maxsplit=1)[0]
            focus = _windows(subject, today) if subject and subject != text else ()
        except ValueError as error:
            return Route(clarification=str(error), decision=Decision(Kind.UNKNOWN, operation="clarify_date",
                                                                    status=Status.UNCERTAIN))
        if len(periods) != 2 or metric == "sleep_stages":
            return Route(clarification="请指定一个具体指标和两个不同的日期或时段。",
                         decision=Decision(Kind.COMPARE, (metric,), "compare", Status.UNCERTAIN, periods))
        mode = "ratio" if "几倍" in text else "percent" if re.search(r"百分|涨幅|降幅|增幅", text) else "difference"
        return Route(decision=Decision(Kind.COMPARE, (metric,), "compare", windows=periods,
                                       comparison=mode, focus_first=focus == periods[:1]))

    def _unresolved(self, route: Route, text: str, metric: str | None, measured: bool,
                    today: date, previous: dict, definition: bool) -> Route:
        source = "intent_model" if route.model_choices else "rules"
        if route.pending_message and (_review(route.pending_message) or _SIGNALS[Intent.ANALYZE].search(route.pending_message)):
            return replace(route, decision=Decision(Kind.UNKNOWN, operation="clarify_metric", status=Status.UNCERTAIN))
        if (route.model_choices or route.tasks or route.unsupported_journeys
                or _HEALTH_OUT_OF_SCOPE.search(text) or _UNSUPPORTED.search(text) and not definition):
            status = route.tasks[0].status if route.tasks else Status.UNCERTAIN
            return replace(route, decision=Decision(Kind.UNKNOWN, status=status, source=source))
        if metric == Metric.SLEEP and re.search(r"够不够|够吗|足够", text):
            return Route(decision=Decision(Kind.EXPLAIN, (metric,), "interpret", area="sleep_by_age"))
        if definition:
            return Route(decision=Decision(Kind.KNOWLEDGE, (metric,) if metric else (), "lookup",
                                           area=knowledge_area(metric)))
        followup = metric and (operation(text, metric) != "value" or re.search(r"记录|数据|日期", text))
        if not route.pending_message and (measured or followup):
            return self._read_route(Route(), text, metric, today, previous)
        if self.provider and not route.pending_message:
            guess = semantic_decision(self.provider, text)
            if guess:
                task = Task(Intent.EXPLAIN, Status.ACTIVE, 0, (Metric(guess.metric),), evidence_question=text)
                return Route(tasks=(task,), decision=guess)
            source = "fallback"
        return replace(route, decision=Decision(Kind.UNKNOWN, status=Status.UNCERTAIN, source=source))

    def _task_decision(self, route: Route, active: list[Task], text: str, today: date,
                       previous: dict, definition: bool) -> Route:
        """Retain the complete task sequence and expose the last active request as its primary intent."""
        source = "intent_model" if route.model_choices else "rules"
        task = active[-1]
        metrics = tuple(dict.fromkeys(m.value for t in active for m in t.metrics))
        metric = metrics[0] if len(metrics) == 1 else None
        if task.intent is Intent.ANALYZE:
            if task.analysis_question or len(task.windows) > 1 or re.search(r"对比|比较", text):
                decision = Decision(Kind.COMPARE, metrics, "compare", windows=task.windows, source=source)
            elif len(metrics) > 1:
                decision = Decision(Kind.ANALYZE, metrics, "multiple", windows=task.windows, source=source)
            elif len(route.tasks) == 1:
                return self._read_route(route, text, metric, today, previous, analysis=bool(route.model_choices))
            elif len(active) == 1:
                # Only the active clause supplies the date, never a prior deferred request.
                decision = Decision(Kind.QUERY, metrics, "value", windows=task.windows, source=source)
            else:
                decision = Decision(Kind.ANALYZE, metrics, "multiple", source=source)
        elif task.intent is Intent.EXPLAIN:
            arithmetic = _METHOD.search(text)
            personal = re.search(r"我的|这个结果|这些数据|为什么我|好不好|正常吗", text)
            if len(active) == 1 and task.evidence_joint:
                # One DE call covers both metrics. The public decision still exposes both slots.
                outcome = ("deep_sleep_hours" if "deep_sleep_hours" in metric_names(task.evidence_question or text)
                           else Metric.SLEEP.value)
                decision = Decision(Kind.KNOWLEDGE, (Metric.STEPS.value, outcome), "lookup",
                                    area=knowledge_area(outcome), source=source)
            elif (definition or task.evidence_question) and not (
                    arithmetic or personal or _PERSONAL.search(text) or _WINDOW.search(text)):
                area = knowledge_area(metric)
                decision = Decision(Kind.KNOWLEDGE, metrics, "lookup", area=area, source=source)
            else:
                area = "sleep_by_age" if metric == Metric.SLEEP and re.search(r"够不够|够吗|足够", text) else None
                decision = Decision(Kind.EXPLAIN, metrics, "interpret", windows=task.windows, area=area, source=source)
        else:
            if (task.intent is Intent.REVIEW and not task.explicit_window and previous.get("start")
                    and previous.get("metric") == metric and len(active) == 1):
                period = Window(date.fromisoformat(previous["start"]), date.fromisoformat(previous["end"]))
                updated = replace(task, windows=(period,), explicit_window=True)
                route = replace(route, tasks=tuple(updated if t is task else t for t in route.tasks))
                task = updated
            kind = {Intent.PLAN: Kind.PLAN, Intent.REVIEW: Kind.REVIEW, Intent.SET_GOAL: Kind.MANAGE}[task.intent]
            decision = Decision(kind, metrics, task.intent.value, windows=task.windows, source=source, target=task.target)
        return replace(route, decision=decision)

    @staticmethod
    def _read_route(route: Route, text: str, metric: str | None, today: date, previous: dict,
                    *, analysis: bool = False) -> Route:
        source = "intent_model" if route.model_choices else "rules"
        try:
            decision = reading(text, metric, today, previous, source, analysis=analysis)
        except ValueError as exc:
            return replace(route, tasks=(), clarification=str(exc), decision=Decision(Kind.UNKNOWN, operation="clarify_date",
                                                                   status=Status.UNCERTAIN, source=source))
        if decision.status is Status.UNCERTAIN:
            reason = ("请给出一个与指标匹配的数值和单位。" if decision.operation == "count_if" else
                      "请指定连续变化的起止日期，最多查询 366 天。")
            return replace(route, tasks=(), clarification=reason, decision=decision)
        if decision.windows:
            route = replace(route, tasks=tuple(
                replace(t, windows=decision.windows, explicit_window=True) if t.status is Status.ACTIVE else t
                for t in route.tasks))
        if not route.tasks and metric in (Metric.SLEEP, Metric.STEPS) and decision.windows:
            route = replace(route, tasks=(Task(Intent.ANALYZE, Status.ACTIVE, 0, (Metric(metric),),
                                               decision.windows, show_trend=decision.operation == "trend", explicit_window=True),))
        return replace(route, decision=decision)

    def _plan_tasks(self, message: str, context: Context, today: date) -> Route:
        selection = _CONTINUE.fullmatch(message)
        if selection and context.pending_message:
            message = f"{context.pending_message}，指标是{selection[1]}"
        if self.evidence and _joint_lookup(message):
            # An appended source request qualifies the preceding question.
            message = re.sub(r"[？?]\s*(?=(?:有没有|有|能否提供)(?:相关)?(?:论文|研究|证据|文献|资料))", "，", message)
        clauses = [
            (sentence_id, clause.strip())
            for sentence_id, sentence in enumerate(_SENTENCES.split(message))
            for clause in (_PAIR_SPLIT if _is_paired(sentence) or self.evidence and _joint_lookup(sentence)
                           else _SPLIT).split(sentence) if clause.strip()
        ]
        if self.evidence:
            clauses = _join_coaching_followups(clauses)
        mentioned = _metrics(message)
        last_metrics = mentioned or ((context.last_metric,) if context.last_metric else ())
        last_windows: tuple[Window, ...] = ()
        last_explicit_window = False
        tasks = []
        model_choices = []
        candidates = [intent for intent, _ in _retrieve(message)]
        conditional = False
        previous_sentence = None
        clarification = None
        pending = None
        unsupported_journeys = ()
        default_window = (Window(today - timedelta(days=6), today),)

        for index, (sentence_id, clause) in enumerate(clauses):
            if clause.startswith("指标是") and selection:
                continue
            if sentence_id != previous_sentence or clause.startswith(("但", "现在", "另外")):
                conditional = False
            previous_sentence = sentence_id
            conditional = conditional or bool(_CONDITION.search(clause))
            if _SYMPTOMS.search(clause) and not _NEGATION.search(clause):
                unsupported_journeys = (Journey.SYMPTOMS,)
                clarification = "症状评估超出这个助手的范围。我可以帮你查看睡眠时长、步数和目标记录。"
                continue
            if _HEALTH_OUT_OF_SCOPE.search(clause) and not _NEGATION.search(clause):
                clarification = "目前可以帮你分析睡眠时长、步数和相应目标。"
                continue
            measured = _metrics(clause)
            if _TOPIC_ONLY.fullmatch(clause):
                clarification = "你想查记录、了解指标含义，还是讨论下一步？"
                continue
            personal = bool(_WINDOW.search(clause) or _PERSONAL_PAIR.search(clause))
            review = _review(clause)
            joint_lookup = self.evidence and not review and _joint_lookup(clause)
            paired = _is_paired(clause) or joint_lookup
            if paired and review and re.search(r"睡眠(?:目标|达标)|都达标|各自达标", clause):
                paired = False
            if paired and "目标" in clause and (_SIGNALS[Intent.SET_GOAL].search(clause)
                                              or re.search(r"设(?:个)?(?:步数|睡眠)目标", clause)):
                tasks.append(Task(Intent.SET_GOAL, Status.UNCERTAIN, index, measured))
                clarification = "请单独说明要设置的指标、数值和单位。"
                continue
            if paired and (_OTHER_NIGHT.search(clause) or _OTHER_OUTCOME.search(clause)):
                tasks.append(Task(Intent.EXPLAIN, Status.UNCERTAIN, index, measured))
                clarification = "目前仅支持配对当天步数与当晚的总睡眠时长或深睡时长。"
                continue
            public_question = self.evidence and not review and (asks_public_evidence(clause) or joint_lookup)
            concept = local_concept(clause) if self.local_knowledge and not personal and not paired else None
            if _METHOD.search(clause) and not public_question:
                concept = None
            asks_for_definition = self.evidence and bool(re.search(r"什么是|是什么意思", clause))
            unsupported = _UNSUPPORTED.search(clause)
            supports_deep_sleep = unsupported and unsupported[0] in {"深睡", "深度睡眠"} and (public_question or asks_for_definition)
            bedtime_goal = self.coaching and re.search(r"想|希望|改善|调整|规律|制定", clause) and "入睡时间" in clause
            wants_coaching = self.coaching and bool(_JOINT_COACH.search(clause))
            if unsupported and not (paired or supports_deep_sleep or bedtime_goal or concept or _NEGATION.search(clause)):
                clarification = "目前可以帮你分析睡眠时长、步数和相应目标。"
                continue
            lookup = public_question and (measured or last_metrics) and (not paired or not personal)
            if (concept or lookup) and not wants_coaching:
                excluded = _NEGATION.search(clause) or (paired and _NO_RESEARCH.search(message))
                status = Status.NEGATED if excluded else Status.DEFERRED if conditional else Status.ACTIVE
                if status is Status.ACTIVE and _BACKGROUND.search(clause) and not _PROMPT.search(clause):
                    status = Status.BACKGROUND
                metrics = (concept[0],) if concept else measured or last_metrics
                tasks.append(Task(Intent.EXPLAIN, status, index, (Metric.SLEEP,) if paired else metrics,
                                  evidence_question=clause, evidence_joint=paired))
                continue
            if paired:
                status = Status.ACTIVE
                if _NEGATION.search(clause):
                    status = Status.NEGATED
                elif conditional:
                    status = Status.DEFERRED
                elif _BACKGROUND.search(clause) and not _PROMPT.search(clause):
                    status = Status.BACKGROUND
                try:
                    windows = _windows(clause, today) or last_windows
                except ValueError as error:
                    clarification = str(error)
                    continue
                if len(windows) > 1:
                    tasks.append(Task(Intent.ANALYZE, Status.UNCERTAIN, index, measured))
                    clarification = "请指定一个连续的时间段，以配对每日步数和当晚睡眠。"
                    continue
                tasks.append(Task(Intent.ANALYZE, status, index, measured, windows or default_window,
                                  explicit_window=bool(windows), analysis_question=clause,
                                  joint_coach=self.evidence and bool(_JOINT_COACH.search(clause))))
                continue
            if not conditional and _DATA_PREFACE.fullmatch(clause) and not _NEGATION.search(clause):
                if index + 1 < len(clauses) and clauses[index + 1][0] == sentence_id:
                    try:
                        supplied_window = _windows(clause, today)
                    except ValueError as error:
                        return Route(clarification=str(error))
                    last_metrics = _metrics(clause) or last_metrics
                    last_windows = supplied_window or default_window
                    last_explicit_window = bool(supplied_window)
                    continue

            hits = _intent_hits(clause)
            explicit_metrics = _metrics(clause)
            metrics = explicit_metrics or last_metrics
            if not hits and explicit_metrics and _WINDOW.search(clause):
                hits[Intent.ANALYZE] = _WINDOW.search(clause)
            if not hits and not conditional and not _NEGATION.search(clause) and metrics and self.model:
                examples = _retrieve(clause)
                try:
                    decision = self.model.choose(
                        INTENT_SYSTEM,
                        {"text": clause, "recent": context.recent, "examples": examples},
                        INTENT_CHOICES,
                    )
                except (RuntimeError, OSError, ValueError):
                    logging.getLogger(__name__).warning("意图模型推理失败，本轮请求澄清。")
                    decision = None
                if decision not in INTENT_CHOICES:
                    decision = "unknown"
                model_choices.append(decision)
                if decision != "unknown":
                    hits[Intent(decision)] = None
            if not hits:
                if _PROMPT.search(clause):
                    clarification = "请说明你希望查询、比较还是复盘什么指标。"
                continue

            try:
                own_windows = _windows(clause, today)
            except ValueError as error:
                clarification = str(error)
                continue
            windows = own_windows or last_windows
            explicit_window = bool(own_windows) or bool(last_windows and last_explicit_window)
            for intent, match in sorted(hits.items(), key=lambda item: item[1].start() if item[1] else 0):
                prefix = clause[:match.end()] if match else clause
                negated = bool(_NEGATION.search(prefix)) and not re.search(r"而是|只(?:看|查|分析|比较)", prefix)
                if negated:
                    status = Status.NEGATED
                elif conditional or intent is Intent.SET_GOAL and re.search(r"明天|下周|之后|稍后|以后|下次", prefix):
                    status = Status.DEFERRED
                elif _BACKGROUND.search(prefix) and not _PROMPT.search(clause) and intent is not Intent.REVIEW:
                    status = Status.BACKGROUND
                else:
                    status = Status.ACTIVE
                if status is not Status.ACTIVE:
                    tasks.append(Task(intent, status, index, metrics, windows))
                    continue

                if intent is Intent.REVIEW and not metrics and len(context.goals) == 1:
                    metrics = tuple(context.goals)
                if not metrics and intent in {Intent.EXPLAIN, Intent.PLAN} and _SUBJECT.search(clause):
                    metrics = (Metric.SLEEP,) if re.search(r"睡|作息|起床|坐办公室|打瞌睡", clause) else (Metric.STEPS,)
                if not metrics:
                    tasks.append(Task(intent, Status.UNCERTAIN, index))
                    clarification = "你想处理睡眠时长还是步数？"
                    pending = clause
                    continue
                if intent is Intent.SET_GOAL:
                    if (len(metrics) != 1 or re.search(r"怎么|如何|为什么|例如|建议|假设|取消|算了|还是|没决定|"
                                                       r"曾经|考虑|(?:能不能|可以|是否).*吗", clause)):
                        tasks.append(Task(intent, Status.UNCERTAIN, index, metrics))
                        clarification = "可以直接说『把睡眠目标设为每天 8 小时』或『把步数目标设为每天 8,000 步』。"
                        continue
                    target = _target(clause, metrics[0])
                    if target is None:
                        tasks.append(Task(intent, Status.UNCERTAIN, index, metrics))
                        clarification = "请明确每日目标数值和单位。"
                        continue
                    tasks.append(Task(intent, status, index, metrics, target=target))
                    continue
                uses_personal_data = bool(windows or re.search(r"我的|根据|结合|这个结果|该结果|这些记录", clause))
                if intent in {Intent.EXPLAIN, Intent.PLAN} and not uses_personal_data:
                    task_windows = ()
                else:
                    task_windows = windows or default_window
                show_trend = intent is Intent.ANALYZE and bool(re.search(r"趋势|走势", clause))
                evidence_question = clause if self.evidence and intent is Intent.EXPLAIN and needs_evidence(clause) else None
                tasks.append(Task(intent, status, index, metrics, task_windows,
                                  show_trend=show_trend, explicit_window=explicit_window,
                                  evidence_question=evidence_question))
            active_here = [task for task in tasks if task.clause == index and task.status is Status.ACTIVE]
            if explicit_metrics and active_here:
                last_metrics = explicit_metrics
            for task in active_here:
                if task.windows:
                    last_windows, last_explicit_window = task.windows, task.explicit_window
                    break

        # A paired data request can explicitly exclude the DE step. The planner
        # already respects a negated explanation while retaining the DS task.
        if self.evidence and _NO_RESEARCH.search(message) and any(t.analysis_question for t in tasks):
            tasks.append(Task(Intent.EXPLAIN, Status.NEGATED, len(clauses), (Metric.SLEEP, Metric.STEPS)))
        if _CANCEL_GOAL.search(message) or "没决定" in message:
            tasks = [replace(task, status=Status.NEGATED)
                     if task.intent is Intent.SET_GOAL and task.status is Status.ACTIVE else task
                     for task in tasks]
        candidates = list(dict.fromkeys([*(task.intent for task in tasks), *candidates]))
        if not clarification and not any(task.status is Status.ACTIVE for task in tasks):
            clarification = "本轮无需执行已否定或延期的任务。" if tasks else "你想查睡眠时长、步数，还是复盘一个现有目标？"
        return Route(tuple(tasks), tuple(candidates), clarification, pending, unsupported_journeys, tuple(model_choices))
