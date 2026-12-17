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
    _ABS_DATE, _CONDITION, _HEART, _NEGATION, _TOPIC_ONLY, _WINDOW, _windows, metric_names,
    control, knowledge_area, metric_selection, operation, reading, semantic_decision,
)
from .model import IntentModel, WorkflowModel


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
    Intent.SET_GOAL: re.compile(r"(?:设成|设为|改成|改为|定为|调整为|设置|设定)(?:我的)?(?:睡眠|步数)?(?:目标)?"),
    Intent.REVIEW: re.compile(r"复盘|达标|达成|进度|目标完成|(?:原定|原先|之前定的|已登记的)(?:目标|标准|门槛).{0,8}(?:差|完成|超过|达到)"),
    Intent.PLAN: re.compile(r"建议|推荐|计划|改善|怎么调整|制定|定个|目标"),
    Intent.EXPLAIN: re.compile(r"解释|解读|为什么|是什么意思|什么意思|怎么算|怎么计算|如何计算|如何(?:正确)?理解|什么是|好不好|正常吗|代表什么|说明什么"),
    Intent.ANALYZE: re.compile(r"查|看|分析|比较|对比|趋势|走势|平均|总步数|怎么样|变化|差多少|多久|多少|数据|记录"),
}
_BACKGROUND = re.compile(r"之前|上次|刚才|已经")
_DATA_PREFACE = re.compile(r"^(?:根据|结合|基于|参考|用).*(?:记录|数据)$")
_METHOD = re.compile(r"平均|日均|均值|记录覆盖|统计口径")
_CANCEL_GOAL = re.compile(r"(?:不要|别|取消|不用|先不|暂不)(?:真的|再|帮我)?(?:设|改|保存|写入)|[，,。](?:还是)?算了")
_CONTINUE = re.compile(r"^(?:那|就|看看?|查查?|选)?\s*(睡眠(?:时长)?|步数)[吧呢。！! ]*$")
_PROMPT = re.compile(r"问|想|请|帮我|看看|查查|复盘|怎么|呢|多少|为什么")
_SYMPTOMS = re.compile(r"症状|诊断|胸痛|胸闷|头晕|呼吸困难|吞咽困难|喉咙痛|昏厥")
_HEALTH_OUT_OF_SCOPE = re.compile(r"用药|药量|药物|心率|血压|血糖")
_UNSUPPORTED = re.compile(r"(?:入睡|起床)时间|几点(?:睡|起)|深睡|深度睡眠|睡眠评分|睡眠效率")
_PAIR_PROBE = re.compile(r"关联|相关|关系|高步数|低步数|步数高|步数多|步数目标|步数达标|走得[多少]|当晚|同晚|那一晚|记录日")
_PAIR_SPLIT = re.compile(r"[，,]?\s*(?=顺便|另外|同时|然后|接着|再(?:解释|制定|给|查|复盘))|[，,]\s*(?=不用|不要|别|先别)")
_JOINT_COACH = re.compile(r"(?:给|提出|制定|有什么)[^，,]{0,12}(?:建议|计划)|怎么安排|怎么做")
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


def _target(clause: str, metric: Metric) -> float | None:
    unit = r"(?:个)?小时" if metric is Metric.SLEEP else r"(万)?步"
    match = re.search(r"(?:设成|设为|改成|改为|定为|调整为|设置(?:为)?|设定(?:为)?)[^\d.负−-]{0,16}(\d+(?:\.\d+)?)\s*" + unit, clause)
    if not match:
        return None
    value = float(match[1])
    if metric is Metric.STEPS and match[2]:
        value *= 10_000
    return value if value > 0 and metric.valid(value) else None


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
        text = message.strip()
        state = state if state is not None else {"last_query": context.last_query}
        previous = state.get("last_query") or {}
        if re.fullmatch(r"确认设置[。！! ]*", text) or (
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
                _SIGNALS[Intent.ANALYZE].search(context.pending_message) and "目标" not in context.pending_message):
            text = f"{context.pending_message} {text}"
            context = replace(context, pending_message=None, last_metric=None)
        names = metric_names(text)
        measured = names[0] if names else None
        prior = previous.get("metric") or state.get("intent_metric") or context.last_metric
        metric = measured or prior
        if not metric and re.search(r"昨晚|昨天晚上|前晚|昨夜", text):
            metric = Metric.SLEEP
        if not measured and _HEART.search(text):
            return Route(clarification="你想查静息心率，还是 HRV？",
                         decision=Decision(Kind.UNKNOWN, operation="clarify_metric", status=Status.UNCERTAIN))
        # A pause within a single request must not split off its subject. Keep real
        # multi-task boundaries, in particular negated clauses and explicit writes.
        normalized = re.sub(r"[，,]\s*(?=(?:有(?:什么|哪些)|给我点|有啥|怎么做|该怎么办|该怎么做))", "", text)
        simple = normalized.rstrip("。！？!? ")
        single = not re.search(r"[，,。；;！？!?\n]", simple)
        if single and (_NEGATION.search(simple) or _CONDITION.search(simple)) and not _SIGNALS[Intent.SET_GOAL].search(simple):
            status = Status.NEGATED if _NEGATION.search(simple) else Status.DEFERRED
            return Route(clarification="好的，这次先不处理。", decision=Decision(Kind.UNKNOWN, status=status))
        if _TOPIC_ONLY.fullmatch(simple):
            return Route(clarification="你想查记录、了解指标含义，还是讨论下一步？",
                         decision=Decision(Kind.UNKNOWN, status=Status.UNCERTAIN))
        if prior in (Metric.SLEEP, Metric.STEPS):
            context = replace(context, last_metric=Metric(prior))
        elif prior:
            context = replace(context, last_metric=None)

        definition = bool(local_concept(text) or re.search(
            r"什么是|什么意思|是什么意思|有什么区别|是什么|怎么区分|如何定义|怎么计算|怎么算|如何计算", text))
        extended = metric and metric not in (Metric.STEPS, Metric.SLEEP)
        if extended and not _is_paired(text) and not asks_public_evidence(text):
            if result := self._wearable_route(text, names, metric, today, previous, definition):
                return result
            metric = None

        # Avoid calling a classifier for an explicit day, metric selection or a statistic.
        op = operation(text, metric)
        date_selection = simple.removeprefix("那").removesuffix("呢").strip()
        direct = single and not context.pending_message and (
            _WINDOW.fullmatch(date_selection) or date_selection in {"前晚", "昨夜", "前天"} or metric_selection(simple)
            or re.search(_ABS_DATE, text) or re.search(r"\d{1,2}[月/]\d", text)
            or op in {"median", "stddev", "max", "min", "argmax", "argmin", "count_if"})
        if direct and len(names) < 2 and not (definition or _HEALTH_OUT_OF_SCOPE.search(text) or re.search(
                r"含义|怎么|解读|解释|如何|代表|说明|达标|目标|建议|计划|改善|复盘", text)):
            return self._read_route(Route(), text, metric, today, previous)

        route = self._plan_tasks(normalized, context, today)
        if self.coaching:
            route = coaching_route(route, text, context)
        active = [task for task in route.tasks if task.status is Status.ACTIVE]
        if active:
            return self._task_decision(route, active, text, today, previous, definition)
        return self._unresolved(route, text, metric, bool(measured), today, previous, definition)

    def _wearable_route(self, text: str, names: tuple[str, ...], metric: str,
                        today: date, previous: dict, definition: bool) -> Route | None:
        """The five-label classifier has no training coverage for these measurements."""
        if _NEGATION.search(text) or _CONDITION.search(text):
            status = Status.NEGATED if _NEGATION.search(text) else Status.DEFERRED
            return Route(clarification="好的，这次先不处理。", decision=Decision(Kind.UNKNOWN, status=status))
        personal = re.search(r"我的|这个结果|这些数据|昨晚|昨天|最近|上周|本周", text)
        if not personal and (definition or re.search(r"怎么理解|解释一下", text)):
            area = knowledge_area(metric)
            tasks = ()
            if self.evidence and area == "sleep_stages":
                tasks = (Task(Intent.EXPLAIN, Status.ACTIVE, 0, (Metric.SLEEP,), evidence_question=text),)
            return Route(tasks=tasks, decision=Decision(Kind.KNOWLEDGE, (metric,), "lookup", area=area))
        if len(names) > 1 or re.search(r"对比|比较|关联|关系", text):
            return Route(clarification="这些指标暂不支持联合分析，请先选一个指标或一个时间段。",
                         decision=Decision(Kind.COMPARE, names or (metric,), "compare", Status.UNCERTAIN))
        if re.search(r"为什么|怎么回事|解读|解释|怎么理解|说明什么|好不好|正常吗", text):
            return Route(decision=Decision(Kind.EXPLAIN, (metric,), "interpret", area=knowledge_area(metric)))
        if not (names or operation(text, metric) != "value" or _WINDOW.search(text)
                or re.search(r"那|呢|记录|数据|再看|前天|前晚", text) or re.search(_ABS_DATE, text)):
            return None
        if re.search(r"目标|建议|计划|改善", text):
            return Route(clarification="这个指标目前支持查询和统计，暂时不能完成这项请求。",
                         decision=Decision(Kind.UNKNOWN, (metric,), "unsupported", Status.UNCERTAIN))
        return self._read_route(Route(), text, metric, today, previous)

    def _unresolved(self, route: Route, text: str, metric: str | None, measured: bool,
                    today: date, previous: dict, definition: bool) -> Route:
        source = "intent_model" if route.model_choices else "rules"
        if route.pending_message and _SIGNALS[Intent.ANALYZE].search(route.pending_message):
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
            if (definition or task.evidence_question) and not (arithmetic or personal):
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
            return Route(clarification=str(exc), decision=Decision(Kind.UNKNOWN, operation="clarify_date",
                                                                   status=Status.UNCERTAIN, source=source))
        if decision.windows:
            route = replace(route, tasks=tuple(
                replace(t, windows=decision.windows, explicit_window=True) if t.status is Status.ACTIVE else t
                for t in route.tasks))
        if not route.tasks and metric in (Metric.SLEEP, Metric.STEPS) and decision.windows:
            route = replace(route, tasks=(Task(Intent.ANALYZE, Status.ACTIVE, 0, (Metric(metric),),
                                               decision.windows, explicit_window=True),))
        return replace(route, decision=decision)

    def _plan_tasks(self, message: str, context: Context, today: date) -> Route:
        message = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", message)
        selection = _CONTINUE.fullmatch(message)
        if selection and context.pending_message:
            message = f"{context.pending_message}，指标是{selection[1]}"
        clauses = [
            (sentence_id, clause.strip())
            for sentence_id, sentence in enumerate(_SENTENCES.split(message))
            for clause in (_PAIR_SPLIT if _is_paired(sentence) else _SPLIT).split(sentence) if clause.strip()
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
            paired = _is_paired(clause)
            public_question = self.evidence and asks_public_evidence(clause)
            personal = bool(_WINDOW.search(clause) or re.search(r"我的|结合.*记录|根据.*记录|这些记录", clause))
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
            if (concept or (public_question and (measured or last_metrics) and (not paired or not personal))) and not wants_coaching:
                status = Status.NEGATED if _NEGATION.search(clause) else Status.DEFERRED if conditional else Status.ACTIVE
                if status is Status.ACTIVE and _BACKGROUND.search(clause) and not _PROMPT.search(clause):
                    status = Status.BACKGROUND
                metrics = (concept[0],) if concept else measured or last_metrics
                tasks.append(Task(Intent.EXPLAIN, status, index, metrics[:1] if paired else metrics,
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

            hits = {intent: match for intent, pattern in _SIGNALS.items() if (match := pattern.search(clause))}
            if Intent.SET_GOAL in hits and "目标" not in clause:
                del hits[Intent.SET_GOAL]
            if Intent.SET_GOAL in hits or Intent.REVIEW in hits:
                hits.pop(Intent.PLAN, None)
            if any(intent in hits for intent in (Intent.EXPLAIN, Intent.REVIEW, Intent.PLAN, Intent.SET_GOAL)):
                if Intent.ANALYZE in hits and hits[Intent.ANALYZE][0] in {"平均", "数据", "记录", "多少", "多久"}:
                    del hits[Intent.ANALYZE]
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
                elif _BACKGROUND.search(prefix) and not _PROMPT.search(clause):
                    status = Status.BACKGROUND
                else:
                    status = Status.ACTIVE
                if status is not Status.ACTIVE:
                    tasks.append(Task(intent, status, index, metrics, windows))
                    continue

                if intent is Intent.REVIEW and not metrics and len(context.goals) == 1:
                    metrics = tuple(context.goals)
                if not metrics:
                    tasks.append(Task(intent, Status.UNCERTAIN, index))
                    clarification = "你想处理睡眠时长还是步数？"
                    pending = clause
                    continue
                if intent is Intent.SET_GOAL:
                    if re.search(r"怎么|如何|为什么|例如|建议|^(?:是否|可以|能不能).*吗$", clause) or len(metrics) != 1:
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

        if _CANCEL_GOAL.search(message):
            tasks = [replace(task, status=Status.NEGATED)
                     if task.intent is Intent.SET_GOAL and task.status is Status.ACTIVE else task
                     for task in tasks]
        candidates = list(dict.fromkeys([*(task.intent for task in tasks), *candidates]))
        if not clarification and not any(task.status is Status.ACTIVE for task in tasks):
            clarification = "本轮无需执行已否定或延期的任务。" if tasks else "你想查睡眠时长、步数，还是复盘一个现有目标？"
        return Route(tuple(tasks), tuple(candidates), clarification, pending, unsupported_journeys, tuple(model_choices))
