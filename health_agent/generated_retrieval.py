"""Propose a typed, request-local PubMed expansion. Model text is never code or a prompt."""
import re
from dataclasses import dataclass

from .domain import Metric
from .evidence import (EvidenceResearch, EvidenceScope, Finding, JointRetries, JointTrace, Search,
                       _audit_retries, _fit, _searches)
from .evidence_sources import EvidenceSources, SourceUnavailable
from .model import WorkflowModel
from .skill_evolution import evaluate_de, evaluate_golden
from .skill_policy import EvidenceSkillPolicy
from .skill_probe import _Replay, _protected, _replay, _valid_batch
from .skills import SkillRegistry


@dataclass(frozen=True)
class Proposal:
    program: dict | None
    verified: tuple[Finding, ...]
    reason: str


_OUTCOMES = {"sleep_hours": ["sleep duration", "total sleep time"],
             "deep_sleep_hours": ["deep sleep", "slow wave sleep", "N3"]}
_STEPS = ["step count", "daily steps", "pedometer"]
_LENGTHS = {"name": 36, "diagnosis": 120, "instructions": 180}
_TERMS = ("step_terms", "sleep_terms")
_TRIGGER = {"metric", "outcome", "first", "branch"}
_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": [*_LENGTHS, *_TERMS],
    "properties": {
        **{key: {"type": "string", "minLength": 1, "maxLength": size} for key, size in _LENGTHS.items()},
        **{key: {"type": "array", "minItems": 1, "maxItems": 4,
                 "items": {"type": "string", "maxLength": 56}} for key in _TERMS},
    },
}
_PROMPT = (
    "为步数与当晚睡眠联合检索生成一条 PubMed 补查策略。两轮未找到匹配的直接证据。"
    "用简短中文填写策略名、检索缺口假设和具体补查说明，不输出事实结论、个人建议、代码或链接。"
    "step_terms 和 sleep_terms 各提供一到四个新的英文检索短语，扩展计步与指定睡眠结局。"
    "每个短语须包含相应指标的英文词，最多六个英文单词，仅用字母、空格、连字符或 N3。"
    "不要写检索语法或逻辑运算符。系统保留原指标，自动组合查询，并从原文核对当晚时序。仅输出 JSON。"
)
_STEP_WORD = re.compile(r"\b(?:steps?|pedometers?|walking|ambulatory|actigraph\w*|acceleromet\w*|strides?)\b")
_DEEP_WORD = re.compile(r"\b(?:deep|slow[ -]wave|n3|sws|stage three)\b")
_TOTAL_WORD = re.compile(r"\b(?:sleep|asleep|tst)\b")
_PHRASE = re.compile(r"(?:[a-z]{1,24}|n3)(?:[ -](?:[a-z]{1,24}|n3)){0,5}")
_OPERATOR = re.compile(r"\b(?:and|or|not|near|tiab|mesh|http|https|www)\b")


def _terms(values, match):
    if not isinstance(values, list) or not 1 <= len(values) <= 4:
        raise ValueError("Invalid expansion")
    phrases = []
    for raw in values:
        if not isinstance(raw, str) or not raw.isascii() or len(raw) > 56:
            raise ValueError("Invalid phrase")
        term = raw.lower()
        if not _PHRASE.fullmatch(term) or _OPERATOR.search(term) or not match.search(term):
            raise ValueError("Unscoped phrase")
        phrases.append(term)
    return list(dict.fromkeys(phrases))


def _compile(program: dict):
    """Re-validate stored data and construct the query exclusively from quoted phrases."""
    if not isinstance(program, dict) or set(program) != _TRIGGER.union(_SCHEMA["required"]):
        raise ValueError("Unexpected program shape")
    for name, size in _LENGTHS.items():
        text = program[name]
        if (not isinstance(text, str) or not 0 < len(text) <= size or not text.strip()
                or not re.fullmatch(r"[\u3400-\u9fffA-Za-z0-9 ，。；：、（）“”\-]+", text)):
            raise ValueError("Invalid display text")
    outcome, branch = program["outcome"], program["branch"]
    if outcome not in _OUTCOMES or branch not in ("empty", "partial"):
        raise ValueError("Invalid trigger")
    scope = EvidenceScope(Metric(program["metric"]), outcome, True, False, None)
    first, _ = _searches(scope, EvidenceSkillPolicy())
    options = {item.name: item for item in first}
    if program["first"] not in options:
        raise ValueError("Unknown first search")
    steps = _terms(program["step_terms"], _STEP_WORD)
    sleep = _terms(program["sleep_terms"], _DEEP_WORD if outcome == "deep_sleep_hours" else _TOTAL_WORD)
    if outcome == "sleep_hours" and any(_DEEP_WORD.search(term) for term in sleep):
        raise ValueError("Wrong sleep measure")

    # Keep both original metric clauses. Only the application supplies operators,
    # field names and punctuation, never a model-controlled query or URL.
    clauses = first[1].query.split(" AND ")
    changed = False
    for i, terms in enumerate((steps, sleep)):
        for term in terms:
            if term not in {v.lower() for v in (_STEPS if i == 0 else _OUTCOMES[outcome])}:
                clauses[i] = clauses[i][:-1] + f' OR "{term}"[tiab])'
                changed = True
    if not changed:
        raise ValueError("No new retrieval terms")
    key = (scope.metric, outcome, options[program["first"]], branch == "empty")
    return key, Search("generated_pubmed_retry", "pubmed", " AND ".join(clauses))


def install(evidence: EvidenceResearch, programs: list[dict]) -> None:
    """Attach an immutable search per trigger to this request, newest first."""
    plans: JointRetries = {}
    for program in programs:
        try:
            key, search = _compile(program)
        except (TypeError, ValueError):
            continue
        plans.setdefault(key, search)
    evidence.joint_retries = plans


def _trigger(trace):
    first, docs = trace.attempts[0]
    return dict(metric=trace.scope.metric.value, outcome=trace.scope.outcome, first=first.name,
                branch="partial" if docs else "empty")


def signature(trace: JointTrace) -> str:
    return "/".join(_trigger(trace).values())


def _reject(reason):
    return Proposal(None, (), reason + "，保留原检索方式。")


def propose(model: WorkflowModel, registry: SkillRegistry, trace: JointTrace, sources: EvidenceSources) -> Proposal:
    """At most one typed model proposal and one public search, then offline replay only."""
    scope = trace.scope
    if (not trace.available or trace.direct or not scope.joint or scope.population
            or not isinstance(scope.metric, Metric) or scope.outcome not in _OUTCOMES
            or len(trace.attempts) != 2):
        return _reject("本次检索不符合补查条件")
    try:
        (initial, prior), (retry, second) = trace.attempts
        policy = registry.start().activate("DE").evidence_policy()
        options, retries = _searches(scope, policy, empty=not prior)
        if (initial not in options or retry != retries[0] or retry.tool != "pubmed"
                or not _valid_batch(prior) or not _valid_batch(second)
                or any(_fit(scope, doc) == "direct" for doc in prior + second)):
            return _reject("两轮检索与预期路径不符或已有直接证据")
        if initial != options[0]:
            # The legacy planner may have chosen its second allowed first query.
            # Replay that actual choice deterministically, without calling a model.
            registry = registry.with_policy(EvidenceSkillPolicy("metrics-first"))
        trigger = _trigger(trace)
        payload = {"outcome": scope.outcome, "first": initial.name, "branch": trigger["branch"],
                   "public_results": [len(prior), len(second)], "step_terms": list(_STEPS),
                   "sleep_terms": list(_OUTCOMES[scope.outcome])}
        draft = model.structured(_PROMPT, payload, _SCHEMA, max_tokens=512)
        if not isinstance(draft, dict) or set(draft) != set(_SCHEMA["required"]):
            return _reject("没有得到符合要求的检索提案")
        program = {**draft, **trigger}
        key, search = _compile(program)
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return _reject("检索提案不可用或未通过格式和范围检查")

    try:
        extra = sources.pubmed(search.query)
        if not _valid_batch(extra):
            return _reject("补查来源无法核对")
        docs = prior + second + extra
        if len(set(docs)) != len({d.url for d in docs}):
            return _reject("同一来源的内容不一致")
        replay = _Replay((*trace.attempts, (search, extra)))
        baseline = _replay(registry, scope, replay, trace.attempts)
        token = _audit_retries.set({key: search})
        try:
            added = _replay(registry, scope, replay, (trace.attempts[0], (search, extra)))
        finally:
            _audit_retries.reset(token)
        if baseline or not added or not added.keys().isdisjoint(d.url for d in prior + second):
            return _reject("补查没有找到新的直接证据")
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError, SourceUnavailable):
        return _reject("补查来源、当晚时序或引文未能核实")

    try:
        golden, dev = evaluate_golden(registry), evaluate_de(registry, "dev")
        # Fixtures model query families, not results for arbitrary new phrases.
        # Use them only to veto regressions. Gains require the live replay above.
        token = _audit_retries.set({key: search})
        try:
            _protected(golden, evaluate_golden(registry))
            _protected(dev, evaluate_de(registry, "dev"))
        finally:
            _audit_retries.reset(token)
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError):
        return _reject("新检索策略未通过原有用例的回归检查")
    return Proposal(program, tuple(added.values()),
                    f"补查核实了 {len(added)} 条新证据，原先通过的黄金用例和开发用例均未退步。")
