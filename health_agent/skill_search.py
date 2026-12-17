"""Blind execution, development-only feedback, and bounded candidate selection."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from .skill_policy import CUES, LABELS, EvidenceSkillPolicy, Item


@dataclass(frozen=True)
class Trial:
    uid: str
    group: str
    pools: dict[str, tuple[Item, ...]]
    positives: frozenset[str]


@dataclass
class Score:
    correct: set[str]
    total: int
    calls: int
    diagnosis: Counter
    contrasts: tuple[int, ...] = ()
    cohorts: tuple[int, ...] = ()

    def summary(self):
        return dict(hits=len(self.correct), total=self.total, calls=self.calls)

    def changes(self, old):
        return dict(fixed=len(self.correct - old.correct), lost=len(old.correct - self.correct))


def retrieve(policy, pools):
    """The policy never sees IDs of papers, labels, or evaluation partitions."""
    first = pools[policy.first]
    selected = {item.key: item for item in first}
    calls = 1
    if len(selected) < 3:
        calls += 1
        for item in pools[policy.retry(not first)]:
            selected.setdefault(item.key, item)
    return policy.rank(list(selected.values())), calls


def evaluate(policy, trials):
    correct, errors = set(), Counter()
    cohorts = [0, 0, 0]
    diffs = [0] * len(CUES)
    calls = 0
    for trial in trials:
        items, cost = retrieve(policy, trial.pools)
        calls += cost
        left = len(trial.pools[policy.first])
        winner = next((k for k, row in enumerate(items) if row.key in trial.positives), None)
        if winner is not None and winner < 3:
            correct.add(trial.uid)
            cohorts[0 if not left else 1 if left < 3 else 2] += 1
        elif winner is not None:
            errors["已召回，未排进前三"] += 1
            # Paired feedback. Each missed example contributes one positive vs
            # the last visible distractor. No article text enters the proposer.
            for i, (pos, neg) in enumerate(zip(items[winner].cues, items[2].cues, strict=True)):
                diffs[i] += pos - neg
        elif trial.positives:
            errors["其他路径能命中，当前路径遗漏"] += 1
        else:
            errors["所有候选池均无合格摘录"] += 1
    return Score(correct, len(trials), calls, errors, tuple(diffs), tuple(cohorts))


def replay_score(rows):
    correct, errors = set(), Counter()
    for row in rows:
        if row.passed:
            correct.add(row.case)
        elif not row.guard_passed:
            errors["引文或行为校验失败"] += 1
        elif row.searches and row.searches[0]["status"] == "empty":
            errors["首轮没有返回"] += 1
        else:
            errors["首轮有资料但证据不足"] += 1
    return Score(correct, len(rows), sum(len(row.searches) for row in rows), errors)


def paired(before, after, trials=()):
    if before.total != after.total:
        raise ValueError("评测分母不一致。")
    diff = dict(before=before.summary(), after=after.summary(), **after.changes(before))
    if trials:
        groups = defaultdict(list)
        for t in trials:
            groups[t.group].append(int(t.uid in after.correct) - int(t.uid in before.correct))
        papers = [(sum(row), len(row)) for row in groups.values()]
        rng = Random(20261217)
        boot = []
        for _ in range(2000):
            gains, counts = zip(*rng.choices(papers, k=len(papers)))
            boot.append(sum(gains) / sum(counts))
        boot.sort()
        diff.update(groups=len(groups), ci95=[boot[50], boot[1949]])
    return diff


@dataclass
class Node:
    version: str
    policy: EvidenceSkillPolicy
    score: Score
    business: Score

    @property
    def quality(self):
        return (len(self.score.correct), len(self.business.correct), -self.score.calls,
                -self.business.calls, -sum(abs(w) for w in self.policy.weights))

    @property
    def objectives(self):
        return (*self.quality[:4], *self.score.cohorts)


def frontier(nodes, limit=4):
    """Keep complementary specialists across cohorts, then cap archive size."""
    def dominates(a, b):
        return all(x >= y for x, y in zip(a, b)) and a != b
    best = []
    for node in sorted(nodes, key=lambda x: x.quality, reverse=True):
        if not any(dominates(b.objectives, node.objectives) for b in nodes):
            best.append(node)
    return best[:limit]


def suggestions(parent, peers):
    """Mutate only the components implicated by development traces."""
    policy = parent.policy
    delta = parent.score.contrasts
    if any(delta):
        max_delta = max(map(abs, delta))
        for step in (4, 2, 1):
            weights = [max(-12, min(12, old + round(step * change / max_delta)))
                       for old, change in zip(policy.weights, delta)]
            yield policy.revise(weights=weights), "比较漏排的标注摘录和第三名，按特征差调整排序。"
    errors = parent.business.diagnosis
    for trigger, label in (("on_empty", "首轮没有返回"), ("on_partial", "首轮有资料但证据不足")):
        if errors[label] or parent.score.diagnosis["其他路径能命中，当前路径遗漏"]:
            action = "metrics" if policy.retry(trigger == "on_empty") == "broader" else "broader"
            yield policy.revise(**{trigger: action}), f"{label}，对照另一条补查路径。"
    for peer in peers:
        if peer != parent:
            yield peer.policy.revise(weights=list(policy.weights)), f"合并 {peer.version} 的检索分支与当前排序。"
    for i in sorted(range(len(delta)), key=lambda k: -abs(delta[k])):
        if delta[i]:
            weights = list(policy.weights)
            weights[i] = max(-12, min(12, weights[i] + (1 if delta[i] > 0 else -1)))
            yield policy.revise(weights=weights), f"只调整{LABELS[i]}的权重，检验单项收益。"


def describe_edit(old, new):
    delta = []
    if old.first != new.first:
        delta.append("切换首轮检索")
    for empty, label in ((True, "零结果"), (False, "证据不足")):
        if old.retry(empty) != new.retry(empty):
            delta.append(label + ("时保留指标" if new.retry(empty) == "metrics" else "时补查背景"))
    for label, a, b in zip(LABELS, old.weights, new.weights):
        if a != b:
            delta.append(f"{label} {a}→{b}")
    return "，".join(delta) or "固定检索顺序"


def model_edits(model, parent, replay, history, lessons, count):
    """The proposer gets only development feedback. Never execute free text."""
    schema = {"type": "object", "additionalProperties": False, "required": ["edits"], "properties": {
        "edits": {"type": "array", "minItems": 1, "maxItems": count, "items": {
            "type": "object", "additionalProperties": False, "required": ["field", "value", "rationale"],
            "properties": {"field": {"enum": ["on_empty", "on_partial", *CUES]},
                           "value": {"type": "integer", "minimum": -12, "maximum": 12},
                           "rationale": {"type": "string", "minLength": 1, "maxLength": 160}}}}}}
    request = {
        "parent_version": parent.version, "policy": parent.policy.export(),
        "failures": dict(parent.score.diagnosis), "examples": replay,
        "missed_minus_distractor": dict(zip(CUES, parent.score.contrasts)),
        "previous_dev_probes": history[-6:], "experience": lessons,
    }
    return model.structured(
        "你负责改进证据检索。依据失败轨迹提出单字段改动，避免重复无效修改。"
        "on_empty 是首轮空结果的补查，on_partial 是首轮证据不足的补查，0 表示查背景，1 表示只去掉附加限制。"
        "其余字段是摘录排序权重，范围 -12 到 12。missed_minus_distractor 是漏排正例与干扰项的特征差之和，"
        "正值建议提高对应权重，负值建议降低。无特征差时仅改补查分支。每个提案给出简短原因。",
        request, schema, max_tokens=800)


def apply_edit(policy, entry):
    if not isinstance(entry, dict) or entry.keys() != {"field", "value", "rationale"}:
        raise ValueError("模型提案字段无效。")
    name, n, reason = entry["field"], entry["value"], entry["rationale"]
    if type(n) is not int or not isinstance(reason, str) or not 1 <= len(reason.strip()) <= 160:
        raise ValueError("模型提案取值无效。")
    if name in ("on_empty", "on_partial") and n in (0, 1):
        return policy.revise(**{name: ("broader", "metrics")[n]}), reason
    if name not in CUES:
        raise ValueError("未知的策略改动。")
    weights = list(policy.weights)
    weights[CUES.index(name)] = n
    return policy.revise(weights=weights), reason
