"""Executable, bounded edits for the domain-expert skill. No evaluation data here."""
from dataclasses import dataclass
import re

CUES = ("overlap", "number", "contrast", "outcome", "estimate", "method")
LABELS = ("问题词覆盖", "定量信息", "组间比较", "结果描述", "统计估计", "研究方法")
_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"\d",
    r"\b(?:compar\w*|versus|vs|differ\w*|than|between|higher|lower|greater|less)\b|相比|高于|低于|差异|两组",
    r"\b(?:significan\w*|increas\w*|decreas\w*|reduc\w*|improv\w*|associat\w*|observ\w*|found|results?)\b|显著|发现|增加|减少|改善|关联",
    r"\bp\s*[=<>≤≥]|\b(?:ci|sd|rr|hr|se)\b|%|±|置信区间|标准差",
    r"\b(?:aim\w*|objective|design|randomi[sz]\w*|assigned|recruited|methods|eligible|hypothes\w*)\b|目的|纳入|随机分组|招募",
))


def signals(text: str, focus: set[str]) -> tuple[int, ...]:
    tokens = set(re.findall(r"[a-z0-9]+|[\u3400-\u9fff]{2}", text.casefold()))
    overlap = min(4, len(tokens & focus))
    return (overlap, *(int(bool(rx.search(text))) for rx in _PATTERNS))


@dataclass(frozen=True)
class Item:
    key: str
    cues: tuple[int, ...]


ORDERS = ("legacy", "metrics-first", "retry-without-timing")
ROUTES = {"metrics": "保留两个指标，仅移除附加限制", "broader": "检索相关活动背景"}
ZERO = (0,) * len(CUES)


@dataclass(frozen=True)
class EvidenceSkillPolicy:
    """Old policies are read as-is. New skills can only change these three decisions."""
    joint_search_order: str = "legacy"
    on_empty: str = "broader"
    on_partial: str = "broader"
    weights: tuple[int, ...] = ZERO

    @classmethod
    def parse(cls, value: object) -> "EvidenceSkillPolicy":
        if isinstance(value, dict):
            if set(value) == {"joint_search_order"} and value["joint_search_order"] in ORDERS:
                return cls(value["joint_search_order"])
            if (set(value) == {"joint_search_order", "on_empty", "on_partial", "weights"}
                    and value["joint_search_order"] == "adaptive"
                    and all(isinstance(value[k], str) and value[k] in ROUTES for k in ("on_empty", "on_partial"))
                    and isinstance(value["weights"], list) and len(value["weights"]) == len(CUES)
                    and all(type(n) is int and -12 <= n <= 12 for n in value["weights"])):
                return cls("adaptive", value["on_empty"], value["on_partial"], tuple(value["weights"]))
        raise ValueError("DE 策略包含未允许的检索动作、权重或字段。")

    def export(self) -> dict:
        data = {"joint_search_order": self.joint_search_order}
        if self.joint_search_order == "adaptive":
            data.update(on_empty=self.on_empty, on_partial=self.on_partial, weights=list(self.weights))
        return data

    @property
    def first(self) -> str:
        return "metrics" if self.joint_search_order == "metrics-first" else "strict"

    def retry(self, empty: bool) -> str:
        if self.joint_search_order == "retry-without-timing":
            return "metrics"
        return self.on_empty if empty else self.on_partial

    def revise(self, **changes) -> "EvidenceSkillPolicy":
        fields = dict(on_empty=self.retry(True), on_partial=self.retry(False), weights=list(self.weights))
        fields.update(changes)
        return self.parse({"joint_search_order": "adaptive", **fields})

    def rank(self, items: list[Item]) -> list[Item]:
        # Preserve the retriever's prior order on a tie. One point per position.
        if not any(self.weights):
            return items
        def score(pair):
            i, item = pair
            return sum(a * b for a, b in zip(item.cues, self.weights, strict=True)) - i
        return [item for _, item in sorted(enumerate(items), key=score, reverse=True)]

    def describe(self) -> list[str]:
        first = "严格匹配指标和时序" if self.first == "strict" else ROUTES["metrics"]
        lines = [f"首轮{first}，获得直接证据后停止。", f"首轮无返回时，{ROUTES[self.retry(True)]}。",
                 f"返回资料不充分时，{ROUTES[self.retry(False)]}。"]
        weights = [f"{label} {w:+d}" for label, w in zip(LABELS, self.weights) if w]
        if weights:
            lines.append("同等匹配的资料按初排位置和下列信号调整顺序，" + "、".join(weights) + "。")
        return lines
