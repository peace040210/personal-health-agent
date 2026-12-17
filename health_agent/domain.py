from dataclasses import dataclass
from datetime import date
from enum import StrEnum


class Metric(StrEnum):
    SLEEP = "sleep_hours"
    STEPS = "steps"

    @property
    def label(self) -> str:
        return {Metric.SLEEP: "睡眠时长", Metric.STEPS: "步数"}[self]

    @property
    def unit(self) -> str:
        return {Metric.SLEEP: "小时", Metric.STEPS: "步"}[self]

    def valid(self, value: float) -> bool:
        if self is Metric.SLEEP:
            return 0 <= value <= 24
        return 0 <= value < 2**63 and int(value) == value


class Intent(StrEnum):
    """Executable tasks supported by the existing agent workflow."""

    ANALYZE = "analyze"
    EXPLAIN = "explain"
    PLAN = "plan"
    REVIEW = "review_goal"
    SET_GOAL = "set_goal"


class BusinessIntent(StrEnum):
    """The public vocabulary for a user request, independent of the backend."""

    QUERY = "query"
    ANALYZE = "analyze"
    COMPARE = "compare"
    EXPLAIN = "explain"
    KNOWLEDGE = "knowledge"
    PLAN = "plan"
    REVIEW = "review_goal"
    MANAGE = "manage_goal"
    MEMORY = "memory"
    UNKNOWN = "unknown"


INTENT_LABELS = {
    BusinessIntent.QUERY: "查询记录",
    BusinessIntent.ANALYZE: "统计分析",
    BusinessIntent.COMPARE: "对比分析",
    BusinessIntent.EXPLAIN: "解读数据",
    BusinessIntent.KNOWLEDGE: "健康知识",
    BusinessIntent.PLAN: "制定计划",
    BusinessIntent.REVIEW: "复盘目标",
    BusinessIntent.MANAGE: "管理目标与行动",
    BusinessIntent.MEMORY: "记忆偏好",
    BusinessIntent.UNKNOWN: "需要澄清",
}


class Journey(StrEnum):
    KNOWLEDGE = "general_health_knowledge"
    PERSONAL_DATA = "personal_data_interpretation"
    WELLNESS = "wellness_advice"
    SYMPTOMS = "symptom_assessment"


class Status(StrEnum):
    ACTIVE = "active"
    NEGATED = "negated"
    DEFERRED = "deferred"
    BACKGROUND = "background"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class Window:
    start: date
    end: date

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def __str__(self) -> str:
        return f"{self.start} 至 {self.end}"


@dataclass(frozen=True)
class Decision:
    intent: BusinessIntent
    metrics: tuple[str, ...] = ()
    operation: str = ""
    status: Status = Status.ACTIVE
    windows: tuple[Window, ...] = ()
    source: str = "rules"
    area: str | None = None
    action: str | None = None
    minutes: int | None = None
    target: float | None = None
    threshold: str | None = None
    comparison: str | None = None
    focus_first: bool = False

    @property
    def metric(self) -> str | None:
        return self.metrics[0] if len(self.metrics) == 1 else None


@dataclass(frozen=True)
class Task:
    intent: Intent
    status: Status
    clause: int
    metrics: tuple[Metric, ...] = ()
    windows: tuple[Window, ...] = ()
    target: float | None = None
    show_trend: bool = False
    explicit_window: bool = False
    analysis_question: str | None = None
    evidence_question: str | None = None
    evidence_joint: bool = False
    joint_coach: bool = False


@dataclass(frozen=True)
class Route:
    tasks: tuple[Task, ...] = ()
    candidates: tuple[Intent, ...] = ()
    clarification: str | None = None
    pending_message: str | None = None
    unsupported_journeys: tuple[Journey, ...] = ()
    model_choices: tuple[str, ...] = ()
    decision: Decision | None = None


@dataclass(frozen=True)
class CoachMemory:
    metric: Metric
    objective: str = ""
    motivation: str = ""
    barrier: str = ""
    preference: str = ""
    proposal: str = ""
    agreed_action: str = ""
    pending: str = ""
    closed: bool = False
    last_observation: str = ""
    last_evidence: str = ""
    progress: str = ""


@dataclass(frozen=True)
class Context:
    last_metric: Metric | None
    pending_message: str | None
    recent: tuple[tuple[str, str], ...]
    goals: dict[Metric, float]
    coaching: tuple[CoachMemory, ...] = ()
    last_query: dict | None = None


@dataclass(frozen=True)
class TraceEvent:
    agent: str
    operation: str
    metric: str | None = None
    received_from: tuple[str, ...] = ()
    used_model: bool = False
