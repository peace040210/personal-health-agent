"""Date-aligned local record queries for all intent consumers."""
import operator
import re
import statistics
from dataclasses import dataclass
from datetime import date

from .domain import Decision, Metric, Window
from .intent import _THRESHOLD, operation
from .store import Store
from .wearable import METRIC_LABELS, METRIC_UNITS, SLEEP_METRICS, WEARABLE_METRICS

_METRICS = {**METRIC_LABELS, "sleep_hours": "睡眠", "steps": "步数", "sleep_stages": "睡眠分期"}


@dataclass(frozen=True)
class Reply:
    title: str
    lines: tuple[str, ...] = ()
    intent: str = "unknown"
    understanding: str = "rules"
    decision: Decision | None = None
    agents: tuple[str, ...] = ()
    sources: tuple[dict, ...] = ()
    draft: dict | None = None
    memory_draft: dict | None = None
    data_source: dict | None = None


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


def _metric_summary(metric: str, text: str, values: tuple[float, ...], *,
                    dates: tuple[date, ...] = (), op: str | None = None) -> str | None:
    """Use observation dates for extrema and regression. Missing days never become zeroes."""
    op = op or operation(text, metric)
    label = _METRICS[metric]
    if op == "count_if":
        threshold = _THRESHOLD.search(text)
        if not threshold or metric != "sleep_hours":
            return "请明确要统计的睡眠时长条件"
        comparator, number, unit = threshold.groups()
        target = float(number) * (60 if unit == "小时" else 1)
        tests = {"不超过": operator.le, "至少": operator.ge, "至少有": operator.ge,
                 "超过": operator.gt, "不足": operator.lt, "不到": operator.lt, "少于": operator.lt,
                 "正好": operator.eq, "正好是": operator.eq}
        count = sum(tests[comparator](round(value * 60, 6), target) for value in values)
        return f"睡眠时长{threshold[0]}的有 {count} 天"
    if op == "trend":
        if len(set(dates)) < 3:
            return f"{label}趋势需要至少三个有记录的日期"
        slope = statistics.linear_regression([(day - dates[0]).days for day in dates], values).slope
        unit = METRIC_UNITS[metric]
        if unit == "小时":
            slope, unit = slope * 60, "分钟"
        return f"{label}线性趋势为每天 {slope:+.2f} {unit}"
    if op == "sum" and metric in {"resting_hr_bpm", "hrv_ms"}:
        return f"{label}不适合合计，可以查看平均值或趋势"
    functions = {"median": ("中位数", statistics.median), "stddev": ("总体标准差", statistics.pstdev),
                 "max": ("最高值", max), "min": ("最低值", min), "sum": ("合计", sum)}
    if op.removeprefix("arg") not in functions:
        return None
    name, compute = functions[op.removeprefix("arg")]
    result = compute(values)
    title = f"{label}{name} {_measure_display(metric, result)}"
    if op.startswith("arg"):
        days = [day.isoformat() for day, value in zip(dates, values, strict=True) if value == result]
        title = "、".join(days) + "，" + title
    return title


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


class MeasurementReader:
    def __init__(self, store: Store):
        self.store = store

    def points(self, metric: str, window: Window) -> tuple[tuple[date, float], ...]:
        records = self.store.wearable_records(metric, window)
        if metric in WEARABLE_METRICS:
            return tuple((date.fromisoformat(record["day"]), record["value"]) for record in records)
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
        return tuple(sorted(legacy.items()))

    def measurements(self, metric: str, window: Window) -> tuple[float, ...]:
        return tuple(value for _, value in self.points(metric, window))

    def provenance(self, metric: str, window: Window) -> dict | None:
        return self.store.wearable_provenance(metric, window)

    def read(self, decision: Decision, text: str) -> tuple[Reply, dict]:
        metric = decision.metric
        window = decision.windows[0] if decision.windows else None
        if not metric or not window:
            pending = {"operation": decision.operation, "threshold": decision.threshold, "metric": metric}
            if window:
                pending.update(start=window.start.isoformat(), end=window.end.isoformat())
            question = (f"想查哪一天或哪段时间的{_METRICS[metric]}？" if metric else
                        "你想查睡眠、睡眠分期、深睡、步数，还是静息心率等可穿戴指标？")
            return Reply(question), {"last_query": pending}
        new_state = {"last_query": {"metric": metric, "start": window.start.isoformat(), "end": window.end.isoformat()}}
        if metric == "sleep_stages":
            if decision.operation not in {"value", "mean"}:
                return Reply("想统计深睡、浅睡、快速眼动睡眠，还是夜间清醒？"), new_state
            return self._read_sleep_stages(window, new_state)
        if metric == "steps" and re.search(r"晚|夜间", text):
            return Reply("样例步数按整天记录", ("可以查同一天的全天步数。",)), new_state
        points = self.points(metric, window)
        values = tuple(value for _, value in points)
        provenance = self.provenance(metric, window)
        source = f"日期 {window.start}" if window.days == 1 else f"日期 {window.start} 至 {window.end}"
        label = _METRICS[metric]
        if not values:
            lines = [f"{source} 没有「{label}」记录，不能当作 0。"]
            lines.append(_source_line(provenance, record_time=False))
            return Reply("这个日期范围没有相关记录", tuple(lines), agents=("DS",), data_source=provenance), new_state
        if window.days == 1 and len(values) > 1:
            return Reply("这一天有多条记录", (source + "。需要先确认要看哪条。",), agents=("DS",),
                         data_source=provenance), new_state
        title = _metric_summary(metric, decision.threshold or text, values,
                                dates=tuple(day for day, _ in points), op=decision.operation)
        if title is None and window.days == 1:
            prefix = "全天" if metric == "steps" else "当晚" if metric in SLEEP_METRICS else f"{window.start} "
            title = f"{prefix}{label} {_measure_display(metric, values[0])}"
        elif title is None:
            title = f"{label}日均 {_measure_display(metric, statistics.mean(values))}"
        alignment = "，按入睡日查询" if metric in SLEEP_METRICS else ""
        lines = [f"{source}{alignment}，有 {len(values)} 条记录，窗口共 {window.days} 天。"]
        if window.days == 1 and metric in SLEEP_METRICS:
            if bedtime := self.store.bedtime_minutes(window):
                hour, minute = divmod(bedtime[0], 60)
                lines.append(f"入睡时间 {hour:02d}:{minute:02d}。")
            if metric == "sleep_hours" and len(deep := self.measurements("deep_sleep_hours", window)) == 1:
                lines.append("深睡 " + _duration(deep[0]) + "。")
        lines.append(_source_line(provenance))
        return Reply(title, tuple(lines), agents=("DS",), data_source=provenance), new_state

    def _read_sleep_stages(self, window: Window, new_state: dict) -> tuple[Reply, dict]:
        parts = []
        missing = []
        for metric in ("deep_sleep_hours", "rem_sleep_hours", "light_sleep_hours", "awake_minutes"):
            values = self.measurements(metric, window)
            if values:
                parts.append(f"{_METRICS[metric]} {_measure_display(metric, sum(values) / len(values))}")
            else:
                missing.append(_METRICS[metric])
        provenance = None
        for metric in ("sleep_hours", "deep_sleep_hours", "rem_sleep_hours", "light_sleep_hours", "awake_minutes"):
            candidate = self.provenance(metric, window)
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
