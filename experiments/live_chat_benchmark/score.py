"""Independent Google PHA oracle for the Chinese Qibu chat JSON.

All sleep quantities (including thresholds) are in minutes. Windows are
inclusive. A compare case requests end minus start for two individual days.
Score the displayed answer, never a number in provenance or the prompt.
"""

import csv
import re
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
from pathlib import Path


_CSV = Path(__file__).resolve().parents[2] / "examples/google_pha/summary.csv"
# Raw CSV column, user-facing label and reference unit. No production imports.
_FIELDS = {
    "steps": ("steps", "步数", "步"),
    "sleep_hours": ("sleep_minutes", "睡眠", "分钟"),
    "deep_sleep_hours": ("deep_sleep_minutes", "深睡", "分钟"),
    "rem_sleep_hours": ("rem_sleep_minutes", "快速眼动睡眠", "分钟"),
    "light_sleep_hours": ("light_sleep_minutes", "浅睡", "分钟"),
    "awake_minutes": ("awake_minutes", "睡眠期间清醒", "分钟"),
    "hrv_ms": ("heart_rate_variability", "HRV", "毫秒"),
    "resting_hr_bpm": ("resting_heart_rate", "静息心率", "次/分"),
}
_DAY = r"\d{4}-\d{2}-\d{2}"
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_RELATION = {"gt": r"高于|超过|大于|多于|过了|>", "lt": r"低于|小于|少于|不足|不到|<"}


@lru_cache(maxsize=16)
def _column(path, mtime, metric):
    """Cache only CSV parsing. A file change or metric change invalidates this key."""
    name = _FIELDS[metric][0]
    values = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            d = row["bed_time"] if metric.endswith("_hours") or metric == "awake_minutes" else row["datetime"]
            if not row[name].strip():
                continue
            day = date.fromisoformat(d[:10])
            if day in values:
                raise ValueError(f"Duplicate PHA date for {metric}: {day}")
            value = Decimal(row[name])
            if not value.is_finite():
                raise ValueError("Non-finite PHA observation")
            values[day] = value
    return values


def _reference(case, path):
    metric, op = case["metric"], case["operation"]
    start, end = (date.fromisoformat(case[k]) for k in ("start", "end"))
    if (metric not in _FIELDS or start > end or op == "value" and start != end
            or op == "compare" and start == end):
        raise ValueError("Invalid metric/date window")
    dates = [start, end] if op == "compare" else [
        start + timedelta(days=i) for i in range((end - start).days + 1)]
    column = _column(path, path.stat().st_mtime_ns, metric)
    if not all(d in column for d in dates):
        raise ValueError("Incomplete source records for requested metric and window")
    values = [column[d] for d in dates]
    ties = []
    if op == "value":
        result = values[0]
    elif op == "mean":
        result = sum(values) / len(values)
    elif op == "sum":
        result = sum(values)
    elif op in ("argmax", "argmin", "max", "min"):
        result = (max if op.endswith("max") else min)(values)
        if op.startswith("arg"):
            ties = [d.isoformat() for d in dates if column[d] == result]
    elif op == "count_if":
        threshold = Decimal(str(case["threshold"]))
        if not threshold.is_finite() or case["relation"] not in _RELATION:
            raise ValueError("Invalid count condition")
        result = Decimal(sum(v > threshold if case["relation"] == "gt" else v < threshold for v in values))
    elif op == "compare":
        result = values[1] - values[0]
    else:
        raise ValueError(f"Unsupported operation: {op}")
    return values, result, ties


def _compact(s):
    return "".join(s.split()) if isinstance(s, str) else ""


def _quantity(s, unit):
    """Consume the entire answer field, including units. Dates never enter here."""
    if unit == "分钟":
        h = re.fullmatch(rf"({_NUMBER})小时(?:(\d+)分(?:钟)?)?", s)
        if h and int(h[2] or 0) < 60:
            return Decimal(h[1].replace(",", "")) * 60 + int(h[2] or 0)
    suffix = {"分钟": "分钟?", "步": "步", "毫秒": "毫秒|ms", "次/分": "次/分钟?|bpm"}[unit]
    number = re.fullmatch(rf"({_NUMBER})(?:{suffix})", s, re.I)
    return Decimal(number[1].replace(",", "")) if number else None


def _condition(text, case, unit):
    sign = _RELATION[case["relation"]]
    m = re.fullmatch(rf"(?:{sign})了?(.+)", _compact(text))
    return m is not None and _quantity(m[1], unit) == Decimal(str(case["threshold"]))


def _normal_answer(case, title, decision, lines, label, unit):
    op, start, end = case["operation"], case["start"], case["end"]
    window = [{"start": start, "end": end}]
    date_line = re.match(rf"日期({_DAY})(?:至({_DAY}))?，", lines[0] if lines else "")
    dates_ok = (decision.get("windows") == window and date_line is not None
                and (date_line[1], date_line[2] or date_line[1]) == (start, end))
    actual_op = decision.get("operation")
    ties = []
    threshold_ok = True
    if op == "count_if":
        label = "睡眠时长" if case["metric"] == "sleep_hours" else label
        count = re.fullmatch(rf"{label}(.+)的有(\d+)天", title)
        threshold_ok = (count is not None and _condition(count[1], case, unit)
                        and _condition(decision.get("threshold"), case, unit))
        return dates_ok, actual_op == op and threshold_ok, Decimal(count[2]) if count else None, ties, threshold_ok
    if op.startswith("arg"):
        days = re.fullmatch(rf"({_DAY}(?:、{_DAY})*)，(.+)", title)
        if days:
            ties = sorted(days[1].split("、"))
            title = days[2]
    if op in ("argmax", "argmin", "max", "min"):
        suffix = "最高值" if op.endswith("max") else "最低值"
        op_ok = actual_op in {op, op.removeprefix("arg")}
        answer = re.fullmatch(rf"{label}{suffix}(.+)", title)
    elif start == end:
        # Mean, sum and lookup are equivalent on a single observed day.
        op_ok = actual_op in ("value", "mean", "sum")
        answer = re.fullmatch(rf"(?:(?:全天|当晚|({_DAY})){label}|{label}(?:合计|日均))(.+)", title)
        if answer and answer[1] and answer[1] != start:
            dates_ok = False
    else:
        # A window lookup is allowed only when the UI explicitly says 日均.
        op_ok = actual_op == op or (actual_op == "value" and op == "mean")
        suffix = "日均" if op == "mean" else "合计"
        answer = re.fullmatch(rf"{label}{suffix}(.+)", title)
    value = _quantity(answer.groups()[-1], unit) if answer else None
    return dates_ok, op_ok and answer is not None, value, ties, threshold_ok


def _comparison(case, title, decision, lines, label, unit, values, tolerance):
    windows = [{"start": case[k], "end": case[k]} for k in ("start", "end")]
    details = [m for line in lines if (m := re.fullmatch(
        rf"({_DAY})至({_DAY})日均(.+)，有记录1/1天。", line))]
    dates_ok = (decision.get("windows") == windows
                and [{"start": m[1], "end": m[2]} for m in details] == windows)
    sides_ok = len(details) == 2 and all(
        (v := _quantity(m[3], unit)) is not None and abs(v - expected) <= tolerance
        for m, expected in zip(details, values))
    reverse = decision.get("focus_first") is True
    subject, reference = ("前", "后") if reverse else ("后", "前")
    head = f"{subject}一时段{label}日均"
    delta = re.fullmatch(rf"{head}比{reference}一时段(高|低)(.+)", title)
    same = title == head + f"与{reference}一时段持平"
    op_ok = (decision.get("operation") == "compare" and decision.get("comparison") == "difference"
             and (same or delta is not None))
    value = Decimal(0) if same else _quantity(delta[2], unit) if delta else None
    if delta and value is not None:
        if value == 0:
            op_ok = False
        if reverse != (delta[1] == "低"):
            value = -value
    return dates_ok, op_ok, value if sides_ok else None, [], True


def score(case: dict, reply: dict, csv_path: Path | None = None) -> dict:
    """Validate the active decision and displayed answer. Reject malformed benchmark cases."""
    values, expected, expected_dates = _reference(case, Path(csv_path) if csv_path else _CSV)
    metric, op = case["metric"], case["operation"]
    _, label, unit = _FIELDS[metric]
    # The UI rounds steps and durations to whole units, heart measurements to
    # tenths. Counts and all interval/threshold boundaries are exact.
    tolerance = Decimal(0) if op == "count_if" else Decimal("0.05" if unit in ("毫秒", "次/分") else "0.5")
    reply = reply if isinstance(reply, dict) else {}
    d = reply.get("decision") if isinstance(reply.get("decision"), dict) else {}
    lines = [_compact(s) for s in reply["lines"]] if isinstance(reply.get("lines"), list) else []
    title = _compact(reply.get("title"))
    if op == "compare":
        parsed = _comparison(case, title, d, lines, label, unit, values, tolerance)
    else:
        parsed = _normal_answer(case, title, d, lines, label, unit)
    date_ok, operation_ok, actual, actual_dates, threshold_ok = parsed
    error = abs(actual - expected) if actual is not None else None
    checks = {
        "active": d.get("status") == "active" and d.get("intent") in ("query", "analyze", "compare"),
        "date": date_ok,
        "metric": d.get("metrics") == [metric],
        "operation": operation_ok,
        "threshold": threshold_ok,
        "value": error is not None and error <= tolerance and actual_dates == expected_dates,
    }
    errors = [name for name, ok in checks.items() if not ok]
    return {"passed": not errors, "errors": errors, **{f"{k}_ok": v for k, v in checks.items()},
            "expected": float(expected), "actual": float(actual) if actual is not None else None,
            "unit": "天" if op == "count_if" else unit, "tolerance": float(tolerance),
            "absolute_error": float(error) if error is not None else None,
            "expected_dates": expected_dates, "actual_dates": actual_dates}
