"""Wearable metrics and read-only Apple Health export ingestion.

The daily CSV historically held only sleep duration and steps.  This module
defines the additional metrics (sleep stages, heart signals and activity) and
parses the XML archive that the iPhone Health app exports.  Values stay in
source units with a standard display unit attached; the store keeps the
original record time so an answer can point back to the observation.
"""

from __future__ import annotations

import math
import re
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import fmean
from typing import Iterable, Iterator
from xml.etree import ElementTree


SLEEP_METRICS = frozenset({
    "sleep_hours", "deep_sleep_hours", "rem_sleep_hours", "light_sleep_hours",
    "awake_minutes",
})

WEARABLE_METRICS = frozenset({
    "rem_sleep_hours", "light_sleep_hours", "awake_minutes", "resting_hr_bpm",
    "hrv_ms", "active_minutes", "wear_minutes",
})

METRIC_LABELS = {
    "sleep_hours": "睡眠",
    "deep_sleep_hours": "深睡",
    "rem_sleep_hours": "快速眼动睡眠",
    "light_sleep_hours": "浅睡",
    "awake_minutes": "睡眠期间清醒",
    "resting_hr_bpm": "静息心率",
    "hrv_ms": "HRV",
    "active_minutes": "活动分钟",
    "wear_minutes": "佩戴时长",
}

METRIC_UNITS = {
    "steps": "步",
    "sleep_hours": "小时",
    "deep_sleep_hours": "小时",
    "rem_sleep_hours": "小时",
    "light_sleep_hours": "小时",
    "awake_minutes": "分钟",
    "resting_hr_bpm": "次/分",
    "hrv_ms": "毫秒",
    "active_minutes": "分钟",
    "wear_minutes": "分钟",
}

# CSV aliases -> (our metric, divisor, integer-valued)
CSV_WEARABLE_COLUMNS = {
    "rem_sleep_minutes": ("rem_sleep_hours", 60.0, False),
    "light_sleep_minutes": ("light_sleep_hours", 60.0, False),
    "awake_minutes": ("awake_minutes", 1.0, False),
    "resting_heart_rate": ("resting_hr_bpm", 1.0, False),
    "heart_rate_variability": ("hrv_ms", 1.0, False),
    "active_zone_minutes": ("active_minutes", 1.0, False),
    "wear_minutes": ("wear_minutes", 1.0, False),
    "wear_time_minutes": ("wear_minutes", 1.0, False),
}

METRIC_LIMITS = {
    "sleep_hours": (0.0, 24.0),
    "deep_sleep_hours": (0.0, 24.0),
    "rem_sleep_hours": (0.0, 24.0),
    "light_sleep_hours": (0.0, 24.0),
    "awake_minutes": (0.0, 1440.0),
    "resting_hr_bpm": (20.0, 300.0),
    "hrv_ms": (0.0, 2000.0),
    "active_minutes": (0.0, 1440.0),
    "wear_minutes": (0.0, 1440.0),
    "steps": (0.0, float(2**63 - 1)),
}


def valid_metric_value(metric: str, value: float) -> bool:
    limits = METRIC_LIMITS.get(metric)
    return limits is not None and math.isfinite(value) and limits[0] <= value <= limits[1]


@dataclass(frozen=True)
class WearablePoint:
    """One metric value for one day with its source provenance."""

    day: str
    metric: str
    value: float
    unit: str
    source: str
    device: str | None
    timezone: str
    synced_at: str
    recorded_start: str | None
    recorded_end: str | None = None
    sample_count: int = 1


@dataclass(frozen=True)
class AppleHealthImport:
    points: tuple[WearablePoint, ...]
    records: int
    sources: tuple[str, ...]


_APPLE_QUANTITY = {
    "HKQuantityTypeIdentifierRestingHeartRate": ("resting_hr_bpm", "mean"),
    "HKQuantityTypeIdentifierHeartRateVariabilitySDNN": ("hrv_ms", "mean"),
    "HKQuantityTypeIdentifierAppleExerciseTime": ("active_minutes", "sum"),
    "HKQuantityTypeIdentifierStepCount": ("steps", "sum"),
}

_APPLE_SLEEP = "HKCategoryTypeIdentifierSleepAnalysis"
_SLEEP_SESSION_GAP = timedelta(hours=4)
_DEVICE_NAME = re.compile(r"(?:^|,)\s*name:([^,>]+)")
_APPLE_UNITS = {
    "resting_hr_bpm": {"count/min"},
    "hrv_ms": {"ms", "millisecond", "milliseconds"},
    "active_minutes": {"min", "minute", "minutes"},
    "steps": {"count"},
}


@dataclass(frozen=True)
class _Sample:
    start: datetime
    end: datetime
    source: str
    device: str | None
    value: float | str
    metric: str = ""


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _records(path: Path) -> Iterator[dict[str, str]]:
    """Yield Record attributes from export.xml or the Health app's zip."""

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"找不到 Apple Health 导出：{path}")

    if path.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(path) as archive:
                names = [
                    name for name in archive.namelist()
                    if "\\" not in name and name.rsplit("/", 1)[-1] == "export.xml"
                ]
                if not names:
                    raise ValueError("压缩包中没有找到 export.xml。")
                with archive.open(names[0]) as handle:
                    yield from _xml_records(handle)
        except (zipfile.BadZipFile, EOFError) as error:
            raise ValueError(f"无法读取 Apple Health 压缩包：{error}") from error
        return

    with path.open("rb") as handle:
        yield from _xml_records(handle)


def _xml_records(handle) -> Iterator[dict[str, str]]:
    try:
        context = ElementTree.iterparse(handle, events=("start", "end"))
        _, root = next(context)
        for event, elem in context:
            if event == "end":
                if _local_name(elem.tag) == "Record":
                    yield dict(elem.attrib)
                elem.clear()
                if _local_name(elem.tag) == "Record":
                    root.clear()
    except StopIteration:
        raise ValueError("Apple Health 导出 XML 是空文件。") from None
    except ElementTree.ParseError as error:
        raise ValueError(f"无法解析 Apple Health 导出 XML：{error}") from error


def _datetime(value: str | None) -> datetime | None:
    text = (value or "").strip()
    if not text:
        return None
    try:
        return datetime.strptime(text, "%Y-%m-%d %H:%M:%S %z")
    except ValueError:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None


def _timezone(value: datetime) -> str:
    offset = value.utcoffset()
    if offset is None:
        return ""
    minutes = int(offset.total_seconds() // 60)
    sign = "+" if minutes >= 0 else "-"
    minutes = abs(minutes)
    return f"{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def _device(raw: str | None, fallback: str) -> str | None:
    if raw:
        match = _DEVICE_NAME.search(raw)
        if match:
            return match.group(1).strip()
    return fallback or None


def _source(record: dict[str, str]) -> str:
    return (record.get("sourceName") or "Apple Health").strip()


def _sleep_kind(value: str) -> str | None:
    text = (value or "").lower()
    if "inbed" in text:
        return "in_bed"
    if "awake" in text:
        return "awake"
    if "deep" in text:
        return "deep"
    if "rem" in text:
        return "rem"
    if "core" in text or "light" in text:
        return "light"
    if "asleep" in text:
        return "asleep"
    return None


def _joined(values: Iterable[str | None]) -> str | None:
    unique = sorted({value for value in values if value})
    return "、".join(unique) or None


def _candidate(points: list[WearablePoint]) -> list[WearablePoint]:
    """Choose one source per day and metric instead of adding device duplicates."""

    grouped: dict[tuple[str, str], list[WearablePoint]] = defaultdict(list)
    for point in points:
        grouped[(point.day, point.metric)].append(point)
    chosen = []
    for candidates in grouped.values():
        chosen.append(min(candidates, key=lambda point: (-point.sample_count, point.source)))
    return chosen


def _sleep_candidate(points: list[WearablePoint]) -> list[WearablePoint]:
    """Pick one source for a sleep day so stages are never mixed across sources."""

    by_day: dict[str, list[WearablePoint]] = defaultdict(list)
    for point in points:
        by_day[point.day].append(point)
    chosen = []
    for day, candidates in by_day.items():
        totals = [point for point in candidates if point.metric == "sleep_hours"]
        if totals:
            source = min(totals, key=lambda point: (-point.sample_count, point.source)).source
        else:
            counts: dict[str, int] = defaultdict(int)
            for point in candidates:
                counts[point.source] += point.sample_count
            source = min(counts, key=lambda value: (-counts[value], value))
        chosen.extend(point for point in candidates if point.source == source and point.day == day)
    return chosen


def _quantity_points(samples: list[_Sample]) -> list[WearablePoint]:
    grouped: dict[tuple[str, str, str], list[_Sample]] = defaultdict(list)
    for sample in samples:
        grouped[(sample.metric, sample.source, sample.start.date().isoformat())].append(sample)

    points = []
    for (metric, source, day), group in grouped.items():
        values = [float(sample.value) for sample in group]
        if not all(math.isfinite(value) for value in values):
            continue
        aggregate = "sum" if metric in {"active_minutes", "steps"} else "mean"
        value = sum(values) if aggregate == "sum" else fmean(values)
        starts = [sample.start for sample in group]
        ends = [sample.end for sample in group]
        points.append(WearablePoint(
            day=day,
            metric=metric,
            value=value,
            unit=METRIC_UNITS.get(metric, ""),
            source=source,
            device=_joined(sample.device for sample in group),
            timezone=_timezone(min(starts)),
            synced_at="",
            recorded_start=min(starts).isoformat(timespec="seconds"),
            recorded_end=max(ends).isoformat(timespec="seconds"),
            sample_count=len(group),
        ))
    return points


def _union_seconds(samples: list[_Sample]) -> float:
    intervals = sorted((sample.start, sample.end) for sample in samples if sample.end > sample.start)
    if not intervals:
        return 0.0
    total = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += (current_end - current_start).total_seconds()
            current_start, current_end = start, end
    return total + (current_end - current_start).total_seconds()


def _sleep_points(samples: list[_Sample]) -> list[WearablePoint]:
    by_source: dict[str, list[_Sample]] = defaultdict(list)
    for sample in samples:
        by_source[sample.source].append(sample)

    points = []
    for source, group in by_source.items():
        group.sort(key=lambda sample: sample.start)
        sessions: list[list[_Sample]] = []
        current: list[_Sample] = []
        last_end: datetime | None = None
        for sample in group:
            if current and last_end is not None and sample.start - last_end > _SLEEP_SESSION_GAP:
                sessions.append(current)
                current = []
                last_end = None
            current.append(sample)
            last_end = max(last_end, sample.end) if last_end else sample.end
        if current:
            sessions.append(current)

        for session in sessions:
            day = min(sample.start for sample in session).date().isoformat()
            by_kind: dict[str, list[_Sample]] = defaultdict(list)
            for sample in session:
                by_kind[str(sample.value)].append(sample)
            asleep = [sample for sample in session if sample.value in {"deep", "rem", "light", "asleep"}]
            parts = {
                "sleep_hours": (asleep, 3600.0),
                "deep_sleep_hours": (by_kind.get("deep", []), 3600.0),
                "rem_sleep_hours": (by_kind.get("rem", []), 3600.0),
                "light_sleep_hours": (by_kind.get("light", []), 3600.0),
                "awake_minutes": (by_kind.get("awake", []), 60.0),
            }
            for metric, (selected, divisor) in parts.items():
                if not selected:
                    continue
                seconds = _union_seconds(selected)
                if seconds <= 0:
                    continue
                points.append(WearablePoint(
                    day=day,
                    metric=metric,
                    value=seconds / divisor,
                    unit=METRIC_UNITS[metric],
                    source=source,
                    device=_joined(sample.device for sample in selected),
                    timezone=_timezone(min(sample.start for sample in selected)),
                    synced_at="",
                    recorded_start=min(sample.start for sample in selected).isoformat(timespec="seconds"),
                    recorded_end=max(sample.end for sample in selected).isoformat(timespec="seconds"),
                    sample_count=len(selected),
                ))
    return points


def parse_apple_health(path: str | Path, *, source_name: str | None = None) -> AppleHealthImport:
    """Read the fields needed for the wearable layer from an Apple Health export.

    Sleep is aggregated into sleep days: consecutive sleep-analysis samples from
    one source form a session unless their gap exceeds four hours; the session
    belongs to the local date on which its earliest sample starts.  Quantity
    metrics use the local date of the sample start.  When multiple sources
    report the same day, the source with more contributing samples wins rather
    than adding duplicate devices together.
    """

    quantity: list[_Sample] = []
    sleep: list[_Sample] = []
    records = 0
    seen_sources: set[str] = set()

    for record in _records(Path(path)):
        source = _source(record)
        if source_name is not None and source != source_name:
            continue
        record_type = record.get("type", "")
        if record_type not in _APPLE_QUANTITY and record_type != _APPLE_SLEEP:
            continue
        start = _datetime(record.get("startDate"))
        end = _datetime(record.get("endDate"))
        if start is None or end is None or end < start:
            continue
        if record_type == _APPLE_SLEEP:
            kind = _sleep_kind(record.get("value", ""))
            if kind is None:
                continue
            sleep.append(_Sample(start, end, source, _device(record.get("device"), source), kind))
            records += 1
            seen_sources.add(source)
            continue

        metric, _ = _APPLE_QUANTITY[record_type]
        try:
            value = float(record.get("value", ""))
        except (TypeError, ValueError):
            continue
        unit = (record.get("unit") or "").strip().lower()
        if unit not in _APPLE_UNITS[metric]:
            raise ValueError(f"Apple Health {metric} 的单位不受支持：{unit or '未提供'}")
        if not valid_metric_value(metric, value):
            raise ValueError(f"Apple Health {metric} 超出有效范围：{value}")
        quantity.append(_Sample(
            start, end, source, _device(record.get("device"), source), value, metric,
        ))
        records += 1
        seen_sources.add(source)

    if source_name is not None and not records:
        raise ValueError(f"没有找到来源为「{source_name}」的可穿戴记录。")

    points = _candidate(_quantity_points(quantity)) + _sleep_candidate(_sleep_points(sleep))
    if not points:
        raise ValueError("导出中没有找到所支持的睡眠、心率或活动记录。")
    invalid = next((point for point in points if not valid_metric_value(point.metric, point.value)), None)
    if invalid is not None:
        raise ValueError(f"Apple Health {invalid.metric} 超出有效范围：{invalid.value}")
    return AppleHealthImport(tuple(points), records, tuple(sorted(seen_sources)))
