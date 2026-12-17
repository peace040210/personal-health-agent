import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, replace
from datetime import date, datetime, timezone as _timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .domain import CoachMemory, Context, Metric, Window
from .wearable import CSV_WEARABLE_COLUMNS, METRIC_UNITS, WearablePoint, valid_metric_value


def _utc_now() -> str:
    return datetime.now(_timezone.utc).isoformat(timespec="seconds")


def _unique(values) -> list[str]:
    return sorted({value for value in values if value})


class Store:
    def __init__(self, path: str | Path, *, read_only: bool = False):
        if read_only:
            uri = Path(path).resolve().as_uri() + "?mode=ro"
            self.db = sqlite3.connect(uri, uri=True)
            tables = {name for name, in self.db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            self._has_sleep_details = "sleep_details" in tables
            self._has_bedtime = "bedtime_clock" in tables
            self._has_coaching = "coaching_memory" in tables
            self._has_wearable = "wearable_metrics" in tables
            self._has_query = "query_context" in tables
            return
        self.db = sqlite3.connect(path)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS daily (
                day TEXT PRIMARY KEY,
                sleep_hours REAL,
                steps INTEGER
            );
            CREATE TABLE IF NOT EXISTS sleep_details (
                day TEXT PRIMARY KEY,
                bedtime_day TEXT,
                deep_sleep_hours REAL
            );
            CREATE TABLE IF NOT EXISTS bedtime_clock (
                day TEXT PRIMARY KEY,
                night TEXT NOT NULL,
                minute INTEGER NOT NULL CHECK(minute >= 0 AND minute < 1440)
            );
            CREATE INDEX IF NOT EXISTS bedtime_clock_night ON bedtime_clock(night);
            CREATE TABLE IF NOT EXISTS goals (
                metric TEXT PRIMARY KEY,
                target REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                last_metric TEXT,
                pending_message TEXT
            );
            CREATE TABLE IF NOT EXISTS query_context (
                session TEXT PRIMARY KEY,
                details TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY,
                session TEXT NOT NULL,
                message TEXT NOT NULL,
                reply TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS turns_session_idx ON turns(session, id);
            CREATE TABLE IF NOT EXISTS coaching_memory (
                session TEXT NOT NULL,
                metric TEXT NOT NULL,
                details TEXT NOT NULL,
                updated_turn INTEGER NOT NULL,
                PRIMARY KEY (session, metric)
            );
            CREATE TABLE IF NOT EXISTS wearable_metrics (
                day TEXT NOT NULL,
                metric TEXT NOT NULL,
                value REAL NOT NULL,
                unit TEXT NOT NULL,
                source TEXT NOT NULL,
                device TEXT,
                timezone TEXT NOT NULL,
                synced_at TEXT NOT NULL,
                recorded_start TEXT,
                recorded_end TEXT,
                sample_count INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (day, metric)
            );
            CREATE INDEX IF NOT EXISTS wearable_metrics_metric_day
                ON wearable_metrics(metric, day);
        """)
        self._has_sleep_details = True
        self._has_bedtime = True
        self._has_coaching = True
        self._has_wearable = True
        self._has_query = True

    def close(self) -> None:
        self.db.close()

    def import_csv(
        self, path: Path, *, source: str | None = None, device: str | None = None,
        timezone: str = "Asia/Shanghai", synced_at: str | None = None,
    ) -> int:
        """Import the legacy daily CSV and its optional wearable columns.

        Blank cells never overwrite a previous value.  Each supplied value is
        stored once per (day, metric); importing the same file again updates
        that row instead of adding a second value.  The date in a PHA summary
        row is its sleep day, while a generic CSV path keeps its old behaviour.
        """

        synced_at = synced_at or _utc_now()
        source = (source or path.name).strip() or path.name
        device = (device or "").strip() or None
        timezone = timezone.strip() or "Asia/Shanghai"
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = set(reader.fieldnames or ())
            pha_format = not {"date", "sleep_hours", "steps"} <= fields
            if pha_format and not {"datetime", "sleep_minutes", "steps"} <= fields:
                raise ValueError("CSV 需要 date、sleep_hours、steps，或 PHA 的 datetime、sleep_minutes、steps 三列。")
            rows = []
            details = []
            bedtime_times = []
            wearable = []
            seen = set()
            for row in reader:
                try:
                    if pha_format:
                        raw_stamp = row["datetime"].strip()
                        day = datetime.fromisoformat(raw_stamp).date().isoformat()
                        raw_sleep = row["sleep_minutes"].strip()
                    else:
                        raw_stamp = row["date"].strip()
                        day = date.fromisoformat(raw_stamp).isoformat()
                        raw_sleep = row["sleep_hours"].strip()
                    raw_steps = row["steps"].strip()
                    sleep = float(raw_sleep) if raw_sleep else None
                    if pha_format and sleep is not None:
                        sleep /= 60
                    steps = None
                    if raw_steps:
                        quantity = Decimal(raw_steps) if pha_format else int(raw_steps)
                        if not Metric.STEPS.valid(quantity):
                            raise ValueError("步数必须是有效的非负整数")
                        steps = int(quantity)
                    if sleep is not None and not Metric.SLEEP.valid(sleep):
                        raise ValueError("睡眠时长超出有效范围")
                    bedtime = (row.get("bed_time") or "").strip()
                    recorded_bedtime = datetime.fromisoformat(bedtime) if bedtime else None
                    bedtime_day = recorded_bedtime.date().isoformat() if recorded_bedtime else None
                    raw_wake = (row.get("wake_up_time") or "").strip()
                    recorded_wake = datetime.fromisoformat(raw_wake) if raw_wake else None
                    raw_deep = (row.get("deep_sleep_minutes") or "").strip()
                    deep_sleep = float(raw_deep) / 60 if raw_deep else None
                    if deep_sleep is not None and not Metric.SLEEP.valid(deep_sleep):
                        raise ValueError("深睡时长超出有效范围")
                    extra: dict[str, float] = {}
                    for column, (metric, divisor, integer) in CSV_WEARABLE_COLUMNS.items():
                        raw_value = (row.get(column) or "").strip()
                        if not raw_value or metric in extra:
                            continue
                        value = float(raw_value) / divisor
                        if not valid_metric_value(metric, value):
                            raise ValueError(f"{metric} 超出有效范围")
                        if integer and abs(value - round(value)) > 1e-9:
                            raise ValueError(f"{metric} 必须是整数")
                        extra[metric] = float(round(value)) if integer else value
                    if day in seen:
                        raise ValueError("日期重复")
                except (ValueError, AttributeError, InvalidOperation) as error:
                    raise ValueError(f"CSV 第 {reader.line_num} 行无效：{error}") from error
                seen.add(day)
                rows.append((day, sleep, steps))
                if bedtime_day is not None or deep_sleep is not None:
                    details.append((day, bedtime_day, deep_sleep))
                if recorded_bedtime is not None and ("T" in bedtime or " " in bedtime):
                    bedtime_times.append((day, bedtime_day, recorded_bedtime.hour * 60 + recorded_bedtime.minute))

                sleep_start = (recorded_bedtime.isoformat(timespec="seconds")
                               if recorded_bedtime is not None else raw_stamp)
                sleep_end = recorded_wake.isoformat(timespec="seconds") if recorded_wake is not None else None
                sleep_day = bedtime_day or day

                def add_wearable(metric: str, value: float, *, sleep_related: bool = False) -> None:
                    wearable.append(WearablePoint(
                        day=sleep_day if sleep_related else day,
                        metric=metric,
                        value=float(value),
                        unit=METRIC_UNITS[metric],
                        source=source,
                        device=device,
                        timezone=timezone,
                        synced_at=synced_at,
                        recorded_start=sleep_start if sleep_related else raw_stamp,
                        recorded_end=sleep_end if sleep_related else None,
                    ))

                if sleep is not None:
                    add_wearable("sleep_hours", sleep, sleep_related=True)
                if steps is not None:
                    add_wearable("steps", steps)
                if deep_sleep is not None:
                    add_wearable("deep_sleep_hours", deep_sleep, sleep_related=True)
                for metric, value in extra.items():
                    add_wearable(metric, value, sleep_related=metric in {
                        "rem_sleep_hours", "light_sleep_hours", "awake_minutes",
                    })

        with self.db:
            self.db.executemany("""
                INSERT INTO daily(day, sleep_hours, steps) VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    sleep_hours = COALESCE(excluded.sleep_hours, daily.sleep_hours),
                    steps = COALESCE(excluded.steps, daily.steps)
            """, rows)
            self.db.executemany("""
                INSERT INTO sleep_details(day, bedtime_day, deep_sleep_hours) VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    bedtime_day = COALESCE(excluded.bedtime_day, sleep_details.bedtime_day),
                    deep_sleep_hours = COALESCE(excluded.deep_sleep_hours, sleep_details.deep_sleep_hours)
            """, details)
            self.db.executemany("""
                INSERT INTO bedtime_clock(day, night, minute) VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET night = excluded.night, minute = excluded.minute
            """, bedtime_times)
            self._write_wearable(wearable)
        return len(rows)

    def _write_wearable(self, points: list[WearablePoint]) -> None:
        self.db.executemany("""
            INSERT INTO wearable_metrics(
                day, metric, value, unit, source, device, timezone, synced_at,
                recorded_start, recorded_end, sample_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(day, metric) DO UPDATE SET
                value = excluded.value,
                unit = excluded.unit,
                source = excluded.source,
                device = excluded.device,
                timezone = excluded.timezone,
                synced_at = excluded.synced_at,
                recorded_start = excluded.recorded_start,
                recorded_end = excluded.recorded_end,
                sample_count = excluded.sample_count
        """, [
            (point.day, point.metric, point.value, point.unit, point.source, point.device,
             point.timezone, point.synced_at, point.recorded_start, point.recorded_end,
             point.sample_count)
            for point in points
        ])

    def wearable_records(self, metric: str, window: Window) -> list[dict]:
        if not getattr(self, "_has_wearable", False):
            return []
        with closing(self.db.execute("""
            SELECT day, value, source, device, timezone, synced_at,
                   recorded_start, recorded_end, sample_count
            FROM wearable_metrics
            WHERE metric = ? AND day BETWEEN ? AND ?
            ORDER BY day
        """, (metric, window.start.isoformat(), window.end.isoformat()))) as cursor:
            columns = ("day", "value", "source", "device", "timezone", "synced_at",
                       "recorded_start", "recorded_end", "sample_count")
            return [dict(zip(columns, row)) for row in cursor]

    def wearable_provenance(self, metric: str, window: Window) -> dict | None:
        """Source metadata for a window, falling back to this metric's latest sync."""

        if not getattr(self, "_has_wearable", False):
            return None
        records = self.wearable_records(metric, window)
        in_window = bool(records)
        if not records:
            with closing(self.db.execute("""
                SELECT day, value, source, device, timezone, synced_at,
                       recorded_start, recorded_end, sample_count
                FROM wearable_metrics
                WHERE metric = ?
                ORDER BY synced_at DESC, day DESC
                LIMIT 1
            """, (metric,))) as cursor:
                row = cursor.fetchone()
            if row is None:
                return None
            columns = ("day", "value", "source", "device", "timezone", "synced_at",
                       "recorded_start", "recorded_end", "sample_count")
            records = [dict(zip(columns, row))]
        return {
            "sources": _unique(record["source"] for record in records),
            "devices": _unique(record["device"] for record in records),
            "timezones": _unique(record["timezone"] for record in records),
            "synced_at": max(record["synced_at"] for record in records),
            "recorded_start": min(
                (record["recorded_start"] for record in records if record["recorded_start"]),
                default=None,
            ),
            "recorded_last": max(
                (record["recorded_start"] for record in records if record["recorded_start"]),
                default=None,
            ),
            "recorded_end": max(
                (record["recorded_end"] for record in records if record["recorded_end"]),
                default=None,
            ),
            "days_in_window": len(records) if in_window else 0,
            "sample_count": sum(record["sample_count"] for record in records) if in_window else 0,
            "in_window": in_window,
        }

    def import_apple_health(
        self, path: str | Path, *, source_name: str | None = None,
        synced_at: str | None = None,
    ) -> dict:
        """Import supported fields from an Apple Health export.xml or .zip."""

        from .wearable import parse_apple_health

        result = parse_apple_health(path, source_name=source_name)
        synced_at = synced_at or _utc_now()
        points = [replace(point, synced_at=synced_at) for point in result.points]
        with self.db:
            self._write_wearable(points)
            self._write_legacy_wearable(points)
        days = sorted({point.day for point in points})
        return {
            "days": len(days),
            "metrics": {
                metric: len({point.day for point in points if point.metric == metric})
                for metric in sorted({point.metric for point in points})
            },
            "records": result.records,
            "sources": list(result.sources),
            "synced_at": synced_at,
        }

    def _write_legacy_wearable(self, points: list[WearablePoint]) -> None:
        """Keep the original sleep/steps queries usable for an Apple import."""

        for point in points:
            if point.metric == "sleep_hours":
                self.db.execute("""
                    INSERT INTO daily(day, sleep_hours) VALUES (?, ?)
                    ON CONFLICT(day) DO UPDATE SET sleep_hours = excluded.sleep_hours
                """, (point.day, point.value))
            elif point.metric == "steps":
                self.db.execute("""
                    INSERT INTO daily(day, steps) VALUES (?, ?)
                    ON CONFLICT(day) DO UPDATE SET steps = excluded.steps
                """, (point.day, int(round(point.value))))

        sleep_days = {point.day for point in points if point.metric in {"sleep_hours", "deep_sleep_hours"}}
        deep = {point.day: point.value for point in points if point.metric == "deep_sleep_hours"}
        for day in sorted(sleep_days):
            self.db.execute("""
                INSERT INTO sleep_details(day, bedtime_day, deep_sleep_hours) VALUES (?, ?, ?)
                ON CONFLICT(day) DO UPDATE SET
                    bedtime_day = COALESCE(excluded.bedtime_day, sleep_details.bedtime_day),
                    deep_sleep_hours = COALESCE(excluded.deep_sleep_hours, sleep_details.deep_sleep_hours)
            """, (day, day, deep.get(day)))

    def analysis_rows(self, window: Window) -> list[dict]:
        start, end = window.start.isoformat(), window.end.isoformat()
        columns = ("day", "steps", "sleep_hours", "bedtime_day", "deep_sleep_hours")
        if self._has_sleep_details:
            rows = self.db.execute("""
                SELECT daily.day, daily.steps, daily.sleep_hours, bedtime_day, deep_sleep_hours
                FROM daily LEFT JOIN sleep_details ON daily.day = sleep_details.day
                WHERE daily.day BETWEEN ? AND ? OR bedtime_day BETWEEN ? AND ?
                ORDER BY daily.day
            """, (start, end, start, end))
        else:
            rows = self.db.execute("""
                SELECT day, steps, sleep_hours, NULL, NULL FROM daily
                WHERE day BETWEEN ? AND ? ORDER BY day
            """, (start, end))
        return [dict(zip(columns, row)) for row in rows]

    def last_observation(self, metric: Metric, through: date) -> date | None:
        day, = self.db.execute(
            f"SELECT MAX(day) FROM daily WHERE day <= ? AND {metric.value} IS NOT NULL",
            (through.isoformat(),),
        ).fetchone()
        return date.fromisoformat(day) if day else None

    def read_series(self, metric: Metric, window: Window) -> tuple[tuple[date, float], ...]:
        with closing(self.db.execute(
            "SELECT day, sleep_hours, steps FROM daily WHERE day BETWEEN ? AND ? ORDER BY day",
            (window.start.isoformat(), window.end.isoformat()),
        )) as cursor:
            position = 1 if metric is Metric.SLEEP else 2
            return tuple((date.fromisoformat(row[0]), row[position]) for row in cursor if row[position] is not None)

    def goals(self) -> dict[Metric, float]:
        return {Metric(metric): value for metric, value in self.db.execute("SELECT metric, target FROM goals")}

    def bedtime_minutes(self, window: Window) -> tuple[int, ...]:
        if not self._has_bedtime:
            return ()
        rows = self.db.execute("""
            SELECT MIN(clock.minute) FROM bedtime_clock AS clock
            JOIN sleep_details AS sleep ON sleep.day = clock.day AND sleep.bedtime_day = clock.night
            WHERE clock.night BETWEEN ? AND ? GROUP BY clock.night HAVING COUNT(*) = 1
            ORDER BY clock.night
        """, (window.start.isoformat(), window.end.isoformat()))
        return tuple(minute for minute, in rows)

    def context(self, session: str) -> Context:
        state = self.db.execute(
            "SELECT last_metric, pending_message FROM sessions WHERE id = ?", (session,)
        ).fetchone()
        recent = self.db.execute(
            "SELECT message, reply FROM turns WHERE session = ? ORDER BY id DESC LIMIT 3", (session,)
        ).fetchall()
        last_metric = Metric(state[0]) if state and state[0] else None
        memories = ()
        if self._has_coaching:
            coaching = self.db.execute("""
                SELECT metric, details FROM coaching_memory WHERE session = ? ORDER BY updated_turn DESC, metric
            """, (session,))
            memories = tuple(CoachMemory(Metric(metric), **json.loads(details)) for metric, details in coaching)
        query = None
        if self._has_query:
            query = self.db.execute("SELECT details FROM query_context WHERE session = ?", (session,)).fetchone()
        return Context(last_metric, state[1] if state else None, tuple(reversed(recent)), self.goals(), memories,
                       json.loads(query[0]) if query else None)

    def finish_turn(
        self, session: str, message: str, reply: str, metric: Metric | None,
        pending: str | None, updates: dict[Metric, float],
        *, coaching: dict[Metric, CoachMemory] | None = None, last_query: dict | None = None,
    ) -> None:
        with self.db:
            if last_query:
                self.db.execute("INSERT OR REPLACE INTO query_context VALUES (?, ?)", (session, json.dumps(last_query)))
            else:
                self.db.execute("DELETE FROM query_context WHERE session = ?", (session,))
            self.db.executemany("""
                INSERT INTO goals(metric, target) VALUES (?, ?)
                ON CONFLICT(metric) DO UPDATE SET target = excluded.target
            """, updates.items())
            self.db.execute("""
                INSERT INTO sessions(id, last_metric, pending_message) VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET last_metric = excluded.last_metric,
                    pending_message = excluded.pending_message
            """, (session, metric, pending))
            cursor = self.db.execute(
                "INSERT INTO turns(session, message, reply) VALUES (?, ?, ?)", (session, message, reply)
            )
            for memory in (coaching or {}).values():
                fields = asdict(memory)
                fields.pop("metric")
                self.db.execute("""
                    INSERT INTO coaching_memory(session, metric, details, updated_turn) VALUES (?, ?, ?, ?)
                    ON CONFLICT(session, metric) DO UPDATE SET
                        details = excluded.details, updated_turn = excluded.updated_turn
                """, (session, memory.metric.value, json.dumps(fields, ensure_ascii=False), cursor.lastrowid))
