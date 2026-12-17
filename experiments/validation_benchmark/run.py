"""Exercise the production result verifier without a model or code execution.

Run from the repository root with
python -m experiments.validation_benchmark.run --output ../validation-report
The source is one synthetic PHA subject. Rolling windows and output mutations
are correlated test scenarios, never independent public questions.
"""
import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from health_agent.domain import Window
from health_agent.ds_analysis import SandboxDataScience
from health_agent.ds_sandbox import Execution
from health_agent.store import Store

SOURCE = Path(__file__).resolve().parents[2] / "examples/google_pha/summary.csv"
SHA256 = "9ef79cff7d43c9d6949be17a304369e59d447a3a023222853b12b926e19dadfa"
DAYS = 28
COLUMNS = ("datetime", "steps", "bed_time", "sleep_minutes", "deep_sleep_minutes")


def delayed_records(rows):
    """Record each sleep on the next day. Deterministically omit a subset of observations."""
    start = date.fromisoformat(rows[0]["datetime"])
    for i in range(len(rows) + 1):
        record = dict.fromkeys(COLUMNS, "")
        record["datetime"] = (start + timedelta(days=i)).isoformat()
        if i < len(rows) and i % 11 != 0:
            record["steps"] = rows[i]["steps"]
        if i > 0 and i % 13 != 0:
            for key in COLUMNS[2:]:
                record[key] = rows[i - 1][key]
        yield record


def populate(db, rows):
    """Independent raw-minute table, separate from Store and its date conversion."""
    db.execute("CREATE TABLE facts(day TEXT PRIMARY KEY, steps INTEGER, bedtime_day TEXT, "
               "sleep_minutes INTEGER, deep_sleep_minutes INTEGER)")
    db.executemany("INSERT INTO facts VALUES (?,?,?,?,?)", (
        (r["datetime"], r["steps"] or None, r["bed_time"][:10] or None,
         r["sleep_minutes"] or None, r["deep_sleep_minutes"] or None)
        for r in rows))


def observations(db, window, alignment, metric, *, zero_fill=False):
    """Pair by a calendar join. Values stay in whole minutes until final aggregation."""
    if alignment not in ("day", "bedtime_day") or metric not in ("sleep_hours", "deep_sleep_hours"):
        raise ValueError("invalid test scope")
    minutes = metric.replace("_hours", "_minutes")
    where = "" if zero_fill else f"AND s.steps IS NOT NULL AND n.{minutes} IS NOT NULL"
    return db.execute(f"""
        SELECT s.day, coalesce(s.steps, 0), coalesce(n.{minutes}, 0)
        FROM facts s LEFT JOIN facts n ON s.day = n.{alignment}
        WHERE s.day BETWEEN ? AND ? {where}
        ORDER BY s.steps, s.day
    """, (window.start.isoformat(), window.end.isoformat())).fetchall()


def aggregate(samples, goal, *, invert_boundary=False):
    """Compute the seven result fields using ordered rows, integer sums and exact cutoffs."""
    n = len(samples)
    if n < 4:
        raise ValueError("A comparison needs at least four paired days")
    ordered = sorted(samples, key=lambda x: x[1])
    boundary = goal if goal is not None else (ordered[(n - 1) // 2][1] + ordered[n // 2][1]) / 2
    inclusive = (goal is not None) != invert_boundary
    split = sum(steps < boundary or (not inclusive and steps == boundary) for _, steps, _ in ordered)
    if not 2 <= split <= n - 2:
        raise ValueError("Plan requires at least two observations per group")
    low_minutes = sum(row[2] for row in ordered[:split])
    high_minutes = sum(row[2] for row in ordered[split:])
    return dict(paired_days=n, step_cutoff=boundary, high_days=n - split, other_days=split,
                high_mean_hours=high_minutes / (60 * (n - split)),
                other_mean_hours=low_minutes / (60 * split),
                difference_hours=(high_minutes * split - low_minutes * (n - split)) / (60 * split * (n - split)))


def perturbations(db, window, alignment, metric, goal, samples, expected):
    wrong_day = "day" if alignment == "bedtime_day" else "bedtime_day"
    wrong_metric = "sleep_hours" if metric == "deep_sleep_hours" else "deep_sleep_hours"
    shortened = Window(window.start, window.end - timedelta(days=1))
    yield "wrong_date_key", aggregate(observations(db, window, wrong_day, metric), goal)
    yield "exclude_end", aggregate(observations(db, shortened, alignment, metric), goal)
    yield "missing_as_zero", aggregate(observations(db, window, alignment, metric, zero_fill=True), goal)
    yield "wrong_metric", aggregate(observations(db, window, alignment, wrong_metric), goal)
    yield "wrong_boundary", aggregate(samples, goal, invert_boundary=True)
    yield "reverse_difference", dict(expected, difference_hours=-expected["difference_hours"])
    yield "wrong_count", dict(expected, paired_days=len(samples) + 1)
    # Deliberately change the pairing without changing the seven observable fields.
    # This probes whether an aggregate-only check can certify the underlying assignments.
    first = samples[0]
    j = next(j for j in range(1, expected["other_days"]) if samples[j][2] != first[2])
    swapped = samples.copy()
    swapped[0] = (*first[:2], samples[j][2])
    swapped[j] = (*samples[j][:2], first[2])
    yield "within_group_swap", aggregate(swapped, goal)


class Replay:
    """Supply inert result fixtures. No generated Python is accepted or executed."""
    available = True

    def __init__(self, candidate):
        self.candidate = candidate

    def structured(self, system, payload, schema, **kwargs):
        if "scope" in payload:
            return dict(payload["scope"], minimum_per_group=2, approach="Offline fixture")
        if "result" in payload:
            return {"decision": "summary", "feedback": ""}
        if "previous_attempt" in payload:
            return None  # No further candidate. Only the first result is scored.
        return {"code": "fixture"}

    def run(self, code, rows, plan):
        if code != "fixture":
            raise ValueError("Only fixture results are allowed")
        return Execution("ok", self.candidate)


def verdict(store, window, alignment, metric, goal, candidate):
    replay = Replay(candidate)
    ds = SandboxDataScience(store, replay)
    ds.sandbox = replay
    result = ds.compare(window, alignment=alignment, sleep_metric=metric,
                        threshold="goal" if goal is not None else "median", step_goal=goal,
                        question="", subquery="")
    if not result.attempts:
        return result.status
    first = result.attempts[0].status
    if (first == "verified") != (result.status == "ok" and result.result == candidate):
        raise AssertionError("The released result disagrees with the verification trace")
    return first


def plans(db, start, count):
    """Use identical windows and thresholds in the fixture and live sandbox runs."""
    for i in range(count - DAYS + 1):
        first = start + timedelta(days=i)
        window = Window(first, first + timedelta(days=DAYS - 1))
        alignment = "bedtime_day" if i % 2 else "day"
        metric = "deep_sleep_hours" if (i // 2) % 2 else "sleep_hours"
        samples = observations(db, window, alignment, metric)
        # Alternate median, a fixed goal, and an observed step value to cover ties.
        goal = (None, 8000, samples[len(samples) // 2][1])[(i // 4) % 3]
        yield window, alignment, metric, goal, samples


def evaluate(store, db, variant, start, count):
    for window, alignment, metric, goal, samples in plans(db, start, count):
        expected = aggregate(samples, goal)
        cases = [("control", expected), *perturbations(db, window, alignment, metric, goal, samples, expected)]
        for fault, candidate in cases:
            changed = [key for key in expected if candidate[key] != expected[key]]
            status = verdict(store, window, alignment, metric, goal, candidate)
            kind = "control" if fault == "control" else "changed" if changed else "equivalent"
            yield dict(variant=variant, start=str(window.start), end=str(window.end), alignment=alignment,
                       metric=metric, goal=goal, fault=fault, kind=kind, status=status,
                       changed=changed, candidate=candidate, expected=expected)


def source_rows():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected PHA sample revision")
    with SOURCE.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def datasets(rows):
    with TemporaryDirectory() as temp:
        delayed = list(delayed_records(rows))
        path = Path(temp) / "delayed.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(delayed)
        for variant, source, data in (("original", SOURCE, rows), ("delayed_gaps", path, delayed)):
            with closing(sqlite3.connect(":memory:")) as db, closing(Store(":memory:")) as store:
                populate(db, data)
                store.import_csv(source)
                yield variant, db, store


def run(output):
    rows = source_rows()
    start = date.fromisoformat(rows[0]["datetime"])
    output.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    changed_with_equal_counts = Counter()
    sign_flips = Counter()
    with (output / "cases.jsonl").open("w", encoding="utf-8") as out:
        for variant, db, store in datasets(rows):
            for row in evaluate(store, db, variant, start, len(rows)):
                out.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                outcome = f"{row['kind']}_{row['status']}"
                for key in ("all", variant, row["fault"], variant + "/" + row["fault"]):
                    counts[key][outcome] += 1
                if row["kind"] == "changed":
                    if not any(k.endswith("_days") for k in row["changed"]):
                        changed_with_equal_counts[row["fault"]] += 1
                    if row["candidate"]["difference_hours"] * row["expected"]["difference_hours"] < 0:
                        sign_flips[row["fault"]] += 1
    summary = dict(source=SOURCE.name, sha256=SHA256, days=len(rows), window_length=DAYS,
                   distinct_windows=len(rows) - DAYS + 1, counts=counts,
                   changed_with_equal_counts=changed_with_equal_counts, sign_flips=sign_flips)
    (output / "report.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(json.dumps(run(parser.parse_args().output), indent=2, sort_keys=True))
