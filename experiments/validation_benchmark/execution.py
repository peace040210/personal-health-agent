"""Execute two fixed analysis programs via the unmodified macOS project sandbox.

Run python -m experiments.validation_benchmark.execution --output ../execution-report
Use --limit 2 for a smoke check per dataset. The correction is scripted. This
tests the verifier and its feedback path without measuring LLM performance.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import date
from itertools import islice
from pathlib import Path

from health_agent.ds_analysis import SandboxDataScience
from health_agent.ds_sandbox import PythonSandbox

from .run import DAYS, SHA256, aggregate, datasets, observations, plans, source_rows

REFERENCE = '''def analysis(rows, plan):
    align = plan["alignment"]
    field = plan["sleep_metric"]
    start, end = plan["start"], plan["end"]
    counts = {r["day"]: r["steps"] for r in rows if start <= r["day"] <= end and r["steps"] is not None}
    hours = {r[align]: r[field] for r in rows if r[align] is not None and r[field] is not None}
    paired = [d for d in counts if d in hours]
    if plan["threshold"] == "median":
        values = [counts[d] for d in paired]
        threshold = median(values)
        high = [d for d in paired if counts[d] > threshold]
    else:
        threshold = plan["step_goal"]
        high = [d for d in paired if counts[d] >= threshold]
    upper = [hours[d] for d in high]
    lower = [hours[d] for d in paired if d not in high]
    a, b = mean(upper), mean(lower)
    return {"paired_days": len(paired), "step_cutoff": threshold, "high_days": len(upper),
            "other_days": len(lower), "high_mean_hours": a, "other_mean_hours": b,
            "difference_hours": a - b}
'''
WRONG_DATE = REFERENCE.replace(
    'align = plan["alignment"]',
    'align = "day" if plan["alignment"] == "bedtime_day" else "bedtime_day"'
)


class ScriptedPlan:
    """Supply one fixed candidate and, only on date-related feedback, its preset repair."""
    def __init__(self, faulty):
        self.faulty = faulty
        self.feedback_received = None

    def structured(self, system, payload, schema, **kwargs):
        if "scope" in payload:
            return dict(payload["scope"], minimum_per_group=2, approach="Use the planned sleep date.")
        if "result" in payload:
            return {"decision": "summary", "feedback": ""}
        attempt = payload.get("previous_attempt")
        if attempt is None:
            return {"code": WRONG_DATE if self.faulty else REFERENCE}
        if self.faulty and attempt["number"] == 1:
            self.feedback_received = attempt["feedback"]
            if (attempt["status"] == "result_error" and attempt["code"] == WRONG_DATE
                    and "date alignment" in self.feedback_received):
                return {"code": REFERENCE}
        return None


class RecordedSandbox(PythonSandbox):
    """Retain outputs omitted from the normal trace. Delegate every execution to PythonSandbox."""
    def __init__(self):
        self.calls = []

    def run(self, code, rows, plan):
        if code not in (REFERENCE, WRONG_DATE):
            raise ValueError("Only the two fixed programs may run")
        execution = super().run(code, rows, plan)
        if execution.status == "unavailable":
            raise RuntimeError(execution.feedback)
        self.calls.append(dict(program="wrong_date" if code == WRONG_DATE else "reference",
                               status=execution.status, output=execution.output))
        return execution


def differences(actual, oracle):
    """Compare raw integer-minute oracle with sandbox float-hour arithmetic."""
    if actual is None:
        return ["no_output"]
    changed = set(actual.keys() ^ oracle.keys())
    for k in oracle.keys() & actual.keys():
        value = actual[k]
        if type(value) not in (int, float):
            changed.add(k)
        elif k.endswith("_days"):
            if type(value) is not int or value != oracle[k]:
                changed.add(k)
        elif not math.isclose(value, oracle[k], rel_tol=0, abs_tol=1e-10):
            changed.add(k)
    return sorted(changed)


def trial(store, window, alignment, metric, goal, oracle, *, faulty):
    script = ScriptedPlan(faulty)
    analyst = SandboxDataScience(store, script)
    analyst.sandbox = sandbox = RecordedSandbox()
    answer = analyst.compare(window, alignment=alignment, sleep_metric=metric,
                             threshold="goal" if goal is not None else "median", step_goal=goal,
                             question="", subquery="")
    if answer.status == "unavailable":
        raise RuntimeError(answer.reply)
    return dict(status=answer.status, attempts=[a.status for a in answer.attempts], executions=sandbox.calls,
                feedback_sent=answer.attempts[0].feedback if answer.attempts else None,
                feedback_received=script.feedback_received, released=answer.result,
                final_correct=answer.status == "ok" and not differences(answer.result, oracle))


def scenario(store, db, window, alignment, metric, goal, samples):
    expected = aggregate(samples, goal)
    other = "day" if alignment == "bedtime_day" else "bedtime_day"
    mutated = aggregate(observations(db, window, other, metric), goal)
    reference = trial(store, window, alignment, metric, goal, expected, faulty=False)
    faulty = trial(store, window, alignment, metric, goal, expected, faulty=True)
    raw = faulty["executions"][0]["output"] if faulty["executions"] else None
    changed = differences(raw, expected)
    return dict(start=str(window.start), end=str(window.end), alignment=alignment, metric=metric,
                goal=goal, expected=expected, reference=reference, faulty=faulty, changed=changed,
                first_matches_fault_oracle=not differences(raw, mutated),
                sign_flip=bool(raw and raw["difference_hours"] * expected["difference_hours"] < 0))


def score(row):
    good, bad = row["reference"], row["faulty"]
    first = bad["attempts"][:1]
    feedback = bad["feedback_received"]
    fields = row["changed"]
    changed = bool(fields) and row["first_matches_fault_oracle"]
    raw_equivalent = not fields and row["first_matches_fault_oracle"]
    return Counter(
        windows=1,
        executions=len(good["executions"]) + len(bad["executions"]),
        successful_executions=sum(e["status"] == "ok" for e in good["executions"] + bad["executions"]),
        reference_verified=int(good["attempts"] == ["verified"] and good["final_correct"]),
        wrong_date_matches_fault_oracle=int(row["first_matches_fault_oracle"]),
        wrong_date_changed=int(changed),
        wrong_date_rejected=int(changed and first == ["result_error"]),
        sign_flips=int(row["sign_flip"]),
        feedback_received=int(bool(feedback) and bad["feedback_sent"] == feedback),
        feedback_names_changed_fields=int(changed and bool(feedback) and all(k in feedback for k in fields)),
        preset_repairs_executed=int(len(bad["executions"]) == 2 and bad["executions"][1]["program"] == "reference"),
        preset_repairs_verified=int(changed and bad["attempts"] == ["result_error", "verified"]
                                    and bad["final_correct"]),
        equivalent_accepted=int(raw_equivalent and bad["attempts"] == ["verified"] and bad["final_correct"]),
        incorrect_releases=sum(v["status"] == "ok" and not v["final_correct"] for v in (good, bad)),
    )


def run(output, limit=None):
    if not PythonSandbox().available:
        raise RuntimeError("The project requires the macOS sandbox. No fallback execution is permitted.")
    rows = source_rows()
    total = len(rows) - DAYS + 1
    if limit is not None and not 1 <= limit <= total:
        raise ValueError(f"limit must be between 1 and {total}")
    start = date.fromisoformat(rows[0]["datetime"])
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(source_sha256=SHA256, window_days=DAYS, windows_per_variant=limit or total,
                   reference_sha256=hashlib.sha256(REFERENCE.encode()).hexdigest(),
                   wrong_date_sha256=hashlib.sha256(WRONG_DATE.encode()).hexdigest(), counts={})
    with (output / "cases.jsonl").open("w", encoding="utf-8") as handle:
        for variant, db, store in datasets(rows):
            counts = Counter()
            for plan in islice(plans(db, start, len(rows)), limit):
                row = dict(variant=variant, **scenario(store, db, *plan))
                handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                counts.update(score(row))
                if counts["windows"] % 50 == 0:
                    handle.flush()
                    print(variant, counts["windows"], flush=True)
            summary["counts"][variant] = counts
    (output / "report.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.limit), indent=2, sort_keys=True))
