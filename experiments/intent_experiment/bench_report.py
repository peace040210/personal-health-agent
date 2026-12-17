"""Validate frozen predictions, compare paired decisions, and export per-case evidence."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from statistics import mean

from health_agent.domain import BusinessIntent
from health_agent.router import Router, INTENT_CHOICES
from .bench_data import LOCAL, digest, rows
from .bench_run import AS_OF, MODES, predict


def validate(cases, predictions, fingerprint):
    if len(cases) != len(predictions) or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("不完整或重复的样本")
    for x, p in zip(cases, predictions, strict=True):
        if x["id"] != p["id"] or p["sha256"] != fingerprint:
            raise ValueError("题目顺序或版本不一致")
        BusinessIntent(x["expected"])
        BusinessIntent(p["predicted"])


def load(goals=False):
    source = LOCAL / ("goals_zh.jsonl" if goals else "cases.jsonl")
    cases = rows(source)
    if goals:
        cases = [{**r, "id": r["id"] + "-" + h, "history": h} for h in ("none", "target") for r in cases]
    fingerprint = digest(source.read_bytes())
    for mode in MODES:
        predictions = rows(LOCAL / (f"goals-{mode}.jsonl" if goals else f"{mode}.jsonl"))
        validate(cases, predictions, fingerprint)
        for x, result in zip(cases, predictions, strict=True):
            x[mode] = result
    return cases


def hit(row, mode):
    return row[mode]["predicted"] == row["expected"]


def score(cases, mode):
    matrix = Counter((r["expected"], r[mode]["predicted"]) for r in cases)
    by_label = {}
    for label in BusinessIntent:
        support = sum(n for (actual, _), n in matrix.items() if actual == label)
        predicted = sum(n for (_, pred), n in matrix.items() if pred == label)
        tp = matrix[label, label]
        by_label[label] = dict(n=support, correct=tp, predicted=predicted,
                               precision=tp / predicted if predicted else 0,
                               recall=tp / support if support else 0,
                               f1=2 * tp / (support + predicted) if support + predicted else 0)
    calls = [r for r in cases if r[mode]["model_choices"]]
    groups = defaultdict(list)
    for r in cases:
        groups[r["family"]].append(hit(r, mode))
    return dict(total=len(cases), correct=sum(hit(r, mode) for r in cases),
                accuracy=mean(hit(r, mode) for r in cases),
                macro_f1=mean(v["f1"] for v in by_label.values()) if all(v["n"] for v in by_label.values()) else None,
                family_mean=mean(mean(values) for values in groups.values()), families=len(groups),
                calls=sum(len(r[mode]["model_choices"]) for r in calls), triggered=len(calls),
                invalid=sum(r[mode]["invalid"] for r in cases),
                retrieval=sum(r[mode]["retrieval"] for r in cases),
                unexpected_proposals=sum(r[mode]["proposal"] for r in cases
                                         if r["expected"] not in {"manage_goal", "memory"}),
                by_label=by_label,
                confusion={label: {pred: matrix[label, pred] for pred in BusinessIntent} for label in BusinessIntent})


def paired(cases, before, after):
    difference = Counter("fixed" if hit(x, after) else "lost" for x in cases if hit(x, before) != hit(x, after))
    return dict(fixed=difference["fixed"], lost=difference["lost"],
                changed=sum(x[before]["predicted"] != x[after]["predicted"] for x in cases))


def expected_window(row):
    """Independent calendar check at daily resolution. Skip open-ended streaks."""
    if row["source"] == "LifeAgentBench":
        day = date.fromisoformat(re.search(r"\d{4}-\d\d-\d\d", row["text"])[0])
        if row["expected"] == "compare":
            return [[str(day - timedelta(days=1)), str(day - timedelta(days=1))], [str(day), str(day)]]
        if row["expected"] == "query":
            return [[str(day), str(day)]]
        if "七天" in row["text"] or "一周" in row["text"]:
            return [[str(day), str(day + timedelta(days=6))]]
    if row["source"] == "PHIA":
        text = row["text"]
        if text.startswith(("昨天", "今天")):
            day = AS_OF - timedelta(days=int(text.startswith("昨天")))
            return [[str(day), str(day)]]
        length = 7 if text.startswith("过去一周") else int(re.search(r"(\d+)天", text)[1])
        return [[str(AS_OF - timedelta(days=length - 1)), str(AS_OF)]]


def slots(cases, mode):
    checked = Counter()
    for x in cases:
        p = x[mode]
        window = expected_window(x)
        op = x.get("operation")
        if not op and ":threshold-" in x["family"]:
            op = "count_if"
        if not (window and op and x.get("metric")):
            continue
        correct = dict(intent=hit(x, mode), metric=p["metrics"] == [x["metric"]], operation=p["operation"] == op,
                       window=p["windows"] == window)
        checked.update(total=1, complete=int(all(correct.values()) and p["status"] == "active"), **correct)
    return dict(checked)


class Forced:
    """Diagnostic only. No forced result contributes to the measured accuracy."""
    def __init__(self, choice):
        self.choice = choice

    def choose(self, *_):
        return self.choice


def diagnose(row):
    if hit(row, "lora"):
        return "correct"
    count = len(row["lora"]["model_choices"])
    if not count:
        return "no_call"
    if count > 1:
        return "multi_call"
    # For one invocation, try every legal model label, holding the router and context fixed.
    # This tests representability only. It cannot tell how well retraining would generalize.
    for choice in INTENT_CHOICES:
        router = Router(Forced(choice), evidence=True, coaching=True, local_knowledge=True)
        p = predict(router, row["text"], row.get("history", "none"))
        if p["predicted"] == row["expected"]:
            return "reachable"
    return "unreachable"


def summarize(cases):
    result = {}
    for x in cases:
        x["diagnosis"] = diagnose(x)
        for key in ("all", x["split"], x["source"]):
            result.setdefault(key, []).append(x)
        if x["source"] != "Qibu":
            result.setdefault("public_all", []).append(x)
        else:
            name = "single" if x["history"] == "none" else "followup"
            result.setdefault(name, []).append(x)
    if "goals" in result:
        result = {h: [x for x in cases if x["history"] == h] for h in ("none", "target")}
    return {key: dict(scores={m: score(group, m) for m in MODES},
                      slots={m: slots(group, m) for m in MODES}, diagnostics=Counter(x["diagnosis"] for x in group),
                      base_to_lora=paired(group, "base", "lora"), rules_to_lora=paired(group, "rules", "lora"))
            for key, group in result.items()}


def export(cases, result, name):
    (LOCAL / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with (LOCAL / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["题号", "分组", "题型", "前文", "问题", "预期意图", "规则", "基座", "LoRA",
                         "LoRA调用次数", "LoRA操作", "LoRA状态", "误差归因", "预期时间", "LoRA时间"])
        for x in cases:
            q = x["text"]
            if q.lstrip().startswith(("=", "+", "-", "@")):
                q = "'" + q
            writer.writerow([x["id"], x["split"], x["family"], x.get("history", "none"), q, x["expected"],
                             *(x[m]["predicted"] for m in MODES), len(x["lora"]["model_choices"]),
                             x["lora"]["operation"], x["lora"]["status"], x["diagnosis"],
                             expected_window(x), x["lora"]["windows"]])
    for key, data in result.items():
        print(key, *(f"{v['correct']}/{v['total']}" for v in data["scores"].values()), dict(data["diagnostics"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--goals", action="store_true")
    args = parser.parse_args()
    cases = load(args.goals)
    export(cases, summarize(cases), "goals-report" if args.goals else "report")


if __name__ == "__main__":
    main()
