"""Freeze adaptations of public LifeAgentBench questions without running an agent.

Use python -m experiments.live_chat_benchmark.prepare --output <outside checkout>.
Inputs are pinned local files from the original intent experiment and Google PHA.
No source answers, model outputs, patient data or user identifiers are exported.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from experiments.intent_experiment.bench_data import FIELDS, FILES, LOCAL, SOURCES, digest, rows

ROOT = Path(__file__).resolve().parents[2]
SOURCE = SOURCES / "life.jsonl"
LEGACY = LOCAL / "cases.jsonl"
CALENDAR = ROOT / "examples/google_pha/summary.csv"
LEGACY_SHA = "1fe5ecf6db8f3eba9d569e25fb54ee80309b265dacb3d9e873bf7a23491fe056"
CALENDAR_SHA = "9ef79cff7d43c9d6949be17a304369e59d447a3a023222853b12b926e19dadfa"
COLUMNS = {
    "steps": "steps", "minutes_asleep": "sleep_minutes", "minutes_awake": "awake_minutes",
    "minutes_in_deep_sleep": "deep_sleep_minutes", "minutes_in_light_sleep": "light_sleep_minutes",
    "minutes_in_rem": "rem_sleep_minutes", "rmssd": "heart_rate_variability",
    "resting_heart_rate": "resting_heart_rate",
}
SPLITS = ("discovery", "validation", "test")
PERSON = re.compile(r"A4F_\d+")
TIME = re.compile(r"\d{4}-\d\d-\d\d(?: \d\d:\d\d:\d\d)?")
FIELD = re.compile(r"\b(" + "|".join(FIELDS) + r")\b(?: in ([a-z_]+))?")
AGG = {"average": "mean", "total": "sum", "highest": "argmax", "maximum": "argmax", "minimum": "argmin"}


def fingerprint(text):
    return digest(text.encode("utf-8"))


def anonymous(question):
    return re.sub("[^a-z0-9]+", " ", PERSON.sub("user", question).lower()).strip()


@dataclass(frozen=True, order=True)
class Task:
    field: str
    op: str
    day: str
    relation: str = ""
    threshold: float = 0

    @property
    def group(self):
        # Even different cutoffs on the same source date stay in the same partition.
        return self.field, self.op, self.day

    @property
    def family(self):
        return f"{self.op}-{FIELDS[self.field][2]}"

    @property
    def length(self):
        return {"value": 1, "compare": 2}.get(self.op, 7)


def extract(question):
    """Whitelist independent tasks. Never turn an AND condition into a single threshold."""
    q = question.replace("{", "").replace("}", "")
    times = TIME.findall(q)
    if len(set(PERSON.findall(q))) != 1 or len(times) != 1:
        return
    day = times[0][:10]
    if re.search(r"percentage|consecutive|\bif |\bwhen\b|remain|frequency|whether|divided|both|"
                 r"than yesterday|higher or lower|average of ", q, re.I):
        return
    fields = list(FIELD.finditer(q))
    for match in fields:
        field, table = match.groups()
        if table not in {None, "additional_sleep", "pa_daily_summary", "heart_rate_variability"}:
            continue
        if table is None and "pa_reports" in q and f"({field} in" not in q:
            continue
        if field == "steps" and table is None and re.search(r"during (?:Walk|Run|Bike|Swim|Yoga|Workout|Weights)", q):
            continue
        if q.startswith("How many days within"):
            cond = re.search(r"(greater|more|less|fewer|lower) than (\d+(?:\.\d+)?)", q)
            if (len(fields) == 1 and q.count(" in ") == 1 and cond and
                    not re.search(r"\band\b|\bwhile\b|\bbut\b", q)):
                relation = "gt" if cond[1] in ("greater", "more") else "lt"
                yield Task(field, "count_if", day, relation, float(cond[2]))
        elif "compared to the previous day" in q:
            if (q.startswith(("How many more ", "How much higher ")) or
                    field == "steps" and "how many more steps (steps in pa_daily_summary)" in q):
                yield Task(field, "compare", day)
        elif re.search(r"within (?:a|one) week", q, re.I):
            if not q.startswith(("Within one week starting from", "What is the average",
                                 "What is the total", "What was the highest")):
                continue
            # Require the operation immediately before this field, even in multi-part queries.
            op = AGG.get(q[:match.start()].split()[-1])
            if not op or (op.startswith("arg") and "which day" not in q):
                continue
            if op == "sum" and field in ("resting_heart_rate", "rmssd"):
                continue
            yield Task(field, op, day)
        elif (q.startswith(("On ", "What was ", "How many ")) and
              not re.search(r"more|higher|greater|fewer|increase|decrease|lower|less|same trend|"
                            r"compare|which day|highest|during (?:Walk|Run|Bike|Swim)\?$", q)):
            yield Task(field, "value", day)


def select(source, legacy):
    """One source row per task and one task per anonymized parent question."""
    ids = {int(x["id"].split(":")[1]) for x in legacy if x["source"] == "LifeAgentBench"}
    questions = [r["Query"].splitlines()[0] for r in source]
    forbidden = {anonymous(questions[i - 1]) for i in ids}
    used = {t for i in ids for t in extract(questions[i - 1])}
    candidates = {}
    for index, q in enumerate(questions, 1):
        key = anonymous(q)
        if index in ids or key in forbidden or key in candidates:
            continue
        tasks = sorted(set(extract(q)))
        if tasks:
            single = q.count(" in ") == 1 and " and " not in q.replace(" and on which day", "")
            candidates[key] = (not single, len(tasks), len(q), index, tasks)
    selected = []
    prior = used.copy()
    potential = set()
    # Give complete questions and questions with only one usable projection priority.
    for partial, _, _, index, tasks in sorted(candidates.values()):
        potential.update(tasks)
        for task in tasks:
            if task not in used:
                used.add(task)
                q = questions[index - 1]
                selected.append((task, index, q, "subquestion" if partial else "single"))
                break
    return selected, {
        "source_rows": len(source), "legacy_rows": len(legacy), "excluded_source_ids": len(ids),
        "excluded_anonymous_parents": len(forbidden), "eligible_anonymous_parents": len(candidates),
        "excluded_legacy_projections": len(prior & potential), "selected": len(selected),
        "unique_source_groups_ignoring_cutoff": len({item[0].group for item in selected}),
    }


def partition(selected, target=60):
    """Spread recurring families across splits before using any record or answer."""
    groups = defaultdict(list)
    families = defaultdict(list)
    for item in selected:
        groups[item[0].group].append(item)
    for key in sorted(groups, key=lambda k: fingerprint(str(k))):
        families[key[:2]].append(key)
    result = {s: [] for s in SPLITS}
    for split in SPLITS[:2]:
        for keys in families.values():
            if len(keys) >= 3 - SPLITS.index(split):
                result[split].extend(groups.pop(keys.pop()))
    for split in SPLITS[:2]:
        for key in sorted(groups, key=lambda k: fingerprint(split + str(k))):
            if len(result[split]) + len(groups[key]) <= target and len(families[key[:2]]) > 1:
                result[split].extend(groups.pop(key))
                families[key[:2]].remove(key)
    for items in groups.values():
        result["test"].extend(items)
    return result


def calendars(path):
    with path.open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    days = [date.fromisoformat(r["datetime"]) for r in records]
    if (any(r["bed_time"][:10] != r["datetime"] for r in records) or
            any(b - a != timedelta(days=1) for a, b in zip(days, days[1:]))):
        raise ValueError("Expected daily PHA rows aligned to the date of falling asleep")
    return dict(zip(SPLITS, (records[:45], records[45:90], records[90:])))


def assign_window(task, records, used):
    # Only check completeness, never values, ties, threshold counts or the agent's output.
    offset = int(fingerprint(str(task))[:8], 16)
    count = len(records) - task.length + 1
    for delta in range(count):
        i = (offset + delta) % count
        window = records[i:i + task.length]
        key = (task.field, task.op, window[0]["datetime"], window[-1]["datetime"])
        if key not in used and all(row[COLUMNS[task.field]].strip() for row in window):
            used.add(key)
            return key[-2:]
    raise ValueError(f"No distinct complete PHA window for {task}")


def translate(task, start, end, index):
    """Choose a Chinese wording deterministically, before seeing any predictions."""
    seed = int(fingerprint(str(index))[:8], 16)

    def fmt(day):
        d = date.fromisoformat(day)
        return day if seed % 2 else f"{d.year}年{d.month}月{d.day}日"

    label, unit, _ = FIELDS[task.field]
    if task.field == "rmssd":
        label = ("夜间心率变异性", "夜间 HRV")[seed // 2 % 2]
    elif task.field == "minutes_in_rem":
        label = ("快速眼动睡眠时长", "REM 睡眠时长")[seed // 2 % 2]
    a, b = fmt(start), fmt(end)
    if task.op == "value":
        forms = [f"{a}我的{label}是多少？", f"帮我查一下{a}的{label}。",
                 f"我想知道自己{a}那天的{label}。", f"能看看我{a}的{label}吗？"]
        if task.field == "steps":
            forms += [f"{a}我一共走了多少步？", f"帮我看看{a}走了几步。"]
        elif task.field == "minutes_asleep":
            forms += [f"{a}我睡了多久？", f"我{a}晚上睡了多长时间？"]
    elif task.op == "compare":
        forms = [f"{b}我的{label}比前一天多了或少了多少？", f"和{a}相比，{b}我的{label}变化了多少？",
                 f"帮我算算{b}的{label}和前一天比增减了多少。"]
    else:
        span = [f"从{a}开始的7天里", f"{a}到{b}这段时间", f"从{a}算起的一周里",
                f"{a}至{b}"][seed // 4 % 4]
        if task.op == "mean":
            forms = [f"{span}，我的{label}平均是多少？", f"{span}，帮我算一下平均{label}。",
                     f"{span}，我每天的{label}平均有多少？"]
        elif task.op == "sum":
            forms = [f"{span}，我的{label}加起来有多少？", f"{span}，帮我统计一下{label}总和。",
                     f"{span}，我的{label}一共是多少？"]
        elif task.op == "count_if":
            sign = ("超过", "高于") if task.relation == "gt" else ("低于", "不足")
            amount = str(task.threshold).removesuffix(".0") + unit
            forms = [f"{span}，有几天我的{label}{sign[0]}{amount}？",
                     f"{span}，帮我数数{label}{sign[1]}{amount}的有多少天？"]
        else:
            adj = ("多" if task.field == "steps" else "高" if unit != "分钟" else "长")
            if task.op == "argmin":
                adj = "短"
            forms = [f"{span}，哪天我的{label}最{adj}？具体是多少？",
                     f"{span}，我的{label}最{adj}的是哪天，有多少？"]
    return forms[seed // 16 % len(forms)]


def render(partitions, blocks):
    used = set()
    result = {}
    for split, items in partitions.items():
        result[split] = []
        for task, index, q, selection in sorted(items, key=lambda x: fingerprint(str(x[1]))):
            start, end = assign_window(task, blocks[split], used)
            _, unit, metric = FIELDS[task.field]
            case = dict(id=f"LifeAgentBench:{index}", source_id=index, source_field=task.field,
                        source_timestamp=TIME.search(q)[0], source_hash=fingerprint(anonymous(q)),
                        selection=selection, split=split, family=task.family, metric=metric,
                        operation=task.op, unit=unit, start=start, end=end,
                        question=translate(task, start, end, index))
            if task.relation:
                case.update(relation=task.relation, threshold=task.threshold)
            result[split].append(case)
    return result


def audit(cases):
    all_cases = [row for split in SPLITS for row in cases[split]]
    for fields in (("source_id",), ("source_hash",), ("question",),
                   ("metric", "operation", "start", "end")):
        if len({tuple(r[k] for k in fields) for r in all_cases}) != len(all_cases):
            raise ValueError(f"Duplicate cases by {fields}")
    groups = {}
    for r in all_cases:
        key = r["source_timestamp"][:10], r["metric"], r["operation"]
        if groups.setdefault(key, r["split"]) != r["split"]:
            raise ValueError("Source group crosses partitions")
    for first, second in zip(SPLITS, SPLITS[1:]):
        if max(r["end"] for r in cases[first]) >= min(r["start"] for r in cases[second]):
            raise ValueError("Overlapping PHA dates across partitions")
    return len(all_cases)


def build():
    url, sha = FILES["life.jsonl"]
    for path, expected in ((SOURCE, sha), (LEGACY, LEGACY_SHA), (CALENDAR, CALENDAR_SHA)):
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Unexpected input hash for {path.name}")
    legacy = rows(LEGACY)
    selected, stats = select(rows(SOURCE), legacy)
    blocks = calendars(CALENDAR)
    groups = render(partition(selected), blocks)
    stats["unique_mapped_tasks"] = audit(groups)
    legacy_families = {
        f"{r['operation'] or 'count_if'}-{r['metric']}" for r in legacy
        if r["source"] == "LifeAgentBench" and (r.get("operation") or "threshold-" in r["family"])
    }
    families = {s: {r["family"] for r in group} for s, group in groups.items()}
    manifest = {
        "dataset": "LifeAgentBench, Ye Tian et al., single_user.jsonl",
        "source": url, "source_sha256": sha, "source_id": "1-based JSONL row number",
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "pha": "https://github.com/Google-Health/consumer-health-research/tree/"
               "3e9d1e4877a54cf81ce8ef34085006952dd19601/personal_health_agent/data/sample",
        "calendar_sha256": CALENDAR_SHA, "legacy_sha256": LEGACY_SHA,
        "columns": {FIELDS[field][2]: column for field, column in COLUMNS.items()},
        "adaptations": [
            "模板翻译为第一人称中文。只读取 Query 首行。single 为单一原问，subquestion 为原题中可独立求解的一问，每行最多保留一问。",
            "按原行号、去名原问、原日期和指标及操作与阈值排重。不同阈值保留但同组。新题和旧题仍可共享指标、操作、英文题族。",
            "按指标与操作分层。日期平移到 Google PHA 单一合成人物的独立日历区，回避空值，保留起止日及窗口长度。源时间戳仅追溯用。",
            "逐日提问，按入睡日聚合该夜记录，忽略原题的具体时刻。RMSSD 用 PHA 的 heart_rate_variability 代理。睡眠单位均为分钟。",
            "阈值严格大于或小于。极值题补问具体数值，同时核对所有并列日期。差值为末日减前一日。均不沿用公开数据原答案。",
            "按指标和操作统计题族。保留模板重合，分区内记录可能重复使用。只评估中文改编题，不代表真实用户或原榜单成绩。",
        ],
        "audit": stats, "test_families_shared_with_legacy": sorted(families["test"] & legacy_families),
        "test_families_shared_with_discovery": sorted(families["test"] & families["discovery"]),
        "splits": {},
    }
    for split, group in groups.items():
        manifest["splits"][split] = {
            "count": len(group), "block": [blocks[split][k]["datetime"] for k in (0, -1)],
            **{k: dict(Counter(r[k] for r in group)) for k in ("selection", "operation", "metric", "family")},
        }
    return groups, manifest


def freeze(output):
    output = output.resolve()
    if output.is_relative_to(ROOT):
        raise ValueError("Keep benchmark data outside the checkout")
    groups, manifest = build()
    files = {}
    for split, group in groups.items():
        data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in group).encode()
        manifest["splits"][split]["sha256"] = digest(data)
        files[f"{split}.jsonl"] = data
    files["manifest.json"] = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = output / name
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError(f"Refusing to replace frozen data at {path}")
    for name, content in files.items():
        if not (output / name).exists():
            (output / name).write_bytes(content)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(freeze(args.output)["audit"], ensure_ascii=False))
