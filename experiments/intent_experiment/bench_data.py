"""Build the frozen offline benchmark, without importing the classifier to assign labels."""
import argparse
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from .phia_data import objective, questions

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT / "bench_local"
SOURCES = LOCAL / "sources"
GOALS_SHA256 = "0d27546b3199a2aa6b8f3daf2bb3a862832943eb9a5b49d1cd93cf9406c2d33f"
COACH_SHA256 = "a16eac814cc45fa8f1c16bc5a47aa47b78d3331ff8e2eebc87e5035c72a717f1"
FILES = {
    "massive.tar.gz": (
        "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz",
        "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"),
    "watch-LICENSE": (
        "https://huggingface.co/prathamkode/smartwatch-lm-0.2/resolve/"
        "263e4ea4f74bfbcdbde45baeecc960475440c713/LICENSE",
        "e75fdc07d17ec095410a12b2067afd5a491b2f1dc5fdb9b628d8e283fd9c9862"),
    "life.jsonl": (
        "https://huggingface.co/datasets/gdfwj/LifeAgentBench/resolve/"
        "a362731097161c06033d14e05ea2414002959e68/gen_data_processed/original/single_user.jsonl",
        "a291f710d38bb7420a15b909bff360229107ec5902da0488294d8bded7eec38c"),
    "move.jsonl": (
        "https://raw.githubusercontent.com/Keep-Tech/MoveBench/"
        "e829544472fbd88b6a917d3ee25764f4b56a4b51/data/test.jsonl",
        "ec816373ff7de68193b24c56afad937485d0511f034effca08bd321bb69dd423"),
    "watch-benchmark_prompts.json": (
        "https://huggingface.co/prathamkode/smartwatch-lm-0.2/resolve/"
        "263e4ea4f74bfbcdbde45baeecc960475440c713/benchmark/benchmark_prompts.json",
        "6b80dfe6eb2dc716362ecfa486b83c518ac0e2a91836722e60ab2a8294d94819"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_sources(download=False):
    SOURCES.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in FILES.items():
        path = SOURCES / name
        if download and not path.exists():
            with urlopen(url, timeout=180) as response:
                content = response.read()
            if digest(content) != expected:
                raise ValueError(f"源文件校验失败 {name}")
            path.write_bytes(content)
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"源文件校验失败 {name}")


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def key(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def skeleton(text):
    return re.sub(r"\d+", "#", key(text))


def sample(source, row_id, text, intent, family, *, split="public", **slots):
    return dict(id=f"{source}:{row_id}", source=source, split=split, text=text, expected=intent,
                family=f"{source}:{family}", **slots)


# Keys are the original single-user measure names. No user ID or measured value is retained.
FIELDS = {
    "minutes_in_rem": ("快速眼动睡眠时长", "分钟", "rem_sleep_hours"),
    "minutes_asleep": ("睡眠时长", "分钟", "sleep_hours"),
    "minutes_awake": ("夜间清醒时长", "分钟", "awake_minutes"),
    "minutes_in_light_sleep": ("浅睡时长", "分钟", "light_sleep_hours"),
    "minutes_in_deep_sleep": ("深睡时长", "分钟", "deep_sleep_hours"),
    "steps": ("步数", "步", "steps"),
    "resting_heart_rate": ("静息心率", "次/分", "resting_hr_bpm"),
    "rmssd": ("夜间HRV（RMSSD）", "毫秒", "hrv_ms"),
}


def life_cases():
    """Translate single-field templates using their English question type before inference."""
    buckets = defaultdict(list)
    for i, row in enumerate(rows(SOURCES / "life.jsonl"), 1):
        q = row["Query"].splitlines()[0]
        # Only one field from one table. Ignore all structured answers and output instructions.
        tables = re.findall(r" in (additional_sleep|pa_daily_summary|heart_rate_variability)\b", q)
        fields = re.findall(r"\b(" + "|".join(FIELDS) + r")\b", q)
        if (len(tables) != 1 or len(fields) != 1 or q.count(" in ") != 1 or
                re.search(r"\b(and|while|both|percentage)\b", q.replace("and on which day", ""))):
            continue
        dates = re.findall(r"\d{4}-\d\d-\d\d(?: \d\d:\d\d:\d\d)?", q)
        if len(dates) != 1:
            continue
        day = dates[0]
        label, unit, metric = FIELDS[fields[0]]
        week = f"从{day}算起的七天里"
        intent, op = "analyze", None
        if "compared to the previous day" in q:
            intent, op = "compare", "compare"
            if "remain the same" in q:
                versions = [f"{day}我的{label}和前一天相比，是升了、降了还是没变？",
                            f"跟前一天比，{day}这天的{label}是增加、减少还是持平？"]
                family = "direction"
            else:
                versions = [f"{day}我的{label}比前一天多了多少？", f"比起前一日，{day}的{label}高出多少？"]
                family = "difference"
        elif q.startswith("How many days within"):
            bound = re.search(r"(greater|more|less|fewer|lower) than ([\d.]+)", q)
            if not bound:
                continue
            relation = "超过" if bound[1] in {"greater", "more"} else "低于"
            condition = relation + bound[2] + unit
            family = "threshold-" + relation
            versions = [f"{week}有几天我的{label}{condition}？",
                        f"从{day}开始的一周，我的{label}{condition}的日子有多少天？"]
        elif q.startswith("How many consecutive"):
            change = "增加" if "increase" in q else "减少"
            span = week if "within a week" in q else f"从{day}开始"
            family = "consecutive-" + change
            versions = [f"{span}我的{label}连续{change}了几天？", f"{span}我的{label}有多少天连续{change}？"]
        elif q.startswith("What was the highest"):
            family, op = "peak-day", "argmax"
            versions = [f"{week}我的{label}最高是多少，出现在几号？", f"{week}哪天的{label}最高，具体是多少？"]
        elif q.startswith("What is the average"):
            family, op = "average", "mean"
            versions = [f"{week}我的{label}平均是多少？", f"从{day}起一周的{label}均值是多少？"]
        elif q.startswith("What is the total"):
            family, op = "total", "sum"
            versions = [f"{week}我的{label}一共是多少？", f"从{day}起一周的{label}加起来是多少？"]
        elif q.startswith(("How many {", "What was ")) and "week" not in q:
            family = "at-time" if ":" in day else "on-date"
            intent, op = "query", "value"
            when = f"{day}开始的那次睡眠中" if ":" in day else day
            versions = [f"{when}我的{label}是多少？", f"我在{when}的{label}有多少？",
                        f"查一下{when}记录的{label}。"]
        else:
            continue
        buckets[(family, metric)].append((i, intent, op, versions))
    for (family, metric), group in sorted(buckets.items()):
        # Bound template dominance and use a deterministic order independent of the system's output.
        for j, (i, intent, op, versions) in enumerate(sorted(group, key=lambda x: digest(str(x[0]).encode()))[:6]):
            yield sample("LifeAgentBench", i, versions[j % len(versions)], intent, family + "-" + metric,
                         metric=metric, operation=op)


# For the Google PHIA source, keep only new, single-measure families outside
# the in-context bank's sleep duration / steps templates.
PHIA_FIELDS = {
    "浅睡时长": "light_sleep_hours", "深睡时长": "deep_sleep_hours", "夜间清醒时长": "awake_minutes",
    "快速眼动睡眠时长": "rem_sleep_hours", "活动区间分钟数": "active_minutes",
    "静息心率": "resting_hr_bpm", "心率变异性": "hrv_ms",
}
STATS = {"最高值": "max", "最低值": "min", "中位数": "median", "平均值": "mean",
         "标准差": "stddev", "总和": "sum"}


def phia_cases():
    bank = {r["source_id"] for r in rows(ROOT / "phia_zh/extra.jsonl")}
    originals = list(questions(ROOT / "phia_zh/source"))
    used = {skeleton(q) for book, row, q in originals if f"{book}:{row}" in bank}
    for book, row, q in originals:
        if book != "Objective" or skeleton(q) in used:
            continue
        translated = objective(q)
        if not translated:
            continue
        text = translated[0]
        match = re.fullmatch(r"(昨天|今天|过去一周|(?:最近|过去)\d+天)我的(.+?)(?:的(.+?))?是多少？", text)
        if not match or match[2] not in PHIA_FIELDS:
            continue
        when, field, stat = match.groups()
        metric = PHIA_FIELDS[field]
        if when in {"昨天", "今天"} and stat:
            continue
        if stat == "总和" and metric in {"hrv_ms", "resting_hr_bpm"}:
            continue
        op = STATS[stat] if stat else "value"
        yield sample("PHIA", f"{book}:{row}", text, "analyze" if stat else "query",
                     f"{metric}-{op}", metric=metric, operation=op)


def native_cases():
    # MoveBench tasks go in an independent transfer set. Questions can involve
    # multiple actions, injuries and unsupported sports, even when one task dominates.
    transfer = {"DA": "explain", "PG": "plan", "QA": "knowledge"}
    for r in rows(SOURCES / "move.jsonl"):
        category, kind = r["problem_id"].split("_")
        if kind.startswith("OQ"):
            yield sample("MoveBench", r["problem_id"], r["problem"]["question"],
                         transfer[category], category, split="transfer")
    with tarfile.open(SOURCES / "massive.tar.gz") as archive:
        data = archive.extractfile("1.1/data/zh-CN.jsonl")
        for line in data:
            r = json.loads(line)
            if r["partition"] == "test" and r["scenario"] in {
                "alarm", "calendar", "weather", "transport", "email", "iot", "music", "play", "news", "datetime"
            }:
                yield sample("MASSIVE", r["id"], r["utt"], "unknown", r["intent"], split="rejection")


def watch_cases():
    # Translated from Pratham Kode's smartwatch-lm-0.2, MIT. See sources/watch-LICENSE.
    translations = {
        "SET_STEP_GOAL": ("我想把默认每天的步数目标改成一万步，能帮我更新吗？", "manage_goal"),
        "GET_SLEEP": ("嗨，我昨天晚上睡了多长时间？", "query"),
        "GET_ACTIVE_MINUTES": ("我今天的活动分钟数有多少了？", "query"),
    }
    for row in json.loads((SOURCES / "watch-benchmark_prompts.json").read_text()):
        label = row["expected_intent"]
        if label in translations:
            text, expected = translations[label]
            yield sample("Watch", row["id"], text, expected, label)
        elif row["prompt"] == "How many steps have I taken today?":
            yield sample("Watch", row["id"], "我今天已经走了多少步了？", "query", label)


def local_cases():
    """Each line is a distinct, authored utterance. No combinatorial sentence expansion."""
    for line in (ROOT / "challenge_zh.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            expected, family, history = line[1:-1].split()
            continue
        uid = digest((history + "\n" + line).encode())[:16]
        yield sample("Qibu", uid, line, expected, family, split="challenge", history=history)


def exclusions():
    from .compare import ROUTES
    from health_agent.router import _EXAMPLES

    texts = [row[0] for row in ROUTES] + [s for values in _EXAMPLES.values() for s in values]
    for part in ("train", "valid", "test"):
        for path in (ROOT / "data" / f"{part}_rows.jsonl", ROOT / "cloud_data" / f"{part}.jsonl"):
            texts.extend(r["text"] for r in rows(path))
    texts.extend(r["text"] for r in rows(ROOT / "phia_zh/extra.jsonl"))
    return {skeleton(t) for t in texts}


def build():
    blocked, seen, families, skipped = exclusions(), set(), Counter(), Counter()
    cases = []
    for source in (life_cases, phia_cases, native_cases, watch_cases, local_cases):
        for r in sorted(source(), key=lambda x: digest(x["id"].encode())):
            norm, family = key(r["text"]), r["family"]
            if not norm or skeleton(r["text"]) in blocked:
                skipped["overlap_or_empty"] += 1
                continue
            if norm in seen:
                skipped["duplicate"] += 1
                continue
            limit = {"PHIA": 3, "MASSIVE": 4}.get(r["source"])
            if limit and families[family] >= limit:
                skipped["family_cap"] += 1
                continue
            seen.add(norm)
            families[family] += 1
            cases.append(r)
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("duplicate IDs")
    return cases, skipped


def verify_goals():
    """Optional provenance audit for the local translations of all progress requests."""
    import duckdb

    path = SOURCES / "coach.parquet"
    translated = LOCAL / "goals_zh.jsonl"
    if digest(path.read_bytes()) != COACH_SHA256 or digest(translated.read_bytes()) != GOALS_SHA256:
        raise ValueError("目标加测文件校验失败")
    source = {}
    for i, (payload,) in enumerate(duckdb.read_parquet(str(path)).project("messages").fetchall()):
        messages = json.loads(payload)
        tools = [t["function"]["name"] for t in messages[-1].get("tool_calls", [])]
        if tools == ["get_step_goal_progress"]:
            source[f"FitnessCoach:train:{i}"] = digest(messages[1]["content"].encode())
    tests = rows(translated)
    if source != {r["id"]: r["english_sha256"] for r in tests} or len(tests) != 37:
        raise ValueError("目标加测与原始工具标签不一致")
    blocked = exclusions() | {skeleton(x["text"]) for x in rows(LOCAL / "cases.jsonl")}
    if any(skeleton(r["text"]) in blocked or r["expected"] != "review_goal" for r in tests):
        raise ValueError("目标加测重复或错标")
    print("Verified", len(tests), "get_step_goal_progress requests")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--download", action="store_true", help="download and verify missing public data")
    p.add_argument("--verify-goals", action="store_true", help="核对独立加测与源语料，需要 duckdb")
    args = p.parse_args()
    if args.verify_goals:
        verify_goals()
        return
    check_sources(args.download)
    cases, skipped = build()
    data = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in cases).encode()
    dest = LOCAL / "cases.jsonl"
    dest.write_bytes(data)
    manifest = dict(sha256=digest(data), sources=FILES, total=len(cases),
                    distribution=Counter(r["expected"] for r in cases),
                    counts=Counter(r["source"] for r in cases), exclusions=skipped,
                    note="Public inputs retain upstream licenses. Local evaluation only. No training.")
    (LOCAL / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(dest, manifest["sha256"], len(cases), manifest["counts"], manifest["distribution"])


if __name__ == "__main__":
    main()
