"""Offline, budget-matched DE policy transfer. Freeze the challenger before scoring test."""
import argparse
import json
import random
from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from statistics import mean

from health_agent.skill_evolution import _candidate, _materialize, evaluate_golden
from health_agent.skills import SkillRegistry

from .retrieval import DIRECT, LIMIT, ArticleIndex, Quote, policy_plan, replay
from .source import Dataset, Example, FINGERPRINT, REVISION, URL

BASE = "legacy"


def span_f1(predicted: tuple[int, int], target: tuple[int, int]) -> float:
    a, b = predicted
    x, y = target
    overlap = max(0, min(b, y) - max(a, x))
    return 2 * overlap / (b - a + y - x)


def score(example: Example, text: str, quotes: list[Quote], trace: list[int]) -> dict:
    verified = (len(trace) <= 2 and len(quotes) <= LIMIT
                and all(q.verified(example.prompt.article, text) for q in quotes))
    spans = [(q.start, q.end) for q in quotes]
    scores = [max(span_f1(span, gold) for gold in example.gold) for span in spans] if verified else []
    rank = next((i for i, value in enumerate(scores, 1) if value >= .5), 0)
    return dict(article=example.prompt.article, trace=trace, verified=verified,
                spans=spans, rank=rank, best_f1=max(scores, default=0))


def summary(rows):
    return dict(prompts=len(rows), articles=len({r["article"] for r in rows.values()}),
                hit1=sum(r["rank"] == 1 for r in rows.values()),
                hit3=sum(bool(r["rank"]) for r in rows.values()),
                rate=mean(bool(r["rank"]) for r in rows.values()),
                mrr3=mean(1 / r["rank"] if r["rank"] else 0 for r in rows.values()),
                mean_best_f1=mean(r["best_f1"] for r in rows.values()),
                empty=sum(not r["spans"] for r in rows.values()),
                queries=sum(len(r["trace"]) for r in rows.values()),
                quotes=sum(len(r["spans"]) for r in rows.values()),
                guard_failures=sum(not r["verified"] for r in rows.values()))


def paired(base, trial, bootstrap=False):
    if not base or base.keys() != trial.keys():
        raise ValueError("Cannot compare different prompt sets")
    groups = defaultdict(list)
    gains, losses = [], []
    for key, old in base.items():
        new = trial[key]
        if new["article"] != old["article"]:
            raise ValueError("Different source articles")
        change = int(bool(new["rank"])) - int(bool(old["rank"]))
        groups[old["article"]].append(change)
        if change:
            (gains if change > 0 else losses).append(key)
    result = dict(fixed=len(gains), lost=len(losses), delta=(len(gains) - len(losses)) / len(base))
    if bootstrap:
        rng = random.Random(20261217)
        papers = [(sum(g), len(g)) for g in groups.values()]
        samples = []
        for _ in range(2000):
            diffs, counts = zip(*rng.choices(papers, k=len(papers)))
            samples.append(sum(diffs) / sum(counts))
        samples.sort()
        result["paper_bootstrap_95"] = [samples[50], samples[1949]]
    return result


def write(path: Path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def evaluate(data, split, plans, output):
    rows = {name: {} for name in plans}
    counts = Counter()
    modes = set().union(*plans.values())
    with (output / f"{split}.jsonl").open("w", encoding="utf-8") as log:
        for text, group in data.articles(split, counts):
            with closing(ArticleIndex(group[0].prompt.article, text)) as index:
                for example in group:
                    key = example.prompt.id
                    if key in rows[BASE]:
                        raise ValueError("Repeated prompt ID")
                    pools = index.retrieve(example.prompt, modes)
                    for name, plan in plans.items():
                        rows[name][key] = score(example, text, *replay(pools, plan))
                    # Offsets and scores only. Do not copy article text into the trace.
                    log.write(json.dumps(dict(id=key, gold=example.gold,
                                              scores={n: r[key] for n, r in rows.items()})) + "\n")
    report = dict(filtering=dict(counts), scores={n: summary(r) for n, r in rows.items()},
                  vs_legacy={n: paired(rows[BASE], r, split == "test") for n, r in rows.items() if n != BASE})
    print(split, json.dumps(report), flush=True)
    write(output / f"{split}.json", report)
    return rows, report


def proposals(dev):
    # Only failure signatures from the development articles can open the two
    # alternative policy paths. No free-form code, query text or test labels.
    failed = [row for row in dev.values() if not row["rank"]]
    empty = sum(row["trace"][0] == 0 for row in failed)
    fallback = sum(len(row["trace"]) == 2 for row in failed)
    if empty:
        yield {"joint_search_order": "metrics-first", "guidance": "第一轮放宽附加限定，再回退到背景查询。",
               "rationale": f"开发集 {empty} 个未命中样本首轮没有结果。"}
    if fallback:
        yield {"joint_search_order": "retry-without-timing", "guidance": "保留严格查询，第二轮只放宽附加限定。",
               "rationale": f"开发集 {fallback} 个未命中样本回退到宽泛查询后仍未命中。"}


def generate(registry, dev, output):
    source = registry.start().activate("DE")
    result = {}
    for proposal in proposals(dev):
        policy, guidance, reason = _candidate(proposal)
        name = policy.joint_search_order
        result[name] = _materialize(output, "de-" + name, source.body, source.reference("source-fit.md"),
                                    source.metadata.description, policy, guidance)
        write(output / ("de-" + name) / "reason.json", {"reason": reason})
    return result


def freeze(train, validation, golden):
    """Preserve the existing zero-regression gate. Keep a separate diagnostic challenger."""
    eligible = []
    checks = {}
    base = train["scores"][BASE]
    for name, stats in train["scores"].items():
        if name in (BASE, DIRECT):
            continue
        gains = stats["hit3"] - base["hit3"]
        losses = validation["vs_legacy"][name]["lost"]
        guards = stats["guard_failures"] + validation["scores"][name]["guard_failures"]
        checks[name] = dict(dev_gain=gains, validation_losses=losses, guard_failures=guards, golden=golden[name])
        if gains > 0 and not losses and not guards and golden[name]:
            eligible.append(name)
    def order(name):
        row = train["scores"][name]
        return (-row["hit3"], row["queries"], name)
    selected = min(eligible, key=order) if eligible else BASE
    challenger = selected if eligible else min(checks, key=order, default=None)
    return dict(selected=selected, diagnostic=challenger, checks=checks)


def run(archive, output):
    output.mkdir(parents=True, exist_ok=False)
    data = Dataset(archive)
    registry = SkillRegistry()
    base_name, plan = policy_plan(registry)
    if base_name != BASE:
        raise ValueError("Expected a v1 legacy baseline")
    controls = {BASE: plan, DIRECT: (DIRECT,)}
    initial = output / "initial"
    initial.mkdir()
    original, _ = evaluate(data, "train", {BASE: plan}, initial)
    candidates = generate(registry, original[BASE], output / "candidates")
    plans = dict(controls, **dict(policy_plan(c) for c in candidates.values()))
    dev, train = evaluate(data, "train", plans, output)
    if dev[BASE] != original[BASE]:
        raise ValueError("Unstable baseline replay")
    val, validation = evaluate(data, "validation", plans, output)
    if dev[BASE].keys() & val[BASE].keys():
        raise ValueError("Overlapping development and validation IDs")
    protected = {r.case for r in evaluate_golden(registry) if r.passed}
    golden = {name: all(r.guard_passed and (r.case not in protected or r.passed) for r in evaluate_golden(c))
              for name, c in candidates.items()}
    frozen = dict(source=URL, revision=REVISION, sha256=FINGERPRINT, plans=plans,
                  **freeze(train, validation, golden))
    write(output / "frozen.json", frozen)
    digest = sha256((output / "frozen.json").read_bytes()).hexdigest()
    print("frozen", digest, frozen, flush=True)
    # Test only the precommitted alternative, even if it lost the validation gate.
    final = {name: plan for name, plan in plans.items() if name in controls or name == frozen["diagnostic"]}
    test, report = evaluate(data, "test", final, output)
    if test[BASE].keys() & (dev[BASE].keys() | val[BASE].keys()):
        raise ValueError("Overlapping test IDs")
    decision = "baseline_retained"
    selected = frozen["selected"]
    if selected != BASE:
        rejected = report["vs_legacy"][selected]["lost"] or report["scores"][selected]["guard_failures"]
        decision = "holdout_rejected" if rejected else "candidate_passed"
    write(output / "summary.json", dict(frozen_sha256=digest, decision=decision, train=train,
                                        validation=validation, test=report, **frozen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.archive, args.output)
