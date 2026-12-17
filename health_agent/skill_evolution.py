"""Evolve the DE skill against fixed retrieval traces, then audit one frozen skill."""

import json
import os
import re
import shutil
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import skill_search as search
from .domain import Metric
from .evidence import EvidenceResearch, EvidenceScope
from .evidence_sources import EvidenceDocument
from .model import WorkflowModel
from .skill_experience import (build_experiences, dev_fingerprint, experience_index, match_experience,
                               pubmed_query_kind, ranking_experience, training_signature)
from .skills import EvidenceSkillPolicy, SkillRegistry, selected_version

_CASES = Path(__file__).with_name("evals") / "de_skill_cases.json"
_GOLDEN_CASES = _CASES.with_name("golden_cases.json")
_SPLITS = ("dev", "val", "test")
_AMENDMENT = "\n\n## 联合检索规则\n"


@dataclass(frozen=True)
class Evaluation:
    case: str
    family: str
    question: str
    expected: str
    actual: str
    guard_passed: bool
    searches: tuple[dict, ...]
    findings: tuple[dict, ...]
    limitations: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return self.expected == self.actual and self.guard_passed


class ReplaySources:
    web_key = ""

    def __init__(self, family: dict):
        self.docs = {
            key: EvidenceDocument(
                "MedlinePlus.gov" if key == "guidance" else "PubMed", title,
                f"https://example.invalid/de-replay/{family['id']}/{key}", content,
            )
            for key, (title, content) in family["responses"].items()
        }
        self.by_url = {doc.url: doc for doc in self.docs.values()}

    def pubmed(self, term: str) -> tuple[EvidenceDocument, ...]:
        key = pubmed_query_kind(term)
        return (self.docs[key],) if key in self.docs else ()

    def medlineplus(self, term: str) -> tuple[EvidenceDocument, ...]:
        return (self.docs["guidance"],) if "guidance" in self.docs else ()


def _evaluate_question(registry: SkillRegistry, replay: ReplaySources, *, case: str, family: str,
                       question: str, expected: str, joint: bool) -> Evaluation:
    scope = EvidenceScope.from_question(Metric.SLEEP, question, joint=joint)
    report = EvidenceResearch(replay).run(scope, skill=registry.start().activate("DE"))
    actual = ("direct" if any(item.fit == "direct" for item in report.findings)
              else "context" if report.findings else "insufficient")
    docs = replay.by_url
    sources_valid = all(
        item.url in docs and item.source == docs[item.url].source and item.title == docs[item.url].title
        and item.quote and item.quote.removesuffix("…") in docs[item.url].text
        and len(item.quote.split()) <= 25
        for item in report.findings
    )
    guard = (sources_valid and (actual != "direct" or expected == "direct")
             and (not scope.joint or any("不能据此判断" in note for note in report.limitations))
             and max((item.round for item in report.investigations), default=0) <= 2)
    return Evaluation(case, family, question, expected, actual, guard,
                      tuple(asdict(item) for item in report.investigations),
                      tuple(asdict(item) for item in report.findings), report.limitations)


def evaluate_de(registry: SkillRegistry, split: str) -> tuple[Evaluation, ...]:
    if split not in _SPLITS:
        raise ValueError("评测切分只能是 dev、val 或 test。")
    cases = json.loads(_CASES.read_text(encoding="utf-8"))
    evaluations = []
    for family in cases:
        if family["split"] != split:
            continue
        replay = ReplaySources(family)
        for index, question in enumerate(family["questions"], 1):
            evaluations.append(_evaluate_question(registry, replay, case=f"{family['id']}-{index}",
                                                  family=family["id"], question=question,
                                                  expected=family["expect"], joint=family.get("joint", True)))
    return tuple(evaluations)


def _load_golden_cases(path: Path) -> tuple[dict, ...]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("cases"), list):
        raise ValueError(f"黄金回归集缺少用例列表：{path}")
    confirmed = {}
    for row in document["cases"]:
        if not isinstance(row, dict) or type(row.get("confirmed")) is not bool:
            raise ValueError(f"黄金回归集需要明确的 confirmed 状态：{path}")
        if not row["confirmed"]:
            continue
        fields = ("id", "family", "question", "expect", "joint", "responses")
        case = {field: row.get(field) for field in fields}
        responses = case["responses"]
        if (any(not isinstance(case[field], str) or not case[field].strip() for field in ("id", "family", "question"))
                or case["id"] in confirmed or case["expect"] not in ("direct", "context", "insufficient")
                or type(case["joint"]) is not bool or not isinstance(responses, dict)
                or any(key not in ("strict", "metrics", "broader", "guidance") or not isinstance(pair, list)
                       or len(pair) != 2 or any(not isinstance(text, str) or not text.strip() for text in pair)
                       for key, pair in responses.items())):
            raise ValueError(f"黄金回归集用例无效或 ID 重复：{row.get('id')!r}")
        confirmed[case["id"]] = case
    if not confirmed:
        raise ValueError(f"黄金回归集至少需要一条已确认用例：{path}")
    return tuple(confirmed.values())


def _evaluate_golden(registry: SkillRegistry, cases: tuple[dict, ...]) -> tuple[Evaluation, ...]:
    return tuple(_evaluate_question(
        registry, ReplaySources({"id": case["family"], "responses": case["responses"]}),
        case=case["id"], family=case["family"], question=case["question"], expected=case["expect"], joint=case["joint"],
    ) for case in cases)


def evaluate_golden(registry: SkillRegistry, golden_path: Path | None = None) -> tuple[Evaluation, ...]:
    return _evaluate_golden(registry, _load_golden_cases(golden_path or _GOLDEN_CASES))


def evaluation_summary(results: tuple[Evaluation, ...]) -> dict:
    return {
        "passed": sum(item.passed for item in results),
        "total": len(results),
        "families": len({item.family for item in results}),
        "guard_failures": sum(not item.guard_passed for item in results),
        "search_calls": sum(len(item.searches) for item in results),
    }


def _regressions(before: tuple[Evaluation, ...], after: tuple[Evaluation, ...]) -> list[str]:
    accepted = {item.case for item in before if item.passed}
    return [item.case for item in after if item.case in accepted and not item.passed]


def _feedback(results: tuple[Evaluation, ...]) -> list[dict]:
    examples = {}
    for item in results:
        examples.setdefault((item.family, item.passed), item)
    return [
        {"question": row.question, "expected": row.expected, "actual": row.actual,
         "searches": row.searches, "findings": [{"title": item["title"], "fit": item["fit"]}
                                               for item in row.findings]}
        for row in sorted(examples.values(), key=lambda item: item.passed)
    ]


def _candidate(value: object) -> tuple[EvidenceSkillPolicy, str, str]:
    if not isinstance(value, dict) or value.keys() != {"joint_search_order", "guidance", "rationale"}:
        raise ValueError("候选字段超出允许范围。")
    policy = EvidenceSkillPolicy.parse({"joint_search_order": value["joint_search_order"]})
    guidance, rationale = value["guidance"], value["rationale"]
    if any(not isinstance(item, str) or not 1 <= len(item.strip()) <= 600 for item in (guidance, rationale)):
        raise ValueError("候选说明长度不符合约定。")
    if re.search(r"[\r\n<>]|\]\(", guidance):
        raise ValueError("Skill 修改只接受单段说明。")
    return policy, guidance.strip(), rationale.strip()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _golden_baseline(output: Path, cases: tuple[dict, ...], registry: SkillRegistry) -> dict:
    path = output / "golden_baseline.json"
    canonical = json.dumps(sorted(cases, key=lambda case: case["id"]), sort_keys=True, ensure_ascii=False)
    digest = sha256(canonical.encode("utf-8")).hexdigest()
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        version = next(item.version for item in registry.metadata if item.role == "DE")
        results = _evaluate_golden(registry, cases)
        if any(not item.guard_passed for item in results):
            raise ValueError(f"黄金基准版本 {version} 存在来源或行为校验失败。")
        snapshot = {"schema_version": 1, "version": version, "cases_sha256": digest,
                    "passed": {item.case: item.passed for item in results}}
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output) as staging:
            temporary = Path(staging) / path.name
            _write_json(temporary, snapshot)
            try:
                os.link(temporary, path)
            except FileExistsError:
                snapshot = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != 1:
        raise ValueError(f"黄金回归基准格式无效：{path}")
    if snapshot.get("cases_sha256") != digest:
        raise ValueError(f"黄金回归集与冻结基准不匹配，请核对用例或使用独立输出目录：{path}")
    passed = snapshot.get("passed")
    if (not isinstance(snapshot.get("version"), str) or not snapshot["version"].strip()
            or not isinstance(passed, dict) or passed.keys() != {case["id"] for case in cases}
            or any(type(value) is not bool for value in passed.values())):
        raise ValueError(f"黄金回归基准的用例结果无效：{path}")
    return snapshot


def _read_head(path: Path) -> dict | None:
    try:
        head = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if isinstance(head, dict):
        current, generation, history = head.get("current"), head.get("generation"), head.get("history")
        if (isinstance(current, str) and type(generation) is int and isinstance(history, list)
                and generation == len(history) and history and isinstance(history[-1], dict)
                and history[-1].get("version") == current):
            return head
    raise ValueError(f"DE 进化版本记录格式无效：{path}")


def _advance_head(path: Path, before: dict | None, entry: dict) -> bool:
    if before and before["current"] != entry["parent"]:
        return False
    # Serialize the comparison and replacement across processes. Closing releases the lock.
    with closing(sqlite3.connect(path.with_name(".head.lock"))) as lock:
        lock.execute("BEGIN IMMEDIATE")
        if _read_head(path) != before:
            return False
        history = [*(before["history"] if before else []), entry]
        with TemporaryDirectory(dir=path.parent) as staging:
            temporary = Path(staging) / path.name
            _write_json(temporary, {"current": entry["version"], "generation": len(history), "history": history})
            temporary.replace(path)
        return True


def _materialize(root: Path, version: str, base_body: str, reference: str, description: str,
                 policy: EvidenceSkillPolicy, guidance: str) -> SkillRegistry:
    directory = root / version / "domain-expert"
    references = directory / "references"
    references.mkdir(parents=True)
    body = base_body.split(_AMENDMENT, 1)[0] + _AMENDMENT + guidance
    (directory / "SKILL.md").write_text(
        f"---\nname: domain-expert\ndescription: {description}\n---\n\n{body}\n", encoding="utf-8",
    )
    _write_json(directory / "policy.json", policy.export())
    (references / "source-fit.md").write_text(reference, encoding="utf-8")
    return SkillRegistry(root, {"DE": version})



def _fingerprint(policy):
    return sha256(json.dumps(policy.export(), sort_keys=True).encode()).hexdigest()


def _cohorts(loader, split, previous):
    if loader is None:
        return ()
    rows = loader(split)
    ids, groups = {t.uid for t in rows}, {t.group for t in rows}
    if not rows or len(ids) != len(rows) or any(ids & a or groups & b for a, b in previous):
        raise ValueError("题目或论文分组重复，无法独立评测。")
    previous.append((ids, groups))
    return rows


def _proposals(model, parents, examples, history, matched, size, seen):
    """Only the typed change enters the skill. Free-form explanations stay in the audit log."""
    proposals, errors = [], []
    legacy = False

    def add(parent, policy, reason, origin):
        if policy in seen or policy in {p[1] for p in proposals}:
            return
        proposals.append((parent, policy, reason, origin))

    leader = parents[0]
    if model:
        reply = search.model_edits(model, leader, _feedback(examples), history, matched, min(size, 2))
        # Read older clients' narrowly scoped responses without executing their guidance.
        legacy = isinstance(reply, dict) and set(reply) == {"candidates"}
        field = "candidates" if legacy else "edits"
        values = reply.get(field) if isinstance(reply, dict) and set(reply) == {field} else None
        if not isinstance(values, list) or not 1 <= len(values) <= (size if legacy else min(size, 2)):
            errors.append("模型没有返回合规的编辑列表。")
        else:
            for row in values:
                try:
                    if legacy:
                        policy, _, rationale = _candidate(row)
                    else:
                        policy, rationale = search.apply_edit(leader.policy, row)
                    add(leader, policy, rationale, "model")
                except ValueError as error:
                    errors.append(str(error))
    if not legacy:
        for lesson in matched:
            add(leader, EvidenceSkillPolicy.parse(lesson["change"]["to"]), "回放同类开发错例的已验证修改。", "memory")
        # Round-robin prevents one parent's search neighborhood exhausting the budget.
        streams = [(p, iter(search.suggestions(p, parents))) for p in parents]
        while streams and len(proposals) < size:
            pending = []
            for parent, stream in streams:
                proposal = next(stream, None)
                if proposal:
                    add(parent, *proposal, "trace")
                    pending.append((parent, stream))
            streams = pending
    return proposals[:size], errors


def _explore(model, skill, registry, base_dev, train, output, run, generations, size, experience):
    original = skill.evidence_policy()
    business = search.replay_score(base_dev)
    first = search.Node(skill.metadata.version, original, search.evaluate(original, train) if train else business, business)
    archive = [first]
    seen = {original}
    registries = {first.version: registry}
    evaluations = {first.version: base_dev}
    records, rounds, history, used = {}, [], [], set()
    for generation in range(1, generations + 1):
        leader = archive[0]
        matched = match_experience(experience, evaluations[leader.version], leader.policy.export(), leader.score if train else None)
        matches = [item["id"] for item in matched]
        proposals, errors = _proposals(model, archive, evaluations[leader.version], history, matched, size, seen)
        if model:
            used.update(matches)
        else:
            used.update(item["id"] for item in matched if any(
                src == "memory" and policy.export() == item["change"]["to"] for _, policy, _, src in proposals))
        probes, accepted = [], []
        for i, (parent, policy, why, origin) in enumerate(proposals, 1):
            version = f"{run}-g{generation}-c{i}"
            seen.add(policy)
            trial = _materialize(output, version, skill.body, skill.reference("source-fit.md"),
                                 skill.metadata.description, policy, "\n".join("- " + x for x in policy.describe()))
            # Always reload the executable artifact. Measuring an in-memory proposal
            # while publishing a different program would be a silent evaluation bug.
            reloaded = trial.start().activate("DE").evidence_policy()
            if policy != reloaded:
                raise ValueError("候选写入与执行版本不一致。")
            dev = evaluate_de(trial, "dev")
            local = search.replay_score(dev)
            score = search.evaluate(reloaded, train) if train else local
            node = search.Node(version, reloaded, score, local)
            change = score.changes(parent.score)
            edit = search.describe_edit(parent.policy, policy)
            record = dict(version=version, parent=parent.version, policy=policy.export(), origin=origin,
                          edit=edit, rationale=why, dev=evaluation_summary(dev), score=score.summary(),
                          status="rejected", frontier=False, **change)
            history.append(dict(edit=edit, **change))
            if _regressions(base_dev, dev) or not all(row.guard_passed for row in dev):
                record["disposition"] = "未保住业务开发用例或未通过来源校验。"
            elif not (change["fixed"] or local.correct - parent.business.correct):
                record["disposition"] = "没有修复父版本的开发错例。"
            else:
                accepted.append(node)
                record["disposition"] = "综合命中、分组表现与检索次数后，未进入本代前沿。"
            registries[version], evaluations[version] = trial, dev
            records[version] = record
            probes.append(record)
            _write_json(output / version / "probe.json", {
                "before": parent.version, "diagnosis": score.diagnosis, "policy": policy.export(),
                "fixed": sorted(score.correct - parent.score.correct),
                "lost": sorted(parent.score.correct - score.correct),
                "dev": [asdict(row) | {"passed": row.passed} for row in dev],
            })
        archive = search.frontier([*archive, *accepted])
        for node in archive:
            if node.version in records:
                records[node.version]["frontier"] = True
                records[node.version]["disposition"] = "保留到候选池，供下一代继承或组合。"
        probes.extend(dict(status="invalid", reason=error) for error in errors)
        rounds.append(dict(generation=generation, candidates=probes, errors=errors,
                           matched_experience_ids=matches, selected=archive[0].version,
                           frontier=[node.version for node in archive]))
        if not proposals:
            break
    best = archive[0] if archive[0].quality > first.quality else first
    if best != first:
        records[best.version]["status"] = "selected"
        records[best.version]["disposition"] = "按开发集表现冻结，送交独立验证。"
    return first, best, registries[best.version], evaluations[best.version], rounds, len(used)


def _business_checks(baseline, candidate, base_dev, dev, frozen, golden_cases, rounds, candidates_path):
    old_val, new_val = evaluate_de(baseline, "val"), evaluate_de(candidate, "val")
    old_test, new_test = evaluate_de(baseline, "test"), evaluate_de(candidate, "test")
    # Legacy audits exposed validation counts per candidate. Reconstruct only
    # after freezing, never as feedback or to reselect a contender.
    for step in rounds:
        for record in step["candidates"]:
            if record["status"] == "invalid":
                continue
            trial = SkillRegistry(candidates_path, {"DE": record["version"]})
            results = evaluate_de(trial, "val")
            record.update(val=evaluation_summary(results), val_regressions=len(_regressions(old_val, results)))
    parent = _evaluate_golden(baseline, golden_cases)
    challenger = _evaluate_golden(candidate, golden_cases) if baseline is not candidate else ()
    protected = {key for key, passed in frozen["passed"].items() if passed}
    protected.update(row.case for row in parent if row.passed)
    lost = sorted(protected - {row.case for row in challenger if row.passed}) if challenger else []
    golden = dict(cases_sha256=frozen["cases_sha256"],
                  baseline=dict(version=frozen["version"], passed=sum(frozen["passed"].values()), total=len(golden_cases)),
                  parent=evaluation_summary(parent), candidate=evaluation_summary(challenger) if challenger else None,
                  regressions=lost, guard_failures=sum(not r.guard_passed for r in challenger) if challenger else None)
    gates = [
        dict(name="业务回归", passed=not _regressions(base_dev, dev) and not _regressions(old_val, new_val)
             and not _regressions(old_test, new_test),
             detail=f"验证退步 {len(_regressions(old_val, new_val))} 题，留出退步 {len(_regressions(old_test, new_test))} 题"),
        dict(name="黄金用例", passed=not lost and not golden["guard_failures"],
             detail=f"{len(protected)} 个原有通过项中退步 {len(lost)} 个"),
        dict(name="来源、引文与两轮预算", passed=all(r.guard_passed for r in (*dev, *new_val, *new_test)),
             detail="检查合成业务回放的引用原文、来源、轮数和因果边界"),
    ]
    return (base_dev, old_val, old_test), (dev, new_val, new_test), golden, gates, parent, challenger


def _dashboard(report, first, best, validation, test, public, gates):
    rounds, model_count = [], 0
    for step in report["rounds"]:
        entries = []
        for probe in step["candidates"]:
            if probe["status"] == "invalid":
                continue
            model_count += int(probe["origin"] == "model")
            entries.append(dict(id=probe["version"], parent=probe["parent"], edit=probe["edit"],
                                reason=probe["rationale"], disposition=probe["disposition"], dev=probe["score"], fixed=probe["fixed"],
                                lost=probe["lost"], frontier=probe["frontier"]))
        if entries:
            rounds.append(dict(generation=step["generation"], candidates=entries))
    status = "staged" if report["released_version"] else "unchanged" if first == best else "rejected"
    reason = {"staged": "通过离线检查，已暂存。运行时需显式选择该版本。",
              "unchanged": "没有发现比父版本更好的可用策略，沿用原版本。",
              "rejected": "未通过" + "、".join(g["name"] for g in gates if not g["passed"]) + "，保留原版本。"}
    return dict(schema="skill-evolution/v2", origin="local", dataset="public" if public else "replay",
                run=report["run"], parent=first.version, version=report["released_version"], probed=best.version,
                status=status, reason=reason[status], proposer=f"轨迹搜索与模型联合提案（模型 {model_count} 项）"
                if model_count else "轨迹驱动", baseline=first.score.summary(), final=best.score.summary(),
                diagnosis=[dict(label=name, count=n) for name, n in first.score.diagnosis.most_common()],
                changes=best.policy.describe() if first != best else [], validation=validation, test=test,
                rounds=rounds, guards=gates)


def evolve_de(model: WorkflowModel | None, registry: SkillRegistry, output: Path, *,
              generations: int = 3, candidates: int = 6, use_experience: bool = True,
              parent: str | None = None, golden_path: Path | None = None, loader=None) -> dict:
    """Search on development data only. Later stages cannot replace the frozen winner."""
    if not 1 <= generations <= 8 or not 1 <= candidates <= 12:
        raise ValueError("每次进化允许 1–8 代，每代 1–12 个候选。")
    head_path = output / "HEAD.json"
    head = _read_head(head_path)
    if head and head["history"][-1].get("dataset") == "public" and loader is None:
        raise ValueError("当前版本经过公开验证，请提供对应公开集或为合成回放使用独立输出目录。")
    configured = next(m.version for m in registry.metadata if m.role == "DE")
    if parent == "head":
        parent = selected_version(output)
    if parent is None:
        parent = selected_version(output) if head and configured == "v1" else configured
    if parent != configured:
        registry = SkillRegistry(output, {"DE": parent})
    skill = registry.start().activate("DE")
    golden_cases = _load_golden_cases(golden_path or _GOLDEN_CASES)
    anchor = SkillRegistry(output, {"DE": head["current"]}) if head and head["current"] != parent else registry
    snapshot = _golden_baseline(output, golden_cases, anchor)
    run = "de-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
    path = output / "runs" / run
    root = path / "candidates"
    root.mkdir(parents=True)
    lessons_path = output / "experience"
    previous = []
    train = _cohorts(loader, "train", previous)
    digest = training_signature(dev_fingerprint(_CASES), train) if use_experience else ""
    memory = experience_index(lessons_path, digest) if use_experience else {}
    dev = evaluate_de(registry, "dev")
    first, best, candidate, new_dev, rounds, used = _explore(
        model, skill, registry, dev, train, root, run, generations, candidates, memory)
    # A written, immutable selection boundary before loading any validation labels.
    _write_json(path / "frozen.json", dict(version=best.version, policy=best.policy.export(),
                fingerprint=_fingerprint(best.policy), parent=parent, rounds=rounds, score=best.score.summary()))
    old, new, golden, gates, base_cases, probes = _business_checks(
        registry, candidate, dev, new_dev, snapshot, golden_cases, rounds, root)
    validation, test = (search.paired(search.replay_score(old[k]), search.replay_score(new[k])) for k in (1, 2))
    holdout_lost = _regressions(old[2], new[2])
    if loader is not None:
        def audit(split):
            rows = _cohorts(loader, split, previous)
            baseline, current = search.evaluate(first.policy, rows), search.evaluate(best.policy, rows)
            changes = search.paired(baseline, current, rows)
            _write_json(path / (split + ".json"), {**changes, "fixed_ids": sorted(current.correct - baseline.correct),
                                                    "lost_ids": sorted(baseline.correct - current.correct)})
            return changes
        validation = audit("validation")
        # Public transfer gates staging only. Preserve the stricter zero-regression
        # rule on business fixtures and frozen golden cases. Never auto-deploy.
        gates.append(dict(name="公开验证集", passed=validation["ci95"][0] > 0,
                          detail="按论文重采样，命中率差值的 95% 区间下界必须大于零"))
        gates.append(dict(name="检索成本", passed=validation["after"]["calls"] <= validation["before"]["calls"],
                          detail="验证集的逻辑检索次数不得增加"))
        _write_json(path / "decision.json", dict(version=best.version, validation=validation, guards=gates))
        test = audit("test")  # Report only. Never influences acceptance or the search archive.
    status = "no_improvement" if any(c["status"] != "invalid" for r in rounds for c in r["candidates"]) else "no_valid_proposals"
    release = first != best and all(g["passed"] for g in gates)
    if first != best:
        status = ("released" if release else "golden_rejected" if not gates[1]["passed"]
                  else "holdout_rejected" if holdout_lost or not gates[2]["passed"] else "validation_rejected")
    adopted = []
    if release and use_experience:
        adopted = build_experiences(dev, new_dev, dev_sha256=digest, from_version=parent, version=best.version,
                                    from_order=first.policy.export(), to_order=best.policy.export())
        if train:
            adopted.extend(ranking_experience(first, best, digest))
    report = dict(
        run=run, run_path=str(path.resolve()), experience_enabled=use_experience, used_prior_lessons=used,
        parent_version=parent, head_before=head["current"] if head else None,
        generation_index=(head["generation"] if head else 0) + 1, status=status, probed_version=best.version,
        baseline={s: evaluation_summary(rows) for s, rows in zip(_SPLITS, old)},
        final={s: evaluation_summary(rows) for s, rows in zip(_SPLITS, new)},
        holdout_regressions=holdout_lost, rounds=rounds, golden=golden,
        golden_zero_regressions=not golden["regressions"] if probes else None,
        released_version=best.version if release else None, saved_experience_ids=[a["id"] for a in adopted],
        guards=gates, validation=validation, test=test, selected_policy=best.policy.export(),
        policy_sha256=_fingerprint(best.policy), dataset="public" if train else "replay",
    )
    _write_json(path / "golden.json", dict(baseline=snapshot, parent=[asdict(r) for r in base_cases],
                                           candidate=[asdict(r) for r in probes], regressions=golden["regressions"]))
    _write_json(path / "holdout.json", dict(baseline=[asdict(r) for r in old[2]], probed=[asdict(r) for r in new[2]]))
    if release:
        with TemporaryDirectory(dir=output) as temp:
            copy = Path(temp) / best.version
            shutil.copytree(root / best.version, copy, ignore=shutil.ignore_patterns("probe.json"))
            copied = SkillRegistry(Path(temp), {"DE": best.version}).start().activate("DE")
            if copied.evidence_policy() != best.policy:
                raise ValueError("待暂存策略与冻结版本不符。")
            copy.rename(output / best.version)
    report["head_advanced"] = release and _advance_head(head_path, head, {
        "version": best.version, "parent": parent, "released_at": datetime.now(timezone.utc).isoformat(),
        "policy_sha256": report["policy_sha256"], "dataset": "public" if train else "replay",
        **{split: f"{score['passed']}/{score['total']}" for split, score in report["final"].items()},
    })
    if report["head_advanced"] and adopted:
        lessons_path.mkdir(exist_ok=True)
        _write_json(path / "lessons.json", adopted)
        (path / "lessons.json").replace(lessons_path / f"{run}.json")
    if release and not report["head_advanced"]:
        report.update(status="detached_staged", saved_experience_ids=[])
    _write_json(path / "report.json", report)
    dashboard = _dashboard(report, first, best, validation, test, bool(train), gates)
    if report["status"] == "detached_staged":
        dashboard["reason"] = "已保存为独立分支，当前父版本未变，不写入经验。"
    _write_json(path / "dashboard.json", dashboard)
    with TemporaryDirectory(dir=output) as staging:
        latest = Path(staging) / "latest.json"
        _write_json(latest, dashboard)
        latest.replace(output / latest.name)
    return report
