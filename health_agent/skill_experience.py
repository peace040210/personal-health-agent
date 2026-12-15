"""Index verified DE development replays by comparable failure signatures."""

from __future__ import annotations

import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from .skills import DE_SEARCH_ORDERS

if TYPE_CHECKING:
    from .skill_evolution import Evaluation


def _canonical(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def dev_fingerprint(fixtures: Path) -> str:
    families = json.loads(fixtures.read_text(encoding="utf-8"))
    dev = [family for family in families if family["split"] == "dev"]
    return sha256(_canonical(dev).encode("utf-8")).hexdigest()


def pubmed_query_kind(term: str) -> str:
    if '"same night"[tiab]' in term:
        return "strict"
    if term.startswith('("step count"[tiab]'):
        return "metrics"
    return "broader"


def _observation(row: Evaluation) -> dict:
    steps = []
    for search in row.searches:
        tool = search["tool"]
        kind = pubmed_query_kind(search["query"]) if tool == "pubmed" else tool
        steps.append({"round": search["round"], "query_kind": kind, "status": search["status"]})
    return {"actual": row.actual, "guard_passed": row.guard_passed, "search_steps": steps}


def _failure(row: Evaluation) -> dict:
    return {"family": row.family, "expected": row.expected, **_observation(row)}


def build_experiences(before: tuple[Evaluation, ...], after: tuple[Evaluation, ...], *,
                      dev_sha256: str, from_version: str, version: str,
                      from_order: str, to_order: str) -> list[dict]:
    """Summarize observed fail-to-pass changes for a release that passed all gates."""
    previous = {item.case: item for item in before if not item.passed}
    records = {}
    for item in after:
        if not item.passed or item.case not in previous:
            continue
        failure = _failure(previous[item.case])
        change = {"from": from_order, "to": to_order}
        key = _canonical([dev_sha256, failure, change])
        if key not in records:
            records[key] = {
                "schema_version": 1, "id": sha256(key.encode("utf-8")).hexdigest(),
                "scope": "dev", "dev_sha256": dev_sha256, "outcome": "adopted",
                "from_version": from_version, "version": version,
                "failure_signature": failure, "change": change, "recovered_cases": [],
            }
        records[key]["recovered_cases"].append({"case": item.case, "after": _observation(item)})
    return list(records.values())


def experience_index(directory: Path, dev_sha256: str) -> dict[str, list[dict]]:
    index = defaultdict(list)
    seen = set()
    for path in sorted(directory.glob("de-*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows if isinstance(rows, list) else ():
            if (not isinstance(row, dict) or row.get("schema_version") != 1 or row.get("scope") != "dev"
                    or row.get("outcome") != "adopted" or row.get("dev_sha256") != dev_sha256):
                continue
            failure = row.get("failure_signature")
            change = row.get("change")
            if (not isinstance(failure, dict) or not isinstance(change, dict)
                    or change.keys() != {"from", "to"} or change["from"] not in DE_SEARCH_ORDERS
                    or change["to"] not in DE_SEARCH_ORDERS or change["from"] == change["to"]
                    or not isinstance(row.get("id"), str) or row["id"] in seen):
                continue
            key = _canonical([dev_sha256, failure, change])
            if row["id"] != sha256(key.encode("utf-8")).hexdigest():
                continue
            index[_canonical(failure)].append(row)
            seen.add(row["id"])
    return dict(index)


def match_experience(index: dict[str, list[dict]], dev: tuple[Evaluation, ...], order: str) -> list[dict]:
    failures = dict.fromkeys(_canonical(_failure(row)) for row in dev if not row.passed)
    matched = {
        item["id"]: item for failure in failures for item in index.get(failure, ()) if item["change"]["to"] != order
    }
    ranked = sorted(matched.values(), key=lambda item: (item["change"]["from"] != order, item["id"]))
    # Rebuild model-facing fields and omit full traces, arbitrary notes, and gate scores.
    return [{"id": item["id"], "failure_signature": item["failure_signature"], "change": item["change"]}
            for item in ranked[:4]]
