"""Re-score one pinned skill, without proposing any edits or changing the active version."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from health_agent.skill_policy import EvidenceSkillPolicy
from health_agent.skill_search import evaluate, paired
from health_agent.skills import SkillRegistry
from .adapter import DEPTH, load_trials


def audit(rows, challenger):
    result = {}
    for depth in (3, DEPTH):
        subset = [replace(row, pools={k: v[:depth] for k, v in row.pools.items()}) for row in rows]
        before, after = (evaluate(policy, subset) for policy in (EvidenceSkillPolicy(), challenger))
        result[depth] = paired(before, after, subset)
        for name, policy in (("before", EvidenceSkillPolicy()), ("after", challenger)):
            count = 0
            for row in subset:
                first = row.pools[policy.first]
                count += len(first)
                if len(first) < 3:
                    count += len(row.pools[policy.retry(not first)])
            result[depth][name]["candidate_occurrences"] = count
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    skill = SkillRegistry(args.root, {"DE": args.version}).start().activate("DE")
    results = audit(load_trials(args.archive, "test", args.cache), skill.evidence_policy())
    print(json.dumps(dict(version=skill.metadata.version, by_depth=results), indent=2))


if __name__ == "__main__":
    main()
