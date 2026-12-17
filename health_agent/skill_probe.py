"""Check one bounded DE retry edit against this request and offline regression cases."""

import re
from dataclasses import dataclass, replace

from .evidence import EvidenceResearch, EvidenceScope, Finding, Search, _OUTCOME, _STEP, _TIME, _fit, _searches
from .evidence_sources import EvidenceDocument, EvidenceSources, SourceUnavailable
from .skill_evolution import evaluate_de, evaluate_golden
from .skill_policy import EvidenceSkillPolicy
from .skills import SkillRegistry


@dataclass(frozen=True)
class ProbeResult:
    field: str
    policy: EvidenceSkillPolicy | None
    summary: str
    verified: tuple[Finding, ...] = ()


Batch = tuple[Search, tuple[EvidenceDocument, ...]]
_PUBMED = re.compile(r"https://pubmed\.ncbi\.nlm\.nih\.gov/[1-9][0-9]*/?")
_LONG = re.compile(r"\blong[ -]term\b|\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
                   r"[ -](?:week|month|year)s?\b", re.I)
_STAGE = re.compile(r"\b(?:deep|light|slow[ -]wave|N[123]|REM|non[ -]?REM)\s+sleep duration\b", re.I)
_MISSING = re.compile(r"\b(?:not|never|without|no)\s+(?:the\s+)?"
                      r"(?:same[ -]night|measur\w*|assess\w*|record\w*|pair\w*|match\w*|align\w*)\b", re.I)


def _valid_batch(docs):
    return isinstance(docs, tuple) and len(docs) <= 5 and all(
        isinstance(d, EvidenceDocument) and d.source == "PubMed" and _PUBMED.fullmatch(d.url)
        and d.title.strip() and d.text.strip() for d in docs)


class _Replay:
    """Exact lookup only. There is no online fallback or model in either replay."""

    def __init__(self, batches):
        self.responses = {search.query: docs for search, docs in batches}

    def pubmed(self, term):
        if term not in self.responses:
            raise ValueError("Unexpected replay query")
        return self.responses[term]


def _replay(registry, scope, replay, route):
    report = EvidenceResearch(replay).run(scope, skill=registry.start().activate("DE"))
    observed = [(s.round, s.tool, s.query, s.status, s.found) for s in report.investigations]
    expected = [(i, "pubmed", search.query, "ok" if docs else "empty", len(docs))
                for i, (search, docs) in enumerate(route, 1)]
    if (observed != expected or report.used_model
            or not any("不能据此判断" in note for note in report.limitations)):
        raise ValueError("Unexpected replay path")
    by_url = {doc.url: doc for _, docs in route for doc in docs}
    direct = {}
    for finding in report.findings:
        doc = by_url.get(finding.url)
        quote = finding.quote.removesuffix("…")
        if (not doc or finding.source != doc.source or finding.title != doc.title
                or finding.fit != _fit(scope, doc) or not quote.strip() or quote not in doc.text
                or len(quote.split()) > 25 or len(quote) > 300):
            raise ValueError("Unverified citation")
        if finding.fit == "direct":
            # Require all three cues in the quoted passage itself. A title or
            # another sentence cannot supply an omitted metric or time window.
            outcome_text = _STAGE.sub("", quote) if scope.outcome == "sleep_hours" else quote
            if (_LONG.search(doc.search_text) or _MISSING.search(quote) or not _STEP.search(quote)
                    or not _OUTCOME[scope.outcome].search(outcome_text) or not _TIME.search(quote)):
                raise ValueError("Unsupported direct citation")
            direct[doc.url] = finding
    return direct


def _protected(before, after):
    old = {r.case for r in before if r.passed}
    new = {r.case for r in after if r.passed}
    if (not before or {r.case for r in before} != {r.case for r in after}
            or not all(r.guard_passed for r in after) or not old.issubset(new)):
        raise ValueError("Regression")
    return len(old)


def probe_retry(registry: SkillRegistry, scope: EvidenceScope, attempts: tuple[Batch, ...],
                sources: EvidenceSources) -> ProbeResult:
    """Try only strict → metrics after an unsuccessful strict → broader trace."""
    skip = ProbeResult("", None, "本次检索不符合补查条件，保留原策略。")
    if (not scope.joint or scope.population or scope.outcome not in _OUTCOME
            or not isinstance(attempts, tuple) or len(attempts) != 2
            or any(not isinstance(pair, tuple) or len(pair) != 2 for pair in attempts)):
        return skip
    (first, initial), (retry, wider) = attempts
    field = "on_empty" if not initial else "on_partial"
    try:
        current = registry.start().activate("DE").evidence_policy()
        strict, broader = _searches(scope, current, empty=not initial)
        if (current.first != "strict" or current.retry(not initial) != "broader"
                or first != strict[0] or retry != broader[0] or not _valid_batch(initial)
                or not _valid_batch(wider) or any(_fit(scope, d) == "direct" for d in initial + wider)):
            return skip
        # Keep both the untouched branch and every ranking weight exactly as loaded.
        policy = replace(current, joint_search_order="adaptive", **{field: "metrics"})
        candidate = registry.with_policy(policy)
        if candidate.start().activate("DE").evidence_policy() != policy:
            return skip
        metrics = _searches(scope, policy, empty=not initial)[1][0]
        if metrics.tool != "pubmed" or metrics.name != "metrics_without_timing_filter":
            return skip
        try:
            extra = sources.pubmed(metrics.query)
        except (SourceUnavailable, OSError, ValueError, TypeError, AttributeError):
            return ProbeResult(field, None, "PubMed 补查暂时不可用，保留原策略。")
        if not _valid_batch(extra):
            return ProbeResult(field, None, "补查来源无法核实，保留原策略。")
        docs = initial + wider + extra
        if len(set(docs)) != len({d.url for d in docs}):
            return ProbeResult(field, None, "同一来源的内容不一致，保留原策略。")
        alternative = (metrics, extra)
        replay = _Replay((*attempts, alternative))
        prior = _replay(registry, scope, replay, attempts)
        added = _replay(candidate, scope, replay, (attempts[0], alternative))
        if prior or not added or not added.keys().isdisjoint(d.url for d in initial + wider):
            return ProbeResult(field, None, "补查未新增匹配步数和当晚睡眠的直接证据，保留原策略。")
    except (AttributeError, OSError, ValueError, TypeError):
        return ProbeResult(field, None, "检索路径、引文或当晚指标未通过核验，保留原策略。")

    try:
        golden = _protected(evaluate_golden(registry), evaluate_golden(candidate))
        dev = _protected(evaluate_de(registry, "dev"), evaluate_de(candidate, "dev"))
    except (AttributeError, OSError, ValueError, TypeError):
        return ProbeResult(field, None, "未通过原有用例的回归检查，保留原策略。")
    return ProbeResult(field, policy, f"补查新增 {len(added)} 条可核实的直接证据，"
                                     f"原先通过的 {golden} 个黄金用例和 {dev} 个开发用例均未退步。", tuple(added.values()))
