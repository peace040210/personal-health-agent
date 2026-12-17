"""Blind within-article evidence retrieval. No annotations or split IDs enter the ranker."""
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass

from health_agent.domain import Metric
from health_agent.evidence import EvidenceScope, _searches
from health_agent.skill_experience import pubmed_query_kind
from health_agent.skills import SkillRegistry

from .source import Prompt, _EXCLUDED

LIMIT = 3
# Existing domain-expert policies schedule at most two searches. Here the
# role names are reused, not the sleep-specific PubMed query strings.
DIRECT = "single-bm25"
_STOP = set("a an the of in for to with on at and or from compared by during as per than is was are were"
            " be being group groups patient patients participants received receiving treatment".split())


def policy_plan(registry: SkillRegistry) -> tuple[str, tuple[str, ...]]:
    policy = registry.start().activate("DE").evidence_policy()
    scope = EvidenceScope.from_question(Metric.SLEEP, "", joint=True)
    # The production planner chooses the first allowed search without a model.
    rounds = _searches(scope, policy)
    if len(rounds) != 2 or any(options[0].tool != "pubmed" for options in rounds):
        raise ValueError("Unsupported DE search plan")
    return policy.joint_search_order, tuple(pubmed_query_kind(options[0].query) for options in rounds)


def terms(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(t for t in re.findall(r"[a-z0-9]+", value.casefold())
                               if len(t) > 1 and t not in _STOP))


def expressions(prompt: Prompt) -> dict[str, str]:
    def clause(tokens):
        return "(" + " OR ".join(f'"{token}"' for token in tokens) + ")" if tokens else ""

    i, c, o = map(terms, (prompt.intervention, prompt.comparator, prompt.outcome))
    return {"strict": " AND ".join(map(clause, (i, c, o))) if i and c and o else "",
            "metrics": " AND ".join(map(clause, (i, o))) if i and o else "",
            "broader": clause(o), DIRECT: clause(dict.fromkeys(i + c + o))}


@dataclass(frozen=True)
class Quote:
    article: str
    start: int
    text: str

    @property
    def end(self):
        return self.start + len(self.text)

    def verified(self, article: str, text: str) -> bool:
        return (self.article == article and 0 <= self.start < self.end <= len(text)
                and text[self.start:self.end] == self.text
                and 0 < len(self.text.split()) <= 25 and len(self.text) <= 300)


def sentences(text: str):
    # Retain original Unicode offsets. Never segment by an annotator's boundaries.
    for match in re.finditer(r".+?(?:[.!?](?=\s|$)|(?=\n|$))", text):
        value = match[0].strip()
        if len(value.split()) >= 5 and not _EXCLUDED.search(value):
            yield match.end() - len(match[0].lstrip()), value


def excerpt(article: str, start: int, sentence: str, focus: set[str]) -> Quote:
    """Select a continuous extract, breaking ties by the earliest offset."""
    words = list(re.finditer(r"\S+", sentence))
    counts = Counter()
    left = 0
    best = -1
    bounds = (0, min(len(sentence), 300))
    matches = [focus.intersection(terms(word[0])) for word in words]
    for right, word in enumerate(words):
        counts.update(matches[right])
        while left <= right and (right - left >= 25 or word.end() - words[left].start() > 300):
            for token in matches[left]:
                counts[token] -= 1
                if not counts[token]:
                    del counts[token]
            left += 1
        if left <= right and len(counts) > best:
            best = len(counts)
            bounds = words[left].start(), words[min(left + 24, len(words) - 1)].end()
    a, b = bounds
    return Quote(article, start + a, sentence[a:min(b, a + 300)].rstrip())


class ArticleIndex:
    """One in-memory SQLite FTS5 index per paper, shared across policies."""

    def __init__(self, article: str, text: str):
        self.article = article
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE passages USING fts5(body, pos UNINDEXED, tokenize='porter unicode61')")
        self.db.executemany("INSERT INTO passages VALUES (?,?)", ((s, i) for i, s in sentences(text)))

    def close(self):
        self.db.close()

    def retrieve(self, prompt: Prompt, modes: set[str], *, limit: int = LIMIT) -> dict[str, list[Quote]]:
        if prompt.article != self.article:
            raise ValueError("Article/prompt mismatch")
        if type(limit) is not int or limit < 1:
            raise ValueError("Expected a positive retrieval limit")
        queries = expressions(prompt)
        focus = set(terms(" ".join((prompt.intervention, prompt.comparator, prompt.outcome))))
        pools = {}
        for mode in sorted(modes):
            candidates = self.db.execute(
                "SELECT pos,body FROM passages WHERE passages MATCH ? ORDER BY bm25(passages), pos LIMIT ?",
                (queries[mode], limit),
            ) if queries[mode] else ()
            pools[mode] = [excerpt(self.article, pos, s, focus) for pos, s in candidates]
        return pools


def replay(pools: dict[str, list[Quote]], plan: tuple[str, ...]) -> tuple[list[Quote], list[int]]:
    """Prioritize the first search. Use the second only when fewer than three results remain."""
    by_offset = {}
    trace = []
    for role in plan:
        trace.append(len(pools[role]))
        for quote in pools[role]:
            by_offset.setdefault(quote.start, quote)
            if len(by_offset) == LIMIT:
                break
        if len(by_offset) == LIMIT:
            break
    return list(by_offset.values()), trace
