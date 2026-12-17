"""Split-local, text-free Evidence Inference candidate pools for DE policy search."""
import csv
import gzip
import hashlib
import inspect
import io
import json
import os
import re
import sqlite3
import tempfile
import zipfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from health_agent import skill_policy
from health_agent.skill_policy import Item, signals
from health_agent.skill_search import Trial

from . import retrieval, source
from .retrieval import ArticleIndex, terms
from .source import Dataset, Example, FINGERPRINT, PREFIX, Prompt, SPLITS, validate_splits

MODES = ("strict", "metrics", "broader")
DEPTH = 8
# SHA-256 of the pinned archive whose member-level fingerprint was checked by
# source.Dataset. Hashing compressed bytes avoids opening held-out article text.
ARCHIVE_SHA256 = "cfccb8f35a7ae825eea920a8ecfd2b59573907b7cdf3fb9902d3aabee591f8e7"


class _Partition(Dataset):
    """Use Dataset.articles unchanged, but do not construct an all-splits Dataset."""

    def __init__(self, archive: Path, split: str):
        self.archive = archive
        with zipfile.ZipFile(archive) as z:
            self.splits = {s: set(z.read(PREFIX + f"splits/{s}_article_ids.txt").decode().splitlines())
                           for s in SPLITS}
            validate_splits(self.splits)
            allowed = self.splits[split]
            flags = z.read(PREFIX + "README.md").decode().split("### Incorrect:", 1)[1]
            self.flagged = set(re.findall(r"\d+", flags))
            self.prompts, self.annotations = defaultdict(list), defaultdict(list)
            # Upstream provides just one CSV for each table. Stream it and retain
            # only this partition; no other article's body or offsets are scored.
            for table in ("prompts", "annotations"):
                with z.open(PREFIX + table + "_merged.csv") as stream:
                    for row in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig", newline="")):
                        article = row["PMCID"]
                        if article not in allowed:
                            continue
                        uid = row["PromptID"]
                        if table == "prompts":
                            self.prompts[article].append(Prompt(
                                uid, article, row["Intervention"], row["Comparator"], row["Outcome"]))
                        else:
                            self.annotations[article, uid].append(row)


def _trial(index: ArticleIndex, text: str, example: Example) -> Trial:
    p = example.prompt
    focus = set(terms(" ".join((p.intervention, p.comparator, p.outcome))))
    pools, items, positives = {}, {}, set()
    candidates = index.retrieve(p, set(MODES), limit=DEPTH)
    for role in MODES:
        ranked = []
        for q in candidates[role]:
            if not q.verified(p.article, text):
                raise ValueError(f"Invalid evidence extract for {p.id}")
            key = f"{q.start}:{q.end}"
            if key not in items:
                items[key] = Item(key, signals(q.text, focus))
                # 2 * character overlap / combined length >= 0.5. Integer
                # comparison avoids rounding on the boundary.
                if any(4 * (min(q.end, b) - max(q.start, a)) >= len(q.text) + b - a
                       for a, b in example.gold):
                    positives.add(key)
            ranked.append(items[key])
        pools[role] = tuple(ranked)
    return Trial(p.id, p.article, pools, frozenset(positives))


def _record(t: Trial):
    return {"uid": t.uid, "group": t.group, "verified": True, "positives": sorted(t.positives),
            "pools": {k: [i.key for i in pool] for k, pool in t.pools.items()},
            "cues": {i.key: i.cues for pool in t.pools.values() for i in pool}}


def _restore(row: dict, dimensions: int) -> Trial:
    if (set(row) != {"uid", "group", "verified", "positives", "pools", "cues"}
            or row["verified"] is not True or not row["uid"].isdigit() or not row["group"].isdigit()
            or set(row["pools"]) != set(MODES)):
        raise ValueError("Invalid trial metadata")
    items = {}
    for key, cues in row["cues"].items():
        a, b = map(int, key.split(":"))
        if (key != f"{a}:{b}" or a < 0 or not 0 < b - a <= 300 or len(cues) != dimensions
                or not all(type(n) is int for n in cues)):
            raise ValueError("Invalid candidate coordinates or cues")
        items[key] = Item(key, tuple(cues))
    pools = {}
    for name in MODES:
        keys = row["pools"][name]
        if not isinstance(keys, list) or len(keys) > DEPTH or len(set(keys)) != len(keys):
            raise ValueError("Invalid candidate pool")
        pools[name] = tuple(items[k] for k in keys)
    positives = frozenset(row["positives"])
    if (not positives.issubset(items) or sorted(positives) != row["positives"]
            or {item.key for pool in pools.values() for item in pool} != items.keys()):
        raise ValueError("Unreferenced evidence coordinates")
    return Trial(row["uid"], row["group"], pools, positives)


def _encode(row):
    return (json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n").encode()


def _read(path: Path, metadata: dict) -> list[Trial]:
    digest = hashlib.sha256()
    seen = set()
    trials = []
    with gzip.open(path, "rb") as src:
        if json.loads(src.readline()) != metadata:
            raise ValueError("Candidate cache and source/configuration do not match")
        for line in src:
            row = json.loads(line)
            if "sha256" in row:
                if (not trials or row != {"sha256": digest.hexdigest(), "count": len(trials)}
                        or src.read(1)):
                    raise ValueError("Corrupt candidate cache")
                return trials
            digest.update(line)
            t = _restore(row, metadata["dimensions"])
            if t.uid in seen:
                raise ValueError("Duplicate prompt ID")
            seen.add(t.uid)
            trials.append(t)
    raise ValueError("Missing candidate cache checksum")


def load_trials(archive: Path, split: str, cache: Path) -> list[Trial]:
    """Build only the requested split. Reject invalid/stale caches instead of silently reusing them."""
    if split not in SPLITS:
        raise ValueError("Unknown Evidence Inference split")
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Unexpected Evidence Inference archive")
    code = hashlib.sha256()
    for file in (__file__, source.__file__, retrieval.__file__):
        code.update(hashlib.sha256(Path(file).read_bytes()).digest())
    # Only the cue extractor affects this cache, never the downstream policy.
    code.update(inspect.getsource(signals).encode())
    code.update(_encode([skill_policy.CUES, [(r.pattern, r.flags) for r in skill_policy._PATTERNS]]))
    metadata = dict(schema=1, split=split, fingerprint=FINGERPRINT, archive=ARCHIVE_SHA256,
                    depth=DEPTH, code=code.hexdigest(), sqlite=sqlite3.sqlite_version,
                    dimensions=len(signals("", set())))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{split}.jsonl.gz"
    if path.exists():
        return _read(path, metadata)
    data = _Partition(archive, split)
    counts = Counter()
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        staged = Path(tmp) / path.name
        digest = hashlib.sha256()
        with staged.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
            stream.write(_encode(metadata))
            for text, examples in data.articles(split, counts):
                with closing(ArticleIndex(examples[0].prompt.article, text)) as index:
                    for example in examples:
                        line = _encode(_record(_trial(index, text, example)))
                        digest.update(line)
                        stream.write(line)
            stream.write(_encode({"sha256": digest.hexdigest(), "count": counts["included_prompts"]}))
        trials = _read(staged, metadata)
        os.replace(staged, path)
    return trials
