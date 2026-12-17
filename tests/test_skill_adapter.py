"""All adapter tests use local fixtures, never real held-out articles."""
import gzip
import hashlib
import json
import unittest
import zipfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from experiments.skill_benchmark import adapter
from experiments.skill_benchmark.retrieval import ArticleIndex, Quote
from experiments.skill_benchmark.source import Example, PREFIX, Prompt


PROMPT = Prompt("1", "11", "walk", "control", "steps")
SENTENCE = "The walk group and control group recorded daily steps."


class CandidateTest(unittest.TestCase):
    def test_retrieval_is_blind_and_preserves_legacy_budget(self):
        text = "\n".join([SENTENCE] * 10)
        length = len(SENTENCE)
        first = Example(PROMPT, ((0, length),))
        last = Example(PROMPT, ((len(text) - length, len(text)),))
        with closing(ArticleIndex(PROMPT.article, text)) as index:
            original = index.retrieve(PROMPT, set(adapter.MODES))
            a = adapter._trial(index, text, first)
            b = adapter._trial(index, text, last)
            with self.assertRaises(ValueError):
                index.retrieve(PROMPT, {"strict"}, limit=0)
        self.assertEqual(a.pools, b.pools)
        self.assertEqual(a.positives, {f"0:{length}"})
        self.assertFalse(b.positives)
        for role in adapter.MODES:
            self.assertEqual(len(original[role]), 3)
            self.assertEqual(len(a.pools[role]), 8)
            self.assertEqual([item.key for item in a.pools[role][:3]],
                             [f"{q.start}:{q.end}" for q in original[role]])
            self.assertEqual(a.pools[role][0].cues, adapter.signals(SENTENCE, {"walk", "control", "steps"}))

    def test_half_overlap_and_all_candidates_must_be_verified(self):
        text = "one two three " + "word " * 30
        index = Mock()
        pools = {"strict": [Quote("11", 0, text[:13])], "metrics": [], "broader": []}
        index.retrieve.return_value = pools
        for stop, expected in ((39, {"0:13"}), (40, set())):
            trial = adapter._trial(index, text, Example(PROMPT, ((0, stop),)))
            self.assertEqual(trial.positives, expected)
        for bad in (Quote("12", 0, text[:13]), Quote("11", 0, "edited"), Quote("11", 0, text)):
            pools["broader"] = [bad]
            with self.assertRaisesRegex(ValueError, "Invalid evidence"):
                adapter._trial(index, text, Example(PROMPT, ((0, 39),)))


class PartitionCacheTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.archive = Path(folder.name) / "source.zip"
        self.cache = Path(folder.name) / "cache"
        self.path = self.cache / "train.jsonl.gz"
        # Include ID manifests for all splits, but supply only the requested article text.
        with zipfile.ZipFile(self.archive, "w") as z:
            for split, article in zip(("train", "validation", "test"), ("11", "12", "13")):
                z.writestr(PREFIX + f"splits/{split}_article_ids.txt", article)
            z.writestr(PREFIX + "README.md", "### Incorrect:\n99")
            z.writestr(PREFIX + "txt_files/PMC11.txt", SENTENCE)
            z.writestr(PREFIX + "prompts_merged.csv",
                       "PromptID,PMCID,Intervention,Comparator,Outcome\n"
                       "1,11,walk,control,steps\n2,11,walk,control,steps\n"
                       "99,11,walk,control,time\n3,11,walk,control,distance\n"
                       "4,12,walk,control,steps\n5,13,walk,control,steps\n")
            z.writestr(PREFIX + "annotations_merged.csv",
                       "PromptID,PMCID,Valid Label,Valid Reasoning,Evidence Start,Evidence End,Annotations\n"
                       + "".join(f"{i},11,True,True,0,{len(SENTENCE)},{SENTENCE}\n" for i in (1, 2, 99))
                       + "3,11,True,True,0,3,unverified\n")
        checksum = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.enterContext(patch.object(adapter, "ARCHIVE_SHA256", checksum))

    def load(self):
        return adapter.load_trials(self.archive, "train", self.cache)

    def test_cache_has_only_requested_split_no_text_and_no_invalid_rows(self):
        trials = self.load()
        self.assertEqual([(t.uid, t.group) for t in trials], [("1", "11")])
        self.assertEqual(list(self.cache.iterdir()), [self.path])
        data = gzip.decompress(self.path.read_bytes())
        self.assertNotIn(b"walk", data)
        self.assertNotIn(b"steps", data)
        self.assertTrue(json.loads(data.splitlines()[1])["verified"])
        with patch.object(adapter, "_Partition", side_effect=AssertionError):
            self.assertEqual(trials, self.load())

    def test_reject_wrong_source_and_split(self):
        self.load()
        with self.assertRaisesRegex(ValueError, "Unknown"):
            adapter.load_trials(self.archive, "all", self.cache)
        self.archive.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.load()

    def test_reject_stale_or_modified_records(self):
        self.load()
        header, row, footer = map(json.loads, gzip.decompress(self.path.read_bytes()).splitlines())
        for overrides in ({"verified": False}, {"positives": ["0:999"]}, {"uid": "100"},
                          {"pools": {**row["pools"], "strict": ["0:1"] * 9}}):
            with self.subTest(overrides=overrides):
                data = b"".join(map(adapter._encode, [header, {**row, **overrides}, footer]))
                self.path.write_bytes(gzip.compress(data))
                with self.assertRaises(ValueError):
                    self.load()
        self.path.write_bytes(gzip.compress(adapter._encode({**header, "split": "validation"})))
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.load()

    def test_failed_build_does_not_publish_partial_cache(self):
        with patch.object(adapter, "_trial", side_effect=ValueError("invalid")):
            with self.assertRaisesRegex(ValueError, "invalid"):
                self.load()
        self.assertEqual(list(self.cache.iterdir()), [])
        self.assertEqual(len(self.load()), 1)
