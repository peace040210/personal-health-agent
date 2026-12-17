import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from experiments.retrieval_benchmark.dataset import CachedEmbeddings, unpack
from experiments.retrieval_benchmark.rank import medical
from experiments.retrieval_benchmark.report import compare, evaluate, lexical_misses, metrics
from health_agent.knowledge import KnowledgeBase


class PublicRetrievalTests(unittest.TestCase):
    def test_metrics_collapse_passages_before_scoring(self):
        result = metrics(["b#1", "b#2", "a#1", "a#3"], {"a": 1, "c": 2})
        self.assertEqual(result["returned"], 2)
        self.assertEqual(result["hit1"], 0)
        self.assertEqual(result["hit3"], 1)
        self.assertEqual(result["mrr3"], 0.5)
        self.assertEqual(result["recall10"], 0.5)
        self.assertAlmostEqual(result["ndcg10"], (1 / math.log2(3)) / (2 + 1 / math.log2(3)))

    def test_metric_cutoffs_and_zero_hits(self):
        for pool in ([], ["b"], [str(i) for i in range(10)] + ["a"]):
            self.assertEqual(metrics(pool, {"a": 1})["ndcg10"], 0)
        fourth = metrics(["b", "c", "d", "a"], {"a": 1})
        self.assertEqual((fourth["mrr3"], fourth["hit3"], fourth["recall10"]), (0, 0, 1))
        with self.assertRaises(ValueError):
            metrics(["x"], {})

    def test_validate_run_integrity(self):
        qrels = {"q": {"a": 1}, "s": {"b": 1}}
        row = dict(id="q", bm25=["a"], reranked=["a"])
        second = dict(id="s", bm25=[], reranked=[])
        for rows in ([row], [row, row], [row, dict(second, id="other")],
                     [row, dict(second, bm25=["b", "b"])],
                     [row, dict(second, bm25=["c"], reranked=["c"])],
                     [row, dict(second, reranked=["b"])]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                evaluate(rows, qrels, ["bm25", "reranked"], {"a", "b"})
        with self.assertRaisesRegex(ValueError, "absent"):
            evaluate([row, second], qrels, ["bm25"], {"a"})

    def test_lexical_misses_respect_unique_tokens_and_cutoff(self):
        queries = {"1": "睡眠", "2": " ".join(str(i) for i in range(65)), "3": "深睡"}
        labels = {"1": {"a": 1}, "2": {"b": 1}, "3": {"c": 1}}
        pools = {"1": ["x"], "2": [], "3": ["c"]}
        result = lexical_misses(queries, labels, pools, {"a": ["睡眠"], "b": ["64"]})
        self.assertEqual(result, {"no_shared_token": 1, "outside_pool_with_shared_token": 1})

    def test_paired_changes_preserve_regressions(self):
        hit, miss = metrics(["a"], {"a": 1}), metrics([], {"a": 1})
        rows = [dict(a=miss, b=hit), dict(a=hit, b=miss), dict(a=miss, b=miss)]
        result = compare(rows, "a", "b", repeats=100)
        self.assertEqual(result["fixed"], 1)
        self.assertEqual(result["lost"], 1)
        self.assertEqual(result["hit3"]["delta"], 0)
        self.assertEqual(result, compare(rows, "a", "b", repeats=100))

    def test_medical_reranker_keeps_empty_query_and_checks_resume(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            docs = [dict(id=k, title="日常", text="运动", url=f"https://test.invalid/{k}") for k in "ab"]
            (d / "corpus.jsonl").write_text("".join(json.dumps(row) + "\n" for row in docs))
            KnowledgeBase(d / "bm25.db").import_jsonl(d / "corpus.jsonl")
            (d / "queries.json").write_text(json.dumps({"1": "运动", "2": "睡眠"}))
            pools = [dict(id="1", bm25=["a", "b"]), dict(id="2", bm25=[])]
            (d / "bm25.jsonl").write_text("".join(json.dumps(row) + "\n" for row in pools))
            model = Mock()
            model.score.return_value = [0.1, 0.8]
            rows = list(medical(d, model))
            self.assertEqual(list(rows[0]["reranked"]), ["b", "a"])
            self.assertFalse(rows[1]["reranked"])
            self.assertEqual(list(medical(d, model, rows[:1])), rows[1:])
            model.score.assert_called_once()
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                list(medical(d, model, rows[1:]))
            model.score.return_value = [float("nan"), 1]
            with self.assertRaisesRegex(ValueError, "reranker failed"):
                list(medical(d, model))

    def test_archive_fingerprint_and_embedding_cache(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            (d / "nfcorpus.zip").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "checksum"):
                unpack(d)
            cache = CachedEmbeddings(d)
            self.addCleanup(cache.db.close)
            cache.provider = Mock()
            cache.provider.embed.return_value = [[1.0] * 1024]
            cache.embed("model", ["文档"])
            cache.embed("model", ["文档"])
            cache.provider.embed.assert_called_once_with("model", ["文档"])
            cache.embed("new", ["文档"])
            self.assertEqual(cache.provider.embed.call_count, 2)
