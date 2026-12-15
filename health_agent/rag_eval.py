"""Reproducible, offline passage retrieval and evidence-selection comparisons."""

import argparse
import json
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .domain import Metric
from .evidence import EvidenceResearch, EvidenceScope
from .knowledge import KnowledgeBase
from .reranker import LocalReranker


class OfflineSources:
    web_key = ""

    def pubmed(self, query: str) -> tuple:
        return ()

    medlineplus = pubmed

    def data_commons(self, variable: str, entity: str, place: str) -> tuple:
        return ()


def evaluate(knowledge: KnowledgeBase, cases: list[dict]) -> dict:
    with closing(sqlite3.connect(knowledge.path)) as database:
        texts = dict(database.execute("SELECT passage_key, text FROM kb_passages"))
    unknown = {passage for case in cases for passage in case["passages"]} - texts.keys()
    if unknown:
        raise ValueError(f"Expected passages are absent from the index: {sorted(unknown)}")

    traces: list[dict] = []
    research = EvidenceResearch(OfflineSources(), knowledge=knowledge, trace=traces.append)
    scope_of = lambda item: EvidenceScope.from_question(Metric(item["metric"]), item["question"])
    research.run(scope_of(cases[0]))  # Warm model load is measured separately from query latency.
    traces.clear()
    runs = []
    for case in cases:
        report = research.run(scope_of(case))
        trace = traces.pop()["local"]
        if trace is None:
            raise RuntimeError(f"Missing local retrieval trace for {case['id']}")
        expected = set(case["passages"])
        cited = [item.passage_id for item in report.findings if item.passage_id]
        rank = next((i for i, passage in enumerate(trace["selected"][:3], 1) if passage in expected), None)
        verified = [item for item in report.findings if item.passage_id and item.quote]
        runs.append({
            "id": case["id"], "group": case["group"], "answerable": bool(expected),
            "found_at_12": bool(expected.intersection(trace["fused"][:12])),
            "reciprocal_rank_at_3": 1 / rank if rank else 0,
            "cited_gold": bool(expected.intersection(cited)), "answered": bool(cited),
            "quote_count": len(verified),
            "quotes_in_passage": sum(item.quote.removesuffix("…") in texts[item.passage_id] for item in verified),
            "selected": trace["selected"], "cited": cited, "elapsed_ms": trace["elapsed_ms"],
            "dense_count": len(trace["dense"]), "rerank_status": trace["rerank_status"],
        })
    answerable = [row for row in runs if row["answerable"]]
    unanswerable = [row for row in runs if not row["answerable"]]
    quotes = sum(row["quote_count"] for row in runs)
    times = sorted(row["elapsed_ms"] for row in runs)
    return {
        "summary": {
            "answerable": len(answerable), "unanswerable": len(unanswerable),
            "recall_at_12": round(mean(row["found_at_12"] for row in answerable), 4),
            "mrr_at_3": round(mean(row["reciprocal_rank_at_3"] for row in answerable), 4),
            "gold_citation_rate": round(mean(row["cited_gold"] for row in answerable), 4),
            "unsupported_answer_rate": round(mean(row["answered"] for row in unanswerable), 4),
            "quote_integrity": round(sum(row["quotes_in_passage"] for row in runs) / quotes, 4) if quotes else None,
            "p95_retrieval_ms": times[math.ceil(0.95 * len(times)) - 1],
            "dense_queries": sum(row["dense_count"] > 0 for row in runs),
            "reranked_queries": sum(row["rerank_status"] == "applied" for row in runs),
            "rerank_fallbacks": sum(row["rerank_status"] == "fallback" for row in runs),
        },
        "cases": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("examples/evidence_kb.jsonl"))
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("evals") / "rag_cases.json")
    parser.add_argument("--embedding", action="append", default=[])
    parser.add_argument("--reranker")
    parser.add_argument("--index-dir", type=Path, help="Keep the built indexes in this directory.")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    cases = json.loads(options.cases.read_text(encoding="utf-8"))
    reranker = LocalReranker(options.reranker) if options.reranker else None
    results = {}
    with TemporaryDirectory(prefix="qibu-rag-eval-") as temporary:
        directory = options.index_dir or Path(temporary)
        directory.mkdir(parents=True, exist_ok=True)
        for model in ("", *options.embedding):
            label = model or "bm25"
            name = re.sub(r"[^a-zA-Z0-9_-]", "-", label)
            path = directory / f"evidence-{name}.sqlite3"
            knowledge = KnowledgeBase(path)
            knowledge.import_jsonl(options.corpus, embedding_model=model)
            results[label] = evaluate(knowledge, cases)
            if reranker is not None and model:
                results[f"{label}+reranker"] = evaluate(KnowledgeBase(path, reranker=reranker), cases)
    output = {"online_sources": "disabled", "case_count": len(cases), "results": results}
    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({label: result["summary"] for label, result in results.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
