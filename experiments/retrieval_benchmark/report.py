"""Document-level metrics from complete, ID-aligned retrieval runs."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import sqlite3
from contextlib import closing
from statistics import mean

from health_agent.knowledge import _tokens

from . import dataset, medical
from .rank import read_jsonl


def document_order(passages):
    # Official relevance is at document level, not at chunk level.
    return list(dict.fromkeys(key.partition("#")[0] for key in passages))


def metrics(passages, judgments):
    if not judgments or min(judgments.values()) < 1:
        raise ValueError("No positive judgments")
    docs = document_order(passages)
    gains = [judgments.get(doc, 0) for doc in docs]
    first = next((i for i, grade in enumerate(gains, 1) if grade), 0)

    def dcg(grades):
        return sum(g / math.log2(i + 2) for i, g in enumerate(grades[:10]))

    return {
        "hit1": int(first == 1),
        "hit3": int(0 < first <= 3),
        "mrr3": 1 / first if 0 < first <= 3 else 0.0,
        "recall10": sum(g > 0 for g in gains[:10]) / len(judgments),
        "ndcg10": dcg(gains) / dcg(sorted(judgments.values(), reverse=True)),
        "returned": len(docs),
    }


def compare(rows, before, after, repeats=2000):
    changes = [r[after]["hit3"] - r[before]["hit3"] for r in rows]
    result = dict(fixed=changes.count(1), lost=changes.count(-1))
    rng = random.Random(20261217)
    for field in ("hit3", "mrr3", "ndcg10"):
        diff = [r[after][field] - r[before][field] for r in rows]
        boot = sorted(sum(rng.choices(diff, k=len(diff))) / len(diff) for _ in range(repeats))
        result[field] = dict(delta=mean(diff), lower=boot[int(.025 * repeats)], upper=boot[int(.975 * repeats)])
    return result


def evaluate(predictions, qrels, modes, passage_ids):
    if len(predictions) != len(qrels) or {x["id"] for x in predictions} != qrels.keys():
        raise ValueError("Missing, unknown or duplicate query IDs")
    doc_ids = set(document_order(passage_ids))
    if any(set(labels) - doc_ids for labels in qrels.values()):
        raise ValueError("Gold document absent from corpus")
    rows = []
    for row in predictions:
        detail = {"id": row["id"]}
        for mode in modes:
            pool = row[mode]
            if len(pool) > 12 or len(set(pool)) != len(pool) or set(pool) - passage_ids:
                raise ValueError("Invalid ranked passage list")
            detail[mode] = metrics(pool, qrels[row["id"]])
        if modes[-1] == "reranked" and "hybrid" not in modes and set(row["bm25"]) != set(row["reranked"]):
            raise ValueError("MedicalRetrieval reranking must preserve the BM25 candidate pool")
        rows.append(detail)
    return rows


def lexical_misses(queries, judgments, pools, indexed_terms):
    """Diagnose missing positives for the single-label Chinese collection."""
    no_match = below_cutoff = 0
    for qid, labels in judgments.items():
        target, = labels
        if target in pools[qid]:
            continue
        # Mirror KnowledgeBase.search's 64 unique token limit for the OR expression.
        terms = list(dict.fromkeys(_tokens(queries[qid])))[:64]
        if set(terms).intersection(indexed_terms[target]):
            below_cutoff += 1
        else:
            no_match += 1
    return dict(no_shared_token=no_match, outside_pool_with_shared_token=below_cutoff)


def report(directory, task, *, baseline=False):
    inputs = medical if task == "medical" else dataset
    queries, qrels = inputs.unpack(directory)
    modes = ["bm25", "reranked"] if task == "medical" else ["bm25", "hybrid", "reranked"]
    if baseline:
        modes = ["bm25"]
    predictions = read_jsonl(directory / ("bm25.jsonl" if baseline else "ranks.jsonl"))
    with closing(sqlite3.connect((directory / "bm25.db").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        passage_ids = {r[0] for r in db.execute("SELECT passage_key FROM kb_passages")}
        if task == "medical":
            targets = {doc for labels in qrels.values() for doc in labels}
            indexed_terms = {doc: terms.split() for doc, terms in db.execute(
                "SELECT p.passage_key, t.tokens FROM kb_passages p JOIN kb_terms t ON p.id=t.rowid"
            ) if doc in targets}
    rows = evaluate(predictions, qrels, modes, passage_ids)
    results = dict(queries=len(qrels), passages=len(passage_ids), documents=len(document_order(passage_ids)),
                   judgments=sum(map(len, qrels.values())), scores={}, paired={})
    for index, mode in enumerate(modes):
        result = {key: mean(row[mode][key] for row in rows) for key in rows[0][mode]}
        result["hits"] = sum(row[mode]["hit3"] for row in rows)
        results["scores"][mode] = result
        for before in modes[:index]:
            results["paired"][f"{before}_to_{mode}"] = compare(rows, before, mode)
    if task == "medical":
        pools = {r["id"]: r["bm25"] for r in predictions}
    else:
        pools = {r["id"]: r["candidates"] for r in predictions}
    if any(len(v) > 12 or len(set(v)) != len(v) or set(v) - passage_ids for v in pools.values()):
        raise ValueError("Invalid reranking pool")
    results["pool"] = {
        "empty": sum(not pool for pool in pools.values()),
        "with_positive": sum(bool(qrels[q].keys() & set(document_order(pool))) for q, pool in pools.items()),
    }
    if task == "medical":
        results["pool"]["misses"] = lexical_misses(queries, qrels, pools, indexed_terms)
    prefix = "baseline" if baseline else "report"
    data = json.dumps(results, indent=2, ensure_ascii=False)
    (directory / f"{prefix}.json").write_text(data + "\n", encoding="utf-8")
    with (directory / f"{prefix}.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["query_id", "mode", *rows[0]["bm25"]])
        for row in rows:
            for mode in modes:
                writer.writerow([row["id"], mode, *row[mode].values()])
    print(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["medical", "nfcorpus"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Score the Chinese BM25-only run")
    args = parser.parse_args()
    if args.baseline and args.task != "medical":
        parser.error("--baseline requires medical")
    report(args.directory, args.task, baseline=args.baseline)
