"""Run the project's retrieval stack. No gold labels enter the search calls."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import time

from health_agent.knowledge import KnowledgeBase
from health_agent.reranker import LocalReranker
from .dataset import CachedEmbeddings, MODEL, unpack


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def medical(directory: Path, reranker, checkpoint=()):
    queries = json.loads((directory / "queries.json").read_text(encoding="utf-8"))
    kb = KnowledgeBase(directory / "bm25.db", reranker=reranker)
    pools = read_jsonl(directory / "bm25.jsonl")
    if len(checkpoint) > len(pools):
        raise ValueError("Invalid checkpoint size")
    for i, row in enumerate(pools):
        # Exactly one passage per article for this corpus. Assert equality
        # with the plain BM25 retrieval before comparing rankings.
        qid = row["id"]
        if i < len(checkpoint):
            saved = checkpoint[i]
            if (saved["id"] != qid or row["bm25"] != saved["bm25"]
                    or sorted(row["bm25"]) != sorted(saved["reranked"])):
                raise ValueError("Stale checkpoint")
            continue
        result = kb.search(queries[qid], trace=True, limit=12)
        if (result.mode != "bm25" or list(result.trace.fused[:12]) != row["bm25"]
                or result.trace.rerank_status != ("applied" if row["bm25"] else "empty")):
            raise ValueError(f"BM25 pool mismatch or reranker failed for {qid}")
        yield dict(**row, reranked=result.trace.selected)


class IndexedKB(KnowledgeBase):
    """Batch the exact dot products once, leaving FTS, RRF and selection unchanged."""
    def prepare(self, queries):
        import numpy as np

        with closing(sqlite3.connect(self.path)) as db:
            # The scalar implementation sorts (score, rowid) in descending order.
            # Preserve this tie break for exact duplicate passages.
            rows = db.execute("SELECT id,embedding FROM kb_passages ORDER BY id DESC").fetchall()
            if len(rows) != 11654 or not all(len(r[1]) == 4096 for r in rows):
                raise ValueError("Incomplete NFCorpus vector index")
            corpus = np.frombuffer(b"".join(r[1] for r in rows), dtype="<f4").reshape(len(rows), -1)
            vectors = np.array([self.embeddings.embed(MODEL, [q])[0] for q in queries])
            scores = vectors @ corpus.astype(np.float64).T
            indices = np.argsort(-scores, axis=1, kind="stable")[:, :20]
            self.ranks = {q: [rows[j][0] for j in rank] for q, rank in zip(queries, indices, strict=True)}
            for q in list(queries)[::40]:
                if super()._dense(db, MODEL, q, 20) != self.ranks[q]:
                    raise ValueError("Reference and accelerated dense ranks disagree")

    def _dense(self, database, model, query, limit):
        if model != MODEL or limit != 20:
            raise ValueError("Unexpected dense configuration")
        return self.ranks[query]


def nfcorpus(directory: Path, reranker):
    queries, _ = unpack(directory)
    lexical = KnowledgeBase(directory / "bm25.db")
    cache = CachedEmbeddings(directory)
    kb = IndexedKB(directory / "hybrid.db", embeddings=cache)
    try:
        kb.prepare(queries.values())
        for qid, text in queries.items():
            a = lexical.search(text, trace=True, limit=12)
            kb.reranker = None
            b = kb.search(text, trace=True, limit=12)
            kb.reranker = reranker
            c = kb.search(text, trace=True, limit=12)
            if (a.mode != "bm25" or b.mode != "hybrid" or c.mode != "hybrid" or c.trace.rerank_status != "applied"
                    or b.trace.fused != c.trace.fused or a.trace.bm25 != b.trace.bm25
                    or sorted(c.trace.reranked) != sorted(b.trace.fused[:12])):
                raise ValueError(f"Unexpected retrieval mode or candidate mismatch for {qid}")
            yield dict(id=qid, bm25=a.trace.selected, hybrid=b.trace.selected, reranked=c.trace.selected,
                       candidates=b.trace.fused[:12])
    finally:
        cache.db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["nfcorpus", "medical"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("reranker", type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue a MedicalRetrieval run with the same weights")
    args = parser.parse_args()
    if args.resume and args.task != "medical":
        parser.error("--resume requires medical")
    ranks = args.directory / "ranks.jsonl"
    checkpoint = read_jsonl(ranks) if args.resume else []
    engine = LocalReranker(str(args.reranker))
    run = medical(args.directory, engine, checkpoint) if args.task == "medical" else nfcorpus(args.directory, engine)
    start = time.monotonic()
    with ranks.open("a" if checkpoint else "w", encoding="utf-8") as output:
        for i, row in enumerate(run, 1 + len(checkpoint)):
            output.write(json.dumps(row) + "\n")
            if i in (1, 5, 10) or not i % 25:
                output.flush()
                print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    main()
