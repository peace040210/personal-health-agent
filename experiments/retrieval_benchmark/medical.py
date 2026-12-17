"""Chinese BM25 baseline on the full MTEB MedicalRetrieval dev collection.

The IDs in this collection correlate with query order. Hash the insertion
order so SQLite's tie breaking on rowid cannot favor the first documents.
No query ID or URL is included in the indexed content.
"""
import argparse
import hashlib
import json
from pathlib import Path

from health_agent.knowledge import KnowledgeBase

REVISION = "bc05e883de33f26fb745fe57092796ceb65a48bb"
FILES = {
    "queries": "772c356849c5a7ff8a4348bdc9dc9a07e4e0a80899c33f66a143c20c21259c7f",
    "corpus": "ac480b58f2b3668585b5a544440af29d46a5070740b9f8088d3db81c6fbcb900",
    "data": "cf879a5802402a31f541b21d6f70cb878575e901fc1594b645c8ef7bbf66e2db",
}


def unpack(directory: Path):
    import duckdb

    def rows(key):
        path = directory / f"{key}.parquet"
        if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[key]:
            raise ValueError(f"Unexpected MedicalRetrieval {key} checksum")
        return duckdb.read_parquet(str(path)).fetchall()

    query_rows = rows("queries")
    queries = {str(q): text for q, text in query_rows}
    qrels = {}
    for qid, doc, grade in rows("data"):
        if str(qid) in qrels or int(grade) != 1:
            raise ValueError("Expected a single positive judgment per query")
        qrels[str(qid)] = {str(doc): int(grade)}
    corpus = rows("corpus")
    if (len(corpus) != 100999 or len(query_rows) != 1000 or len(qrels) != 1000
            or queries.keys() != qrels.keys()):
        raise ValueError("Unexpected MedicalRetrieval split")
    corpus.sort(key=lambda row: hashlib.sha256(str(row[0]).encode()).digest())
    with (directory / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for key, text, title in corpus:
            # The source has no titles or canonical URLs. Use punctuation
            # (no FTS tokens) and inert identifiers for the local adapter.
            doc = dict(id=str(key), title=title or "·", text=text, url=f"https://medical.invalid/{key}")
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    (directory / "queries.json").write_text(json.dumps(queries, ensure_ascii=False), encoding="utf-8")
    return queries, qrels


def index(directory: Path):
    queries, qrels = unpack(directory)
    kb = KnowledgeBase(directory / "bm25.db")
    counts = kb.import_jsonl(directory / "corpus.jsonl")
    print(counts, flush=True)
    with (directory / "bm25.jsonl").open("w", encoding="utf-8") as out:
        for i, (qid, text) in enumerate(queries.items(), 1):
            result = kb.search(text, limit=12, trace=True)
            if not result.trace or result.mode != "bm25":
                raise ValueError(f"Incomplete trace at {qid}")
            out.write(json.dumps(dict(id=qid, bm25=result.trace.selected)) + "\n")
            if i % 100 == 0:
                print(i, len(qrels), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    index(parser.parse_args().directory)
