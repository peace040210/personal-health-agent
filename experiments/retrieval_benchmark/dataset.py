"""Load the unmodified BEIR NFCorpus collection and cache local passage embeddings."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import struct
import time
from zipfile import ZipFile

from health_agent.knowledge import KnowledgeBase, OllamaEmbeddings

SHA256 = "efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b"
MODEL = "bge-m3:latest"


def unpack(directory: Path):
    archive = directory / "nfcorpus.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError("NFCorpus archive checksum mismatch")
    with ZipFile(archive) as z:
        with (directory / "corpus.jsonl").open("w", encoding="utf-8") as out:
            for line in z.open("nfcorpus/corpus.jsonl"):
                row = json.loads(line)
                doc = dict(id=row["_id"], title=row["title"], text=row["text"],
                           url=row["metadata"]["url"].replace("http://", "https://", 1).replace(" ", ""))
                out.write(json.dumps(doc) + "\n")
        queries = {}
        for line in z.open("nfcorpus/queries.jsonl"):
            row = json.loads(line)
            queries[row["_id"]] = row["text"]
        qrels = {}
        table = csv.reader(io.StringIO(z.read("nfcorpus/qrels/test.tsv").decode()), delimiter="\t")
        next(table)
        for query, document, grade in table:
            group = qrels.setdefault(query, {})
            if document in group:
                raise ValueError("duplicate relevance judgment")
            group[document] = int(grade)
    if len(qrels) != 323 or sum(map(len, qrels.values())) != 12334:
        raise ValueError("Incomplete BEIR test split")
    return {q: queries[q] for q in qrels}, qrels


class CachedEmbeddings:
    """Persist only completed batches. Keep a separate directory for each model build."""
    def __init__(self, directory):
        self.provider = OllamaEmbeddings()
        self.db = sqlite3.connect(directory / "vectors.db")
        self.db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, vector BLOB)")
        self.start = time.monotonic()
        self.count = 0

    def embed(self, model, texts):
        keys = [hashlib.sha256((model + "\0" + t).encode()).hexdigest() for t in texts]
        found = {}
        for key in keys:
            row = self.db.execute("SELECT vector FROM cache WHERE key=?", (key,)).fetchone()
            if row:
                found[key] = list(struct.unpack("<1024f", row[0]))
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in found}
        if missing:
            vectors = self.provider.embed(model, list(missing.values()))
            with self.db:
                for key, vec in zip(missing, vectors, strict=True):
                    blob = struct.pack("<1024f", *vec)
                    self.db.execute("INSERT INTO cache VALUES (?, ?)", (key, blob))
                    found[key] = list(struct.unpack("<1024f", blob))
            self.count += len(missing)
            if len(texts) > 1:
                print(f"Encoded {self.count} new passages in {time.monotonic()-self.start:.1f}s", flush=True)
        return [found[k] for k in keys]


def index(directory: Path):
    queries, _ = unpack(directory)
    cache = CachedEmbeddings(directory)
    try:
        for mode, model in (("bm25", ""), ("hybrid", MODEL)):
            kb = KnowledgeBase(directory / f"{mode}.db", embeddings=cache)
            counts = kb.import_jsonl(directory / "corpus.jsonl", embedding_model=model)
            print(mode, counts, flush=True)
        texts = list(queries.values())
        for start in range(0, len(texts), 32):
            cache.embed(MODEL, texts[start:start+32])
    finally:
        cache.db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    index(parser.parse_args().directory)
