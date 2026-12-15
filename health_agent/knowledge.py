"""Local evidence corpus with SQLite FTS5 and optional dense retrieval."""

import hashlib
import json
import math
import os
import re
import sqlite3
import struct
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .evidence_sources import EvidenceDocument, _https
from .reranker import Reranker


LOCAL_KNOWLEDGE = "本地知识库"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS kb_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kb_sources (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, url TEXT NOT NULL, fingerprint TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kb_passages (
    id INTEGER PRIMARY KEY, source_id TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB,
    passage_key TEXT NOT NULL DEFAULT '', section TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (source_id) REFERENCES kb_sources(id)
);
CREATE INDEX IF NOT EXISTS kb_passages_source ON kb_passages(source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS kb_terms USING fts5(tokens);
"""
_WORDS = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")


def _tokens(text: str) -> list[str]:
    tokens = []
    for value in _WORDS.findall(text.lower()):
        if value.isascii() or len(value) == 1:
            tokens.append(value)
        else:
            tokens.extend(value[i:i + 2] for i in range(len(value) - 1))
    return tokens


def _passages(text: str) -> tuple[str, ...]:
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + 650, len(text))
        if end < len(text):
            boundary = max(text.rfind(mark, start + 380, end) for mark in ("。", "！", "？", "\n", ". "))
            if boundary >= 0:
                end = boundary + 1
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end == len(text):
            break
        start = end - 65
    return tuple(chunks)


@dataclass(frozen=True)
class SourceSection:
    id: str
    heading: str
    text: str


def _sections(item: dict) -> tuple[SourceSection, ...]:
    if "sections" not in item:
        text = item.get("text")
        if isinstance(text, str) and text.strip():
            return (SourceSection("", "", text.strip()),)
        raise ValueError("需要非空 text 或 sections")
    sections = item["sections"]
    if "text" in item or not isinstance(sections, list) or not sections:
        raise ValueError("sections 必须是非空列表，且和 text 二选一")
    result = []
    seen = set()
    for section in sections:
        if not isinstance(section, dict):
            raise ValueError("每个章节必须是 JSON 对象")
        fields = [section.get(key) for key in ("id", "heading", "text")]
        if any(not isinstance(value, str) or not value.strip() for value in fields):
            raise ValueError("章节需要非空 id、heading 和 text")
        key, heading, text = (value.strip() for value in fields)
        if "#" in key or key in seen:
            raise ValueError("章节 ID 必须唯一且不能包含 #")
        seen.add(key)
        result.append(SourceSection(key, heading, text))
    return tuple(result)


def _source_passages(key: str, sections: tuple[SourceSection, ...]) -> list[tuple[str, str, str]]:
    result = []
    for section in sections:
        prefix = f"{key}#{section.id}" if section.id else key
        chunks = _passages(section.text)
        for i, chunk in enumerate(chunks, 1):
            part_id = f"{prefix}#{i}" if len(chunks) > 1 else prefix
            result.append((part_id, section.heading, chunk))
    return result


def _vector(values: object) -> list[float]:
    if not isinstance(values, list) or not values or any(type(v) not in (int, float) for v in values):
        raise ValueError("Embedding service returned an invalid vector.")
    try:
        size = math.sqrt(sum(value * value for value in values))
    except (OverflowError, ValueError) as error:
        raise ValueError("Embedding service returned invalid values.") from error
    if not size or not math.isfinite(size):
        raise ValueError("Embedding service returned invalid values.")
    return [value / size for value in values]


class OllamaEmbeddings:
    def __init__(self):
        self.opener = build_opener(ProxyHandler({}))

    def embed(self, model: str, texts: list[str]) -> list[list[float]]:
        host = os.getenv("OLLAMA_HOST") or "127.0.0.1:11434"
        address = urlsplit(host if "://" in host else f"http://{host}")
        if (address.scheme != "http" or address.hostname not in {"127.0.0.1", "localhost", "::1"}
                or address.username or address.password or address.path not in {"", "/"} or address.query or address.fragment):
            raise ValueError("Ollama embeddings require a loopback OLLAMA_HOST.")
        body = {"model": model, "input": texts}
        request = Request(f"{address.scheme}://{address.netloc}/api/embed", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=20) as response:
                vectors = json.load(response)["embeddings"]
        except (URLError, OSError, TimeoutError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Ollama embedding model is unavailable: {model}") from error
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise ValueError("Embedding service returned an unexpected batch size.")
        vectors = [_vector(vector) for vector in vectors]
        if len({len(vector) for vector in vectors}) != 1:
            raise ValueError("Embedding service returned inconsistent vector dimensions.")
        return vectors


@dataclass(frozen=True)
class KnowledgeResult:
    documents: tuple[EvidenceDocument, ...]
    mode: str
    trace: "RetrievalTrace | None" = None
    relevance: dict[str, float] | None = None


@dataclass(frozen=True)
class RetrievalTrace:
    embedding_model: str
    bm25: tuple[str, ...]
    dense: tuple[str, ...]
    fused: tuple[str, ...]
    reranked: tuple[str, ...]
    rerank_scores: dict[str, float]
    selected: tuple[str, ...]
    rerank_status: str
    elapsed_ms: float


class KnowledgeBase:
    def __init__(self, path: Path, embeddings: OllamaEmbeddings | None = None,
                 *, reranker: Reranker | None = None):
        self.path = path.resolve()
        self.embeddings = embeddings or OllamaEmbeddings()
        self.reranker = reranker

    def import_jsonl(self, filename: Path, *, embedding_model: str | None = None) -> tuple[int, int]:
        rows = self._read_sources(filename)
        with closing(sqlite3.connect(self.path, timeout=30)) as database:
            database.executescript(_SCHEMA)
            database.execute("BEGIN IMMEDIATE")
            columns = {column[1] for column in database.execute("PRAGMA table_info(kb_passages)")}
            if "passage_key" not in columns:
                database.execute("ALTER TABLE kb_passages ADD COLUMN passage_key TEXT NOT NULL DEFAULT ''")
            if "section" not in columns:
                database.execute("ALTER TABLE kb_passages ADD COLUMN section TEXT NOT NULL DEFAULT ''")
            setting = database.execute("SELECT value FROM kb_settings WHERE name = 'embedding_model'").fetchone()
            previous_model = setting[0] if setting else ""
            model = embedding_model if embedding_model is not None else previous_model
            if setting and model != previous_model:
                raise ValueError("Use the existing index's embedding model or create a new index.")
            updates = []
            for key, title, url, sections in rows:
                parts = _source_passages(key, sections)
                fingerprint = hashlib.sha256(json.dumps([title, url, parts], ensure_ascii=False).encode()).hexdigest()
                existing = database.execute("SELECT fingerprint FROM kb_sources WHERE id = ?", (key,)).fetchone()
                if existing is None or existing[0] != fingerprint:
                    updates.append((key, title, url, fingerprint, parts))
            texts = [EvidenceDocument(LOCAL_KNOWLEDGE, title, url, part, section=section).search_text
                     for _, title, url, _, parts in updates for _, section, part in parts]
            vectors = self._embed_passages(model, texts)
            if vectors:
                width = len(vectors[0])
                stored = database.execute("SELECT length(embedding) FROM kb_passages WHERE embedding IS NOT NULL LIMIT 1").fetchone()
                if (stored and stored[0] != 4 * width) or any(len(v) != width for v in vectors):
                    raise ValueError("Embedding dimensions changed. Use a new index for this model.")
            packed = iter(struct.pack(f"<{len(v)}f", *v) for v in vectors)
            with database:
                database.execute("INSERT OR IGNORE INTO kb_settings VALUES ('embedding_model', ?)", (model,))
                for key, title, url, fingerprint, parts in updates:
                    database.execute("""DELETE FROM kb_terms WHERE rowid IN
                                     (SELECT id FROM kb_passages WHERE source_id = ?)""", (key,))
                    database.execute("DELETE FROM kb_passages WHERE source_id = ?", (key,))
                    database.execute("""INSERT INTO kb_sources VALUES (?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET
                                     title = excluded.title, url = excluded.url, fingerprint = excluded.fingerprint""",
                                     (key, title, url, fingerprint))
                    for passage_key, section, part in parts:
                        key_row = database.execute("""INSERT INTO kb_passages(source_id, text, embedding, passage_key, section)
                                                   VALUES (?, ?, ?, ?, ?)""",
                                                   (key, part, next(packed, None), passage_key, section)).lastrowid
                        database.execute("INSERT INTO kb_terms(rowid, tokens) VALUES (?, ?)",
                                         (key_row, " ".join(_tokens(f"{title} {section} {part}"))))
        return len(updates), len(texts)

    def _embed_passages(self, model: str, texts: list[str]) -> list[list[float]]:
        if not model:
            return []
        return [vector for position in range(0, len(texts), 32)
                for vector in self.embeddings.embed(model, texts[position:position + 32])]

    def _read_sources(self, filename: Path) -> list[tuple[str, str, str, tuple[SourceSection, ...]]]:
        rows = []
        seen = set()
        with filename.open(encoding="utf-8-sig") as file:
            for number, line in enumerate(file, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError("每行需要一个 JSON 对象")
                    title = item.get("title")
                    url = _https(item.get("url"))
                    if not isinstance(title, str) or not title.strip() or not url:
                        raise ValueError("需要 title 和有效的 HTTPS 来源 url")
                    sections = _sections(item)
                    key = item.get("id", url)
                    if not isinstance(key, str) or not key.strip() or key in seen:
                        raise ValueError("来源 id 必须非空且在本次导入中唯一")
                except ValueError as error:
                    raise ValueError(f"知识库第 {number} 行无效：{error}") from error
                seen.add(key)
                rows.append((key, title.strip(), url, sections))
        return rows

    def search(self, query: str, *, limit: int = 4, lexical_query: str | None = None,
               trace: bool = False) -> KnowledgeResult:
        if limit < 1:
            raise ValueError("The evidence result limit must be positive.")
        start = perf_counter()
        tokens = list(dict.fromkeys(_tokens(lexical_query or query)))[:64]
        if not tokens:
            return KnowledgeResult((), "bm25")
        uri = self.path.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as database:
            setting = database.execute("SELECT value FROM kb_settings WHERE name = 'embedding_model'").fetchone()
            model = setting[0] if setting else ""
            expression = " OR ".join(f'"{token}"' for token in tokens)
            candidates = max(20, limit)
            lexical = [rowid for rowid, in database.execute("""
                SELECT rowid FROM kb_terms WHERE kb_terms MATCH ?
                ORDER BY bm25(kb_terms), rowid LIMIT ?
            """, (expression, candidates))]
            dense = []
            mode = "bm25"
            if model:
                try:
                    dense = self._dense(database, model, query, candidates)
                    mode = "hybrid"
                except ValueError:
                    mode = "bm25_fallback"
            ranks: dict[int, float] = {}
            for ranking in (lexical, dense):
                for rank, rowid in enumerate(ranking, 1):
                    ranks[rowid] = ranks.get(rowid, 0.0) + 1 / (60 + rank)
            fused = sorted(ranks, key=ranks.__getitem__, reverse=True)
            documents = {}
            if fused:
                columns = {column[1] for column in database.execute("PRAGMA table_info(kb_passages)")}
                section = "passage.section" if "section" in columns else "''"
                passage_key = "passage.passage_key" if "passage_key" in columns else "''"
                placeholders = ",".join("?" for _ in fused)
                rows = database.execute(f"""
                    SELECT passage.id, source.id, source.title, source.url, passage.text, {section}, {passage_key}
                    FROM kb_passages AS passage JOIN kb_sources AS source ON source.id = passage.source_id
                    WHERE passage.id IN ({placeholders})
                """, fused)
                documents = {
                    row: EvidenceDocument(LOCAL_KNOWLEDGE, title, url, body,
                                          passage_id=key or f"{source_id}#{row}", section=heading)
                    for row, source_id, title, url, body, heading, key in rows
                }
        rerank_status = "disabled" if self.reranker is None else "empty"
        reranked: list[int] = []
        relevance: dict[str, float] = {}
        if self.reranker is not None and fused:
            pool = fused[:max(12, limit)]
            try:
                scores = self.reranker.score(query, [documents[item].search_text for item in pool])
                if len(scores) != len(pool) or not all(math.isfinite(score) for score in scores):
                    raise ValueError("Invalid reranker scores.")
                relevance = {documents[item].passage_id: score for item, score in zip(pool, scores)}
                reranked = [item for item, _ in sorted(zip(pool, scores), key=lambda pair: -pair[1])]
                rerank_status = "applied"
            except (ValueError, OSError):
                rerank_status = "fallback"

        results = []
        per_source: dict[str, int] = {}
        for rowid in (reranked + fused[len(reranked):] if reranked else fused):
            document = documents[rowid]
            if per_source.get(document.url, 0) < 2:
                results.append(document)
                per_source[document.url] = per_source.get(document.url, 0) + 1
            if len(results) == limit:
                break
        details = None
        if trace:
            ids = lambda rows: tuple(documents[row].passage_id for row in rows)
            details = RetrievalTrace(model, ids(lexical), ids(dense), ids(fused), ids(reranked), relevance,
                                     tuple(doc.passage_id for doc in results), rerank_status,
                                     round((perf_counter() - start) * 1000, 2))
        return KnowledgeResult(tuple(results), mode, details, relevance or None)

    def _dense(self, database: sqlite3.Connection, model: str, query: str, limit: int) -> list[int]:
        if model.split(":", 1)[0] == "qwen3-embedding":
            query = "Instruct: Retrieve health reference passages that answer the user's query.\nQuery: " + query
        query_vector, = self.embeddings.embed(model, [query])
        length = len(query_vector)
        scored = []
        for rowid, blob in database.execute("SELECT id, embedding FROM kb_passages WHERE embedding IS NOT NULL"):
            if len(blob) != 4 * length:
                raise ValueError("Embedding index and query have different dimensions.")
            vector = struct.unpack(f"<{length}f", blob)
            score = sum(left * right for left, right in zip(query_vector, vector))
            scored.append((score, rowid))
        return [rowid for _, rowid in sorted(scored, reverse=True)[:limit]]
