"""Document and vector storage.

MemoryStore keeps everything in process (tests, evals).
FileStore is MemoryStore saved to a JSON file (the default for local runs).
PgStore uses Postgres with the pgvector extension.
Both return cosine similarity as `score` (higher is closer).
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

KINDS = ("resume", "job")


@dataclass
class Document:
    id: str
    kind: str
    name: str
    text: str
    meta: dict = field(default_factory=dict)

    def summary(self) -> dict:
        data = asdict(self)
        data.pop("text")
        data["chars"] = len(self.text)
        return data


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    doc_name: str
    ord: int
    text: str
    score: float

    def as_dict(self) -> dict:
        return asdict(self)


class Store(Protocol):
    name: str

    def add_document(self, kind: str, name: str, text: str, meta: dict,
                     chunks: list[str], embeddings: list[list[float]]) -> Document: ...
    def get_document(self, doc_id: str) -> Document | None: ...
    def list_documents(self, kind: str | None = None) -> list[Document]: ...
    def update_meta(self, doc_id: str, meta: dict) -> None: ...
    def delete_document(self, doc_id: str) -> bool: ...
    def search(self, embedding: list[float], k: int, doc_id: str | None = None,
               kind: str | None = None) -> list[Hit]: ...
    def count_chunks(self) -> int: ...


def _check(kind: str, chunks: list[str], embeddings: list[list[float]]) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings differ in length")


class MemoryStore:
    name = "memory"

    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._chunks: list[tuple[str, str, int, str, np.ndarray]] = []  # id, doc_id, ord, text, vec

    def add_document(self, kind, name, text, meta, chunks, embeddings) -> Document:
        _check(kind, chunks, embeddings)
        doc = Document(id=uuid.uuid4().hex[:12], kind=kind, name=name, text=text, meta=dict(meta))
        self._docs[doc.id] = doc
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            self._chunks.append((f"{doc.id}:{i}", doc.id, i, chunk, np.asarray(emb, dtype=np.float32)))
        return doc

    def get_document(self, doc_id):
        return self._docs.get(doc_id)

    def list_documents(self, kind=None):
        return [d for d in self._docs.values() if kind is None or d.kind == kind]

    def update_meta(self, doc_id, meta):
        self._docs[doc_id].meta = dict(meta)

    def delete_document(self, doc_id):
        if doc_id not in self._docs:
            return False
        del self._docs[doc_id]
        self._chunks = [c for c in self._chunks if c[1] != doc_id]
        return True

    def search(self, embedding, k, doc_id=None, kind=None):
        query = np.asarray(embedding, dtype=np.float32)
        qn = float(np.linalg.norm(query)) or 1.0
        hits: list[Hit] = []
        for chunk_id, d_id, ord_, text, vec in self._chunks:
            doc = self._docs[d_id]
            if doc_id is not None and d_id != doc_id:
                continue
            if kind is not None and doc.kind != kind:
                continue
            vn = float(np.linalg.norm(vec)) or 1.0
            score = float(np.dot(query, vec) / (qn * vn))
            hits.append(Hit(chunk_id, d_id, doc.name, ord_, text, round(score, 4)))
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:k]

    def count_chunks(self):
        return len(self._chunks)


class PgStore:
    name = "pgvector"

    def __init__(self, database_url: str, dim: int):
        import psycopg
        from pgvector.psycopg import register_vector

        self._psycopg = psycopg
        self._register = register_vector
        self._url = database_url
        self._dim = dim
        with psycopg.connect(self._url, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                """CREATE TABLE IF NOT EXISTS documents (
                       id TEXT PRIMARY KEY,
                       kind TEXT NOT NULL,
                       name TEXT NOT NULL,
                       body TEXT NOT NULL,
                       meta JSONB NOT NULL DEFAULT '{}',
                       created_at TIMESTAMPTZ NOT NULL DEFAULT now())"""
            )
            conn.execute(
                f"""CREATE TABLE IF NOT EXISTS chunks (
                       id TEXT PRIMARY KEY,
                       doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                       ord INT NOT NULL,
                       body TEXT NOT NULL,
                       embedding vector({int(dim)}) NOT NULL)"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id)")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks "
                "USING hnsw (embedding vector_cosine_ops)"
            )
            row = conn.execute(
                "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass "
                "AND attname = 'embedding'"
            ).fetchone()
            if row and row[0] not in (-1, dim):
                raise RuntimeError(
                    f"The chunks table stores {row[0]}-dimension vectors but EMBED_DIM is {dim}. "
                    "Drop the tables or set EMBED_DIM back."
                )

    def _conn(self):
        conn = self._psycopg.connect(self._url)
        self._register(conn)
        return conn

    def add_document(self, kind, name, text, meta, chunks, embeddings) -> Document:
        _check(kind, chunks, embeddings)
        doc = Document(id=uuid.uuid4().hex[:12], kind=kind, name=name, text=text, meta=dict(meta))
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO documents (id, kind, name, body, meta) VALUES (%s, %s, %s, %s, %s)",
                (doc.id, kind, name, text, json.dumps(doc.meta)),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (id, doc_id, ord, body, embedding) VALUES (%s, %s, %s, %s, %s)",
                    [
                        (f"{doc.id}:{i}", doc.id, i, chunk, np.asarray(emb, dtype=np.float32))
                        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
                    ],
                )
        return doc

    @staticmethod
    def _doc(row) -> Document:
        return Document(id=row[0], kind=row[1], name=row[2], text=row[3], meta=row[4] or {})

    def get_document(self, doc_id):
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, kind, name, body, meta FROM documents WHERE id = %s", (doc_id,)
            ).fetchone()
        return self._doc(row) if row else None

    def list_documents(self, kind=None):
        sql = "SELECT id, kind, name, body, meta FROM documents"
        params: tuple = ()
        if kind is not None:
            sql += " WHERE kind = %s"
            params = (kind,)
        with self._conn() as conn:
            rows = conn.execute(sql + " ORDER BY created_at, id", params).fetchall()
        return [self._doc(r) for r in rows]

    def update_meta(self, doc_id, meta):
        with self._conn() as conn:
            conn.execute("UPDATE documents SET meta = %s WHERE id = %s", (json.dumps(meta), doc_id))

    def delete_document(self, doc_id):
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
            return cur.rowcount > 0

    def search(self, embedding, k, doc_id=None, kind=None):
        vec = np.asarray(embedding, dtype=np.float32)
        where, params = [], [vec]
        if doc_id is not None:
            where.append("c.doc_id = %s")
            params.append(doc_id)
        if kind is not None:
            where.append("d.kind = %s")
            params.append(kind)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        params += [vec, k]
        with self._conn() as conn:
            rows = conn.execute(
                f"""SELECT c.id, c.doc_id, d.name, c.ord, c.body, 1 - (c.embedding <=> %s) AS score
                    FROM chunks c JOIN documents d ON d.id = c.doc_id
                    {clause}
                    ORDER BY c.embedding <=> %s, c.id
                    LIMIT %s""",
                params,
            ).fetchall()
        return [Hit(r[0], r[1], r[2], r[3], r[4], round(float(r[5]), 4)) for r in rows]

    def count_chunks(self):
        with self._conn() as conn:
            return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]


class FileStore(MemoryStore):
    """MemoryStore that saves to one JSON file, so uploads survive a restart.

    `signature` records which embedding model made the vectors. Vectors from a
    different model or size cannot be compared, so a file with another
    signature is set aside (renamed to .bak) and the store starts empty.
    """

    name = "file"

    def __init__(self, path: str, signature: str):
        super().__init__()
        self._path = Path(path)
        self._signature = signature
        self.set_aside: str | None = None
        if self._path.exists():
            try:
                data = json.loads(self._path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            if data.get("signature") == signature:
                for d in data.get("documents", []):
                    self._docs[d["id"]] = Document(**d)
                for c in data.get("chunks", []):
                    if c["doc_id"] in self._docs:
                        self._chunks.append(
                            (c["id"], c["doc_id"], c["ord"], c["text"], np.asarray(c["embedding"], dtype=np.float32))
                        )
            else:
                backup = self._path.with_suffix(".bak")
                self._path.replace(backup)
                self.set_aside = str(backup)

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "signature": self._signature,
            "documents": [asdict(d) for d in self._docs.values()],
            "chunks": [
                {"id": cid, "doc_id": did, "ord": o, "text": t, "embedding": [round(float(v), 6) for v in vec]}
                for cid, did, o, t, vec in self._chunks
            ],
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self._path)  # atomic: a crash never leaves a half-written file

    def add_document(self, kind, name, text, meta, chunks, embeddings) -> Document:
        doc = super().add_document(kind, name, text, meta, chunks, embeddings)
        self._save()
        return doc

    def update_meta(self, doc_id, meta):
        super().update_meta(doc_id, meta)
        self._save()

    def delete_document(self, doc_id):
        deleted = super().delete_document(doc_id)
        if deleted:
            self._save()
        return deleted


def build_store(database_url: str, dim: int, store_path: str = "", signature: str = "") -> Store:
    if database_url:
        return PgStore(database_url, dim)
    if store_path:
        return FileStore(store_path, signature)
    return MemoryStore()
