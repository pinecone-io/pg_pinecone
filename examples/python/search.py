#!/usr/bin/env python3
"""Vector and hybrid search over pg_pinecone with psycopg 3.

Usage: search.py init | search <text> | hybrid <text>   (DATABASE_URL selects the database)
"""
import math
import os
import re
import sys

import psycopg

DIM = 64
URL = os.environ.get("DATABASE_URL", "postgresql://localhost/postgres")

DOCS = [
    ("Postgres basics", "Postgres is a relational database with strong SQL support."),
    ("Vector search", "Vector search finds the nearest neighbours of an embedding."),
    ("Hybrid search", "Hybrid search fuses vector search with postgres full text search."),
    ("Pinecone serverless", "Pinecone serverless stores vectors and scales to zero."),
    ("Indexing", "An index trades build time for faster queries."),
    ("Backups", "Take base backups and archive the WAL for point in time recovery."),
    ("Embeddings", "An embedding model turns text into a vector of numbers."),
    ("Replication", "Streaming replication keeps a standby in sync with the primary."),
]


def embed(text: str) -> str:
    """Hashing-trick embedding as a pgvector literal.

    Swap for pinecone.embed() or your model; vectors stay in the vector(64) column.
    """
    vec = [0.0] * DIM
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        h = 0x811C9DC5  # FNV-1a, 32 bit
        for b in word.encode():
            h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
        vec[h % DIM] += -1.0 if h >> 31 else 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return "[" + ",".join(f"{x / norm:.6f}" for x in vec) + "]"


def init(conn: psycopg.Connection) -> None:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute("CREATE EXTENSION IF NOT EXISTS pg_pinecone")
    conn.execute("DROP TABLE IF EXISTS rag_docs")
    conn.execute(
        "CREATE TABLE rag_docs (id bigint PRIMARY KEY, title text, body text, embedding vector(64))"
    )
    for i, (title, body) in enumerate(DOCS, start=1):
        conn.execute(
            "INSERT INTO rag_docs VALUES (%s, %s, %s, %s::vector)",
            (i, title, body, embed(title + " " + body)),
        )
    conn.execute("SELECT pinecone.create_index('rag_docs', 'embedding')")
    print(f"created rag_docs with {len(DOCS)} rows and a native index")


def search(conn: psycopg.Connection, text: str) -> None:
    q = embed(text)
    rows = conn.execute(
        "SELECT id, title, embedding <=> %s::vector AS distance FROM rag_docs"
        " ORDER BY embedding <=> %s::vector LIMIT 5",
        (q, q),
    ).fetchall()
    for id_, title, distance in rows:
        print(f"{id_}\t{distance:.4f}\t{title}")


def hybrid(conn: psycopg.Connection, text: str) -> None:
    q = embed(text)
    # Reciprocal rank fusion (k = 60) of Postgres full-text and vector rankings.
    rows = conn.execute(
        """
        WITH lexical AS (
          SELECT s.id::bigint AS id, s.rank
          FROM pinecone.search_docs('rag_docs', %s, engine => 'local', field => 'body', k => 10) s
        ), semantic AS (
          SELECT id, row_number() OVER (ORDER BY embedding <=> %s::vector) AS rank
          FROM rag_docs ORDER BY embedding <=> %s::vector LIMIT 10
        )
        SELECT d.id, d.title,
               coalesce(1.0 / (60 + l.rank), 0) + coalesce(1.0 / (60 + v.rank), 0) AS rrf
        FROM lexical l FULL JOIN semantic v USING (id)
        JOIN rag_docs d USING (id)
        ORDER BY rrf DESC, d.id LIMIT 5
        """,
        (text, q, q),
    ).fetchall()
    for id_, title, rrf in rows:
        print(f"{id_}\t{float(rrf):.4f}\t{title}")


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] not in ("init", "search", "hybrid") or (args[0] != "init" and len(args) < 2):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    try:
        with psycopg.connect(URL, autocommit=True) as conn:
            if args[0] == "init":
                init(conn)
            elif args[0] == "search":
                search(conn, " ".join(args[1:]))
            else:
                hybrid(conn, " ".join(args[1:]))
    except psycopg.Error as e:
        print(f"SQLSTATE {e.sqlstate}: {e.diag.message_primary}", file=sys.stderr)
        if e.diag.message_hint:
            print(f"HINT: {e.diag.message_hint}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
