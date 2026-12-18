---
name: pg-pinecone
description: Use pg_pinecone, Pinecone's Postgres extension, to run vector, filtered, full-text and hybrid search in PostgreSQL on a pgvector column with the native, pgvector or remote engine. Use whenever the user mentions pg_pinecone, pgvector or vector/semantic search in Postgres, calls a pinecone.* SQL function, or hits an error from pg_pinecone. Not for the Pinecone SaaS SDKs on their own.
---

# pg_pinecone for agents

pg_pinecone backs one pgvector `vector(n)` column with one of three engines. Queries never change
across engines: `ORDER BY embedding <=> $1 LIMIT k` is served by whichever engine backs the column.
Everything lives in schema `pinecone`. Full detail: the SQL reference at
https://github.com/pinecone-io/pg_pinecone/blob/main/docs/reference.md (installed as a plugin, the
same file is `${CLAUDE_PLUGIN_ROOT}/docs/reference.md`; the runbook is `docs/runbook.md` next to it).

## When something fails: doctor() first

```sql
SELECT check_name, status, detail, hint FROM pinecone.doctor() WHERE status <> 'ok';
```

One row per check (`version`, `shared_preload_libraries`, `pgvector`, `credentials`, `control_plane_url`,
`reachability`, `outbox`, `failed_partitions`, `worker`), each `ok`/`warn`/`fail` with the fix in `hint`.
`pinecone.doctor(remote => false)` makes no network request. Then `SELECT table_name, mode,
queue_state, last_error FROM pinecone.status();` for per-table queue state (`idle`, `active`, `backoff`,
`parked`, `NO WORKER`). Only after that read the error table in docs/reference.md ("Errors").

## Which engine

| Engine | Pick it when | Needs |
|---|---|---|
| `native` (default) | Filtered or unfiltered search inside Postgres, a small on-disk index, no network. Pushes one equality filter column into the scan. | nothing |
| `pgvector` | The table already has an HNSW index and queries do not filter. | pgvector |
| `remote` | The table has outgrown one Postgres server; search runs on a Pinecone serverless index, rows stay in Postgres. | stored API key, `shared_preload_libraries = 'pg_pinecone'`, restart |

Full-text / hybrid search over text columns is a separate lane: `pinecone.track_docs` + `pinecone.search_docs`
(remote, BM25 on a Pinecone document index; `engine => 'local'` uses Postgres FTS with no key).

## Install

Requirements: PostgreSQL 17, 18 or 19, superuser, pgvector installed on the server.

- Docker (pgvector image plus pg_pinecone; `pg17`, `pg18`, `pg19`, `latest` = pg18):
  `docker run -d -e POSTGRES_PASSWORD=secret pineconeteam/pg_pinecone:pg17 -c shared_preload_libraries=pg_pinecone`
  (the `-c` flag goes after the image name; it is only needed for `remote` and `track_docs`).
- Prebuilt release: from https://github.com/pinecone-io/pg_pinecone/releases, unpack
  `pg_pinecone-<version>-pg<17|18|19>-<platform>.tar.gz`, copy the archive's `lib/pg_pinecone.so` into `$(pg_config --pkglibdir)/`
  and every `extension/pg_pinecone*` file (both nested under its install prefix) into `$(pg_config --sharedir)/extension/`.
  Linux x86_64 builds need an x86-64-v3 CPU.
- PGXN: `pgxn install pg_pinecone` with Rust 1.99.1 or later, ICU headers (`libicu-dev`) and `cargo install cargo-pgrx --version 0.20.1 --locked` on the box.
- Postgres.app (macOS, PG 18): the `.pkg` from the releases page, then stop/start the server.
- Railway and Render templates come with the extensions already created.

Then, in each database:

```sql
CREATE EXTENSION vector;        -- first: pg_pinecone builds on the vector type
CREATE EXTENSION pg_pinecone;
```

## The first five calls

```sql
-- 1. health, no network
SELECT * FROM pinecone.doctor(remote => false);

-- 2. a table with a pgvector column whose dimension matches the embedding model
CREATE TABLE items (id bigint PRIMARY KEY, body text, embedding vector(3));
INSERT INTO items VALUES (1, 'a', '[1,2,3]'), (2, 'b', '[4,5,6]'), (3, 'c', '[7,8,9]');

-- 3. a native index (default engine, default metric 'cosine'; 'l2' and 'ip' are the others)
SELECT pinecone.create_index('items', 'embedding');          -- creates items_embedding_pinecone_idx

-- 4. search with the pgvector operator of the metric: <=> cosine, <-> l2, <#> inner product
SELECT id, body FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;

-- 5. confirm the index is used (on a toy table the planner may prefer a seqscan: SET enable_seqscan = off for the check only)
EXPLAIN (COSTS OFF) SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;
-- expect: Index Scan using items_embedding_pinecone_idx
```

Embeddings from Pinecone Inference (needs a key; `pinecone.embed` returns `real[]`, cast it):

```sql
SELECT pinecone.set_api_key('<PINECONE_API_KEY>');
-- multilingual-e5-large is 1024-d, so the column must be vector(1024)
SELECT id, body FROM items
ORDER BY embedding <=> (SELECT pinecone.embed('what should I order?')::vector) LIMIT 5;
-- bulk: pinecone.embed_batch(text[]) returns (ordinal, embedding); its input_type defaults to 'passage'
```

Going remote, and back:

```sql
SELECT pinecone.set_api_key('<PINECONE_API_KEY>');   -- stored key; SET pinecone.api_key is session-only and not enough
SELECT pinecone.set_engine('items', 'remote');       -- serverless index in pinecone.am_cloud/am_region (aws, us-east-1)
SELECT table_name, mode, queue_state, last_error FROM pinecone.status();  -- the worker backfills; wait for idle
SELECT pinecone.flush('items');                      -- true once queued writes were delivered
SELECT pinecone.set_engine('items', 'native');       -- reversible (rebuilds locally, a blocking REINDEX)
```

Filtered search: give the index its one equality key.

```sql
SELECT pinecone.create_index('items', 'embedding', filter_column => 'tenant_id');
SELECT id FROM items WHERE tenant_id = 42 ORDER BY embedding <=> $1 LIMIT 10;
```

Full-text / hybrid (remote lane, needs the stored key and the preloaded worker):

```sql
SELECT pinecone.track_docs('articles', text_columns => '["title", "body"]', metadata_columns => ARRAY['author']);
SELECT pinecone.flush_docs('articles');              -- delivered; searchable about a minute later
SELECT a.id, a.title, s.score
FROM pinecone.search_docs('articles', 'postgres vector search', k => 10) s
JOIN articles a ON a.id = s.id::bigint ORDER BY s.rank;   -- search_docs returns (id, score, rank): join back
```

## Common mistakes

1. **`remote` or `track_docs` without `shared_preload_libraries`.** The background worker that drains
   writes and backfills only starts when `pg_pinecone` is preloaded; otherwise `status()` shows
   `queue_state = 'NO WORKER'` and `promote`/`create_index(.., engine => 'remote')`/`track_docs` warn.
   Fix: `shared_preload_libraries = 'pg_pinecone'` in postgresql.conf (Docker: the `-c` flag above) and a
   **restart**; a reload is not enough. `doctor()` row `shared_preload_libraries` and `worker` say so.
2. **Upgrading: restart first, then `ALTER EXTENSION pg_pinecone UPDATE`.** Install the new files, restart
   Postgres, then run the update in every database. Between the two the worker idles (`SELECT * FROM
   pinecone.worker_version()` shows `idle = true`, `compiled` newer than `installed`) and `doctor()` warns on
   `version`. Updating before the restart fails with `could not find function "..._wrapper"`. Never
   overwrite the loaded `.so` in place (delete, then copy, or `install -m 755`).
3. **Expecting any `WHERE` to be filtered inside the search.** An index pushes exactly one equality column:
   `filter_column => 'col'` on `create_index` (native and remote). Every other predicate is applied after
   a batch comes back; on a native index the default `pinecone.iterative_scan = auto` keeps scanning (up to
   `pinecone.max_scan_tuples`, 20,000 rows); on a remote index `auto` runs `off` (re-queries up to
   `pinecone.am_max_topk`, then errors; set `relaxed_order` to end quietly at `max_scan_tuples`); under `off` a selective residual returns fewer than `LIMIT`
   rows. A pushed key at or below `pinecone.mode_l_threshold` (0.01) runs an exact filter-first scan (mode L),
   above it IVF probing (mode H). `SELECT pinecone.last_scan_mode()` / `pinecone.last_scan_stats()` after a
   query show what happened. For a tenant column, prefer `filter_column`; for a remote index with one
   namespace per tenant, `partition_column`.
4. **Dimension mismatch.** `vector(n)` must equal the model's output size and is fixed at `create_index`
   (a new model means a new column and index). Errors: pgvector's `expected N dimensions, not M` on
   INSERT, `pg_pinecone: different vector dimensions N and M` on a query, `pinecone.topk: query has N
   dimensions, but ... is tracked with dimension M`, `pinecone.search_docs: vector has N dimensions —
   index "..." expects M`. The native engine caps the dimension at what fits one page (an error names it);
   use `remote` above it.
5. **Session key where a stored key is required.** `SET pinecone.api_key` serves `embed`, `topk`, `search_docs`
   in that session only. `create_index(.., engine => 'remote')`, `set_engine(.., 'remote')`, `promote` and the
   worker need `pinecone.set_api_key('<key>')` (stored in `pinecone.secret`, `https://` URLs only):
   `engine 'remote' needs a stored API key` / `writers' sync triggers need pinecone.set_api_key(...)`.
6. **Reading right after writing on `remote` or `track_docs`.** Both are eventually consistent with no
   read-your-writes: `flush()` / `flush_docs()` wait for delivery, and Pinecone indexes up to about a minute
   later. `native` and `pgvector` have no delay.
7. **`pinecone.topk` on a `create_index` table.** `topk` is for tables registered with `pinecone.track` /
   `pinecone.promote` (the older tracked-table surface); an index-managed table says `is managed by the
   pg_pinecone index — DROP INDEX to detach`. Query it with `ORDER BY ... LIMIT` instead.
8. **A parked queue.** `queue_state = 'parked'` means repeated permanent failures (bad payload, auth):
   read `last_error`, fix the cause, then `SELECT pinecone.outbox_retry('items')` (documents: `unpark_docs`).

## Settings worth knowing (`SET pinecone.<name>`; full list in docs/reference.md "Configuration")

`api_key` (session only), `timeout_ms` (5000), `iterative_scan` (`auto`), `max_scan_tuples` (20000),
`mode_l_threshold` (0.01), `scan_fraction` and `rescore_multiplier` (0 = the index's calibrated values),
`am_cloud` / `am_region` (`aws` / `us-east-1`), `auto_maintain` (off; see `pinecone.index_drift(idx)` and
`pinecone.schedule_maintenance(idx)` for a native index that drifted). `worker_enabled`, `worker_naptime_ms`,
`databases` take effect only when preloaded and on `ALTER SYSTEM` + reload.

## Where to look next

- docs/reference.md: "Configuration" (every GUC), "Function x mode support", "`pinecone.doctor()`",
  "`pinecone.status()` columns", "Errors" (message, cause, fix), "Limits".
- docs/runbook.md: `NO WORKER`, parked queues, engine lifecycle, attaching an existing Pinecone index,
  partitioned tables, upgrading.
- Quickstart and engine guide: https://docs.pinecone.io/guides/pg-pinecone/overview
