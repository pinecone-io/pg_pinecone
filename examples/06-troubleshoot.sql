-- 06-troubleshoot.sql: diagnose an install and read errors. Needs: CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone (superuser).
-- Run: psql -v ON_ERROR_STOP=1 -f examples/06-troubleshoot.sql
\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
DROP TABLE IF EXISTS items CASCADE;

-- 1. doctor: one row per check; status is ok, warn or fail, hint is the fix.
-- remote => false makes no request (doctor() with the default true does one GET /indexes).
-- Rows: version, shared_preload_libraries (warn without preload: only the remote engine and
-- the worker need it), pgvector, credentials (warn: no API key), control_plane_url,
-- reachability (skipped here), outbox, failed_partitions, worker.
SELECT * FROM pinecone.doctor(remote => false);

CREATE TABLE items (id bigint PRIMARY KEY, body text NOT NULL DEFAULT 'hello', embedding vector(4));
SELECT setseed(0.5);
INSERT INTO items (id, embedding)
SELECT i, ('[' || random() || ',' || random() || ',' || random() || ',' || random() || ']')::vector
FROM generate_series(1, 200) i;

-- 2. status: one row per table the registry knows. Columns: table_name; mode (local, remote,
-- promoting, docs); backlog, oldest_enqueued, last_error, queue_state; the docs_* lane;
-- partition_column, partitions, failed_partitions.
-- A native-only table has no row. A pgvector-engine or remote table does.
SELECT pinecone.create_index('items', 'embedding', engine => 'pgvector');
SELECT table_name, mode FROM pinecone.status();
SELECT pinecone.set_engine('items', 'native');

-- 3. Native index health. calibration is NULL for a flat index (below 10,000 rows).
SELECT * FROM pinecone.index_format('items_embedding_pinecone_idx');
SELECT * FROM pinecone.index_calibration('items_embedding_pinecone_idx');
SELECT * FROM pinecone.index_drift('items_embedding_pinecone_idx');
SET enable_seqscan = off;
SELECT id FROM items ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
SELECT pinecone.last_scan_mode();
SELECT * FROM pinecone.last_scan_stats();

-- 4. Reading an error in SQL: SQLSTATE, message and HINT.
-- The local engine on an untracked table needs field => ; omitting it errors (22023).
DO $$
DECLARE state text; msg text; hint text;
BEGIN
  PERFORM * FROM pinecone.search_docs('items', 'anything', engine => 'local');
EXCEPTION WHEN OTHERS THEN
  GET STACKED DIAGNOSTICS state = RETURNED_SQLSTATE, msg = MESSAGE_TEXT, hint = PG_EXCEPTION_HINT;
  RAISE NOTICE 'SQLSTATE %: %', state, msg;
  RAISE NOTICE 'HINT: %', hint;
END $$;
-- SQLSTATEs an agent meets: 42704 untracked table on the remote engine, 0A000 not supported,
-- 22023 bad argument, 55000 wrong state or REINDEX, 2BP01 DDL guard, 58030 Pinecone
-- unreachable (HINT: engine => 'local'), 53400 quota.

DROP TABLE items;
