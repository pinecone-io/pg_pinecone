-- 03-switch-engine.sql: move one table between engines; the query never changes. Needs: CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone (superuser).
-- Run: psql -v ON_ERROR_STOP=1 -f examples/03-switch-engine.sql   (add -v PINECONE_API_KEY=pcsk_... to run the remote part)
\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
DROP TABLE IF EXISTS items CASCADE;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(4));
SELECT setseed(0.5);
INSERT INTO items
SELECT i, ('[' || random() || ',' || random() || ',' || random() || ',' || random() || ']')::vector
FROM generate_series(1, 500) i;

-- The same query runs after every switch:
--   SELECT id FROM items ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- 1. pgvector engine: an HNSW index (\d items shows USING hnsw).
SELECT pinecone.create_index('items', 'embedding', engine => 'pgvector');
-- One registry row for the pgvector engine.
SELECT table_name, mode FROM pinecone.status();
SELECT id FROM items ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- 2. pgvector -> native: one transaction builds native, drops hnsw, keeps the index name.
SELECT pinecone.set_engine('items', 'native');
-- A native index has no registry row, so status() is empty.
SELECT table_name, mode FROM pinecone.status();
SELECT id FROM items ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- 3. native -> pgvector is refused. Shown without aborting the script.
DO $$ BEGIN
  PERFORM pinecone.set_engine('items', 'pgvector');
EXCEPTION WHEN OTHERS THEN
  RAISE NOTICE 'SQLSTATE %: %', SQLSTATE, SQLERRM;
END $$;

-- 4. The way round: drop the native index and create a pgvector one.
DROP INDEX items_embedding_pinecone_idx;
SELECT pinecone.create_index('items', 'embedding', engine => 'pgvector');
SELECT pinecone.set_engine('items', 'native');
SELECT id FROM items ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- 5. Remote (Pinecone serverless).
-- The rest needs a Pinecone API key and shared_preload_libraries = 'pg_pinecone' (the worker).
-- Run with: psql -v PINECONE_API_KEY=pcsk_... -f examples/03-switch-engine.sql
\if :{?PINECONE_API_KEY}
SELECT pinecone.set_api_key(:'PINECONE_API_KEY');
-- Queues a backfill; scans stay native until the worker flips the table.
SELECT pinecone.set_engine('items', 'remote');
-- Re-run until mode = 'remote'.
SELECT table_name, mode, backlog, queue_state FROM pinecone.status();
SELECT id FROM items ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
-- Demote (queues a REINDEX back to native); a no-op while promoting, so wait for mode = 'remote':
-- SELECT pinecone.set_engine('items', 'native');
\else
\echo 'PINECONE_API_KEY not set: skipping the remote steps'
\endif

DROP TABLE items;
