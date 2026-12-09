-- 01-quickstart.sql: build a native index and run a kNN query. Needs: CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone (superuser).
-- Run: psql -v ON_ERROR_STOP=1 -f examples/01-quickstart.sql
\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
DROP TABLE IF EXISTS items CASCADE;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO items VALUES
  (1, '[1,2,3]'), (2, '[1,2,4]'), (3, '[4,5,6]'), (4, '[-1,0,2]'), (5, '[7,1,0]');

-- Defaults: engine 'native', metric 'cosine'. The index is named items_embedding_pinecone_idx.
SELECT pinecone.create_index('items', 'embedding');

-- The operator pairs with the metric: cosine <=>, l2 <-> (metric => 'l2'), ip <#> (metric => 'ip').
-- Tiny tables would otherwise seqscan; this makes the index serve the queries.
SET enable_seqscan = off;
SELECT id, embedding <=> '[1,2,4]' AS distance
FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;

EXPLAIN (COSTS OFF)
SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;

-- Below 10,000 rows the index is flat (exact scan), so results are deterministic.
SELECT pinecone.last_scan_mode();

DROP TABLE items;
