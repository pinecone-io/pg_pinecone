-- 02-filtered-search.sql: which WHERE clauses are pushed into the search and which are filtered after. Needs: CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone (superuser).
-- Run: psql -v ON_ERROR_STOP=1 -f examples/02-filtered-search.sql
\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
DROP TABLE IF EXISTS docs CASCADE;

CREATE TABLE docs (id bigint PRIMARY KEY, tenant_id int NOT NULL, category text NOT NULL, embedding vector(4));
SELECT setseed(0.5);
INSERT INTO docs
SELECT i, i % 10, (ARRAY['faq','guide','blog'])[1 + i % 3],
       ('[' || random() || ',' || random() || ',' || random() || ',' || random() || ']')::vector
FROM generate_series(1, 2000) i;

-- One filter column. Allowed types: smallint, integer, bigint, text, varchar.
SELECT pinecone.create_index('docs', 'embedding', filter_column => 'tenant_id');
SET enable_seqscan = off;

-- Pushed into the search (shows as Index Cond): equality on the filter column,
-- with a constant or a $1 parameter.
EXPLAIN (COSTS OFF)
SELECT id FROM docs WHERE tenant_id = 7 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
SELECT id FROM docs WHERE tenant_id = 7 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- Not pushed, applied to each batch of candidates (shows as Filter).
EXPLAIN (COSTS OFF)
SELECT id FROM docs WHERE tenant_id IN (1, 2) ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
EXPLAIN (COSTS OFF)
SELECT id FROM docs WHERE tenant_id > 5 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
EXPLAIN (COSTS OFF)
SELECT id FROM docs WHERE category = 'faq' ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
EXPLAIN (COSTS OFF)
SELECT id FROM docs WHERE tenant_id = 7 OR tenant_id = 8 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- The common shape: key pushed, residual filtered.
EXPLAIN (COSTS OFF)
SELECT id FROM docs WHERE tenant_id = 7 AND category = 'faq' ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
SELECT id FROM docs WHERE tenant_id = 7 AND category = 'faq' ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- NULL or contradictory keys: no rows, no scan.
SELECT id FROM docs WHERE tenant_id = NULL ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
SELECT id FROM docs WHERE tenant_id = 1 AND tenant_id = 2 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- What the last scan did. flat = exact scan (below 10,000 rows; 'h'/'l' appear past that).
-- Run after a filtered query, so this is the tenant_id = 1 AND tenant_id = 2 case or the one before it.
SELECT id FROM docs WHERE tenant_id = 7 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
SELECT pinecone.last_scan_mode();
-- Columns: batches, rescored, capped, deepened, lists_probed, scanned, admitted, blocks_skipped.
SELECT * FROM pinecone.last_scan_stats();

-- Above 10k rows a selective residual can return fewer than LIMIT rows with
-- SET pinecone.iterative_scan = off; the default 'auto' keeps going (docs/reference.md, "Iterative scan").
-- Flat scans return every qualifying row.

DROP TABLE docs;
