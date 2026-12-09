-- 05-partitioned.sql: one partition per tenant via partition_column. Needs: CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone (superuser).
-- Run: psql -v ON_ERROR_STOP=1 -f examples/05-partitioned.sql   (add -v PINECONE_API_KEY=pcsk_... to run the remote part)
\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
DROP TABLE IF EXISTS tenants_docs CASCADE;

CREATE TABLE tenants_docs (id bigint PRIMARY KEY, tenant_id int NOT NULL, embedding vector(4));
SELECT setseed(0.5);
INSERT INTO tenants_docs
SELECT i, i % 5, ('[' || random() || ',' || random() || ',' || random() || ',' || random() || ']')::vector
FROM generate_series(1, 1000) i;

-- Column types: smallint, integer, bigint, text, varchar; NOT NULL.
-- On the native engine the column is simply the filter key (a NOTICE says so).
SELECT pinecone.create_index('tenants_docs', 'embedding', partition_column => 'tenant_id');

SET enable_seqscan = off;
EXPLAIN (COSTS OFF)
SELECT id FROM tenants_docs WHERE tenant_id = 3 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;
SELECT id FROM tenants_docs WHERE tenant_id = 3 ORDER BY embedding <=> '[0.1,0.2,0.3,0.4]' LIMIT 5;

-- On remote every value gets its own namespace, public.tenants_docs:<value>, and a query
-- without tenant_id = <value> is refused (SQLSTATE 0A000).
-- pinecone.delete_partition('tenants_docs', 3) offboards one tenant.

-- The rest needs a Pinecone API key and shared_preload_libraries = 'pg_pinecone' (the worker).
-- Run with: psql -v PINECONE_API_KEY=pcsk_... -f examples/05-partitioned.sql
\if :{?PINECONE_API_KEY}
SELECT pinecone.set_api_key(:'PINECONE_API_KEY');
SELECT pinecone.set_engine('tenants_docs', 'remote', partition_column => 'tenant_id');
SELECT * FROM pinecone.partitions_of('tenants_docs');
SELECT * FROM pinecone.failed_partitions('tenants_docs');
SELECT partition_column, partitions, failed_partitions FROM pinecone.status();
-- Demote is a no-op while promoting; once mode = 'remote': SELECT pinecone.set_engine('tenants_docs', 'native');
\else
\echo 'PINECONE_API_KEY not set: skipping the remote steps'
\endif

DROP TABLE tenants_docs;
