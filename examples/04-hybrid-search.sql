-- 04-hybrid-search.sql: lexical + vector search fused by RRF. Needs: CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone (superuser).
-- Run: psql -v ON_ERROR_STOP=1 -f examples/04-hybrid-search.sql   (add -v PINECONE_API_KEY=pcsk_... to run the remote part)
\set ON_ERROR_STOP on
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_pinecone;
DROP TABLE IF EXISTS articles CASCADE;

CREATE TABLE articles (id bigint PRIMARY KEY, title text NOT NULL, body text NOT NULL, embedding vector(4));
INSERT INTO articles VALUES
  (1, 'Postgres basics',     'Postgres is a relational database with strong SQL support.',          '[0.9,0.1,0.0,0.1]'),
  (2, 'Vector search',       'Vector search finds nearest neighbours of an embedding in Postgres.', '[0.1,0.9,0.1,0.0]'),
  (3, 'Hybrid search',       'Hybrid search fuses vector search with postgres full text search.',   '[0.2,0.8,0.2,0.1]'),
  (4, 'Pinecone serverless', 'Pinecone serverless stores vectors and scales to zero.',              '[0.0,0.2,0.9,0.1]'),
  (5, 'Indexing',            'An index trades build time for faster queries.',                      '[0.3,0.3,0.3,0.3]'),
  (6, 'Backups',             'Take base backups and archive the WAL for point in time recovery.',   '[0.8,0.0,0.1,0.3]'),
  (7, 'Embeddings',          'An embedding model turns text into a vector of numbers.',             '[0.1,0.7,0.1,0.4]'),
  (8, 'Replication',         'Streaming replication keeps a standby in sync with the primary.',     '[0.7,0.1,0.0,0.5]');

SELECT pinecone.create_index('articles', 'embedding');
-- Speeds up the local (Postgres full-text) engine.
CREATE INDEX ON articles USING gin (to_tsvector('english', coalesce(body, '')));

-- Lexical, no key: Postgres full-text search, websearch syntax, ranked by ts_rank_cd (not BM25).
-- The id comes back as text.
SELECT a.id, a.title, s.score, s.rank
FROM pinecone.search_docs('articles', 'postgres "vector search"', engine => 'local', field => 'body', k => 5) s
JOIN articles a ON a.id = s.id::bigint
ORDER BY s.rank;

-- Snippet with the matched terms marked.
SELECT a.id, pinecone.headline('articles', 'body', a.body, 'postgres vector', 'StartSel=<b>, StopSel=</b>') AS snippet
FROM pinecone.search_docs('articles', 'postgres vector', engine => 'local', field => 'body', k => 3) s
JOIN articles a ON a.id = s.id::bigint
ORDER BY s.rank;

-- Vector leg.
SELECT id, title FROM articles ORDER BY embedding <=> '[0.2,0.8,0.1,0.1]' LIMIT 5;

-- Two rankings, fused (reciprocal rank fusion, k = 60).
WITH lexical AS (
  SELECT s.id::bigint AS id, s.rank
  FROM pinecone.search_docs('articles', 'postgres vector search', engine => 'local', field => 'body', k => 10) s
), semantic AS (
  SELECT id, row_number() OVER (ORDER BY embedding <=> '[0.2,0.8,0.1,0.1]') AS rank
  FROM articles ORDER BY embedding <=> '[0.2,0.8,0.1,0.1]' LIMIT 10
)
SELECT a.id, a.title,
       coalesce(1.0 / (60 + l.rank), 0) + coalesce(1.0 / (60 + v.rank), 0) AS rrf
FROM lexical l FULL JOIN semantic v USING (id)
JOIN articles a USING (id)
ORDER BY rrf DESC, a.id
LIMIT 5;

-- The rest needs a Pinecone API key and shared_preload_libraries = 'pg_pinecone' (the worker).
-- Run with: psql -v PINECONE_API_KEY=pcsk_... -f examples/04-hybrid-search.sql
\if :{?PINECONE_API_KEY}
SELECT pinecone.set_api_key(:'PINECONE_API_KEY');
SELECT pinecone.track_docs('articles', text_columns => '{"title": {"language": "en"}, "body": {}}', vector_column => 'embedding');
SELECT pinecone.flush_docs('articles');
-- Remote lexical search.
SELECT * FROM pinecone.search_docs('articles', 'postgres vector search', k => 5);
-- Hybrid in one request: text plus a query vector.
SELECT * FROM pinecone.search_docs('articles', 'postgres vector search', field => 'body',
                                   vector => '[0.2,0.8,0.1,0.1]'::vector::real[], k => 5);
SELECT pinecone.untrack_docs('articles', drop_index => true);
\else
\echo 'PINECONE_API_KEY not set: skipping the remote steps'
\endif

DROP TABLE articles;
