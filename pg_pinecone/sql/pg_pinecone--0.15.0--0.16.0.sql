-- 0.15.0 -> 0.16.0: halfvec_cosine_ops, halfvec_l2_ops and halfvec_ip_ops for USING pinecone.
-- The function adds only missing operator classes, and none without pgvector (0.7.0 or later for halfvec).
SELECT pinecone._install_opclasses() WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_extension WHERE extname = 'vector');

-- pinecone.drain: deliver the outbox from a session, for servers without the preloaded worker.
CREATE FUNCTION pinecone."drain"(
	"tbl" regclass,
	"max_steps" INT DEFAULT 10
) RETURNS bigint
STRICT
LANGUAGE c
AS 'MODULE_PATHNAME', 'drain_wrapper';
COMMENT ON FUNCTION pinecone.drain(regclass, integer) IS 'Delivers the queued writes of a promoted table from this session, as the worker would, for up to max_steps batches; returns how many it delivered. For a server without the preloaded worker, e.g. from pg_cron. Example: SELECT pinecone.drain(''items'')';
