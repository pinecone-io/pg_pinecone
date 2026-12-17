-- 0.15.0 -> 0.16.0: halfvec_cosine_ops, halfvec_l2_ops and halfvec_ip_ops for USING pinecone.
-- The function adds only missing operator classes, and none without pgvector (0.7.0 or later for halfvec).
SELECT pinecone._install_opclasses() WHERE EXISTS (SELECT 1 FROM pg_catalog.pg_extension WHERE extname = 'vector');
