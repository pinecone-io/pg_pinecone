//! `COMMENT ON` for every public object in schema `pinecone`: `\df+`, `\dt+` and
//! `obj_description()` then describe the API in place. One line each, no newline, no bare
//! apostrophe (SQL literals in examples are doubled). A changed or added line goes verbatim
//! into the cycle's upgrade script too: the upgrade-test catalog compare checks comments.
//! `tests::public_objects_carry_a_comment` fails on an uncommented new object.

use pgrx::prelude::*;

extension_sql!(
    r#"
    -- credentials, inference, diagnostics
    COMMENT ON FUNCTION pinecone.set_api_key(text, text) IS 'Stores the Pinecone API key and control-plane URL for every session of this database. Example: SELECT pinecone.set_api_key(''pcsk_...'')';
    COMMENT ON FUNCTION pinecone.clear_api_key() IS 'Deletes the stored Pinecone API key. Example: SELECT pinecone.clear_api_key()';
    COMMENT ON FUNCTION pinecone.doctor(boolean) IS 'Setup and health check, one row per check with status ok, warn or fail and a hint; remote => false makes no request. Example: SELECT * FROM pinecone.doctor()';
    COMMENT ON FUNCTION pinecone.user_agent() IS 'The User-Agent header this extension sends Pinecone; for support tickets.';
    COMMENT ON FUNCTION pinecone.worker_version() IS 'The library version (compiled) against the catalog version (installed) and whether the worker idles because they differ; then run ALTER EXTENSION pg_pinecone UPDATE.';
    COMMENT ON FUNCTION pinecone.embed(text, text, text) IS 'Embeds one text via Pinecone Inference and returns the vector. Example: SELECT pinecone.embed(''hello'')';
    COMMENT ON FUNCTION pinecone.embed_batch(text[], text, text) IS 'Embeds each text of an array via Pinecone Inference, one row (ordinal, embedding) per input. Example: SELECT * FROM pinecone.embed_batch(ARRAY[''a'', ''b''])';
    COMMENT ON FUNCTION pinecone.rerank(text, text[], text, integer) IS 'Reranks documents against a query via Pinecone Inference, best first (position, document, score). Example: SELECT * FROM pinecone.rerank(''q'', ARRAY[''d1'', ''d2''])';
    -- vector tables: track, promote, search
    COMMENT ON FUNCTION pinecone.track(regclass, text, text, text, text[]) IS 'Registers a table with a pgvector column for pinecone.topk; local only, no Pinecone account needed. Example: SELECT pinecone.track(''items'')';
    COMMENT ON FUNCTION pinecone.untrack(regclass) IS 'Removes a table from the registry; a promoted table must be demoted first. Example: SELECT pinecone.untrack(''items'')';
    COMMENT ON FUNCTION pinecone.promote(regclass, text, text, text, text, jsonb, text, text, text, text[], text, text) IS 'Syncs a table to a Pinecone serverless index: creates or adopts the index, installs the sync triggers and backfills the rows. Example: SELECT pinecone.promote(''items'')';
    COMMENT ON FUNCTION pinecone.demote(regclass, boolean) IS 'Stops syncing a promoted table and drops its sync triggers; drop_remote_index => true deletes the Pinecone index too. Example: SELECT pinecone.demote(''items'')';
    COMMENT ON FUNCTION pinecone.sync(regclass) IS 'Rebuilds the Pinecone namespace of a promoted table from its current rows: delete all, then backfill. Example: SELECT pinecone.sync(''items'')';
    COMMENT ON FUNCTION pinecone.topk(regclass, real[], integer, jsonb, anycompatible) IS 'The k nearest rows of a tracked table to a query vector, locally or via Pinecone by mode, with an optional Pinecone-style jsonb filter. Example: SELECT * FROM pinecone.topk(''items'', ARRAY[0.1, 0.2, 0.3], 5)';
    COMMENT ON FUNCTION pinecone.status() IS 'One row per tracked table: mode, columns, metric, sync backlog and last error; registry only, no request. Example: SELECT * FROM pinecone.status()';
    COMMENT ON FUNCTION pinecone.flush(regclass, integer) IS 'Waits until the outbox of a promoted table has drained to Pinecone (true) or timeout_ms passes (false). Example: SELECT pinecone.flush(''items'')';
    COMMENT ON FUNCTION pinecone.drain(regclass, integer) IS 'Delivers the queued writes of a promoted table from this session, as the worker would, for up to max_steps batches; returns how many it delivered. For a server without the preloaded worker, e.g. from pg_cron. Example: SELECT pinecone.drain(''items'')';
    COMMENT ON FUNCTION pinecone.outbox_retry(regclass) IS 'Unparks the outbox of a promoted table after a failure so the worker retries it. Example: SELECT pinecone.outbox_retry(''items'')';
    COMMENT ON FUNCTION pinecone.outbox_discard(regclass, bigint) IS 'Drops the queued outbox rows of a table up to through_id; those writes never reach Pinecone. Example: SELECT pinecone.outbox_discard(''items'', 42)';
    COMMENT ON FUNCTION pinecone.recover_from_remote(regclass, boolean, text, text) IS 'Disaster recovery: restores the vector column of a promoted table from its Pinecone index. Example: SELECT pinecone.recover_from_remote(''items'')';
    COMMENT ON FUNCTION pinecone.repoint(regclass, text) IS 'Points a promoted table at a different Pinecone index without re-uploading. Example: SELECT pinecone.repoint(''items'', ''items-copy'')';
    COMMENT ON FUNCTION pinecone.backup_readiness(regclass) IS 'Read-only checks that a promoted table can be restored from Pinecone, one row per check. Example: SELECT * FROM pinecone.backup_readiness(''items'')';
    COMMENT ON FUNCTION pinecone.detach_storage(regclass, boolean) IS 'Nulls the local vector column of a promoted table, leaving Pinecone as the only copy; pinecone.attach_storage reverses it. Example: SELECT pinecone.detach_storage(''items'')';
    COMMENT ON FUNCTION pinecone.attach_storage(regclass) IS 'Restores the local vector column of a detached table from Pinecone. Example: SELECT pinecone.attach_storage(''items'')';
    -- partitions (one Pinecone namespace per partition value)
    COMMENT ON FUNCTION pinecone.partitions_of(regclass) IS 'The Pinecone namespaces a table has written, one row per lane and partition value. Example: SELECT * FROM pinecone.partitions_of(''items'')';
    COMMENT ON FUNCTION pinecone.delete_partition(regclass, anycompatible) IS 'Deletes the Pinecone namespace of one partition value of a table (tenant offboarding); the rows stay. Example: SELECT pinecone.delete_partition(''items'', ''acme'')';
    COMMENT ON FUNCTION pinecone.failed_partitions(regclass) IS 'The partitions of a table whose Pinecone namespace was refused for good, with when and why. Example: SELECT * FROM pinecone.failed_partitions(''items'')';
    COMMENT ON FUNCTION pinecone.retry_failed_partition(regclass, anycompatible) IS 'Clears one failed partition of a table and queues its rebuild. Example: SELECT pinecone.retry_failed_partition(''items'', ''acme'')';
    COMMENT ON FUNCTION pinecone.retry_failed_partitions(regclass) IS 'Clears every failed partition of a table and queues their rebuild; returns how many. Example: SELECT pinecone.retry_failed_partitions(''items'')';
    -- engines and indexes
    COMMENT ON FUNCTION pinecone.create_index(regclass, text, text, text, text, text, text, boolean, text, text) IS 'Creates the index backing a vector column with the chosen engine: native (default, in-process), pgvector (hnsw) or remote (Pinecone serverless). Example: SELECT pinecone.create_index(''items'', ''embedding'')';
    COMMENT ON FUNCTION pinecone.set_engine(regclass, text, text, text, boolean, text) IS 'Switches an index built by pinecone.create_index to another engine in place. Example: SELECT pinecone.set_engine(''items'', ''remote'')';
    COMMENT ON FUNCTION pinecone.promote_index(regclass) IS 'Moves a local USING pinecone index to remote mode (Pinecone serverless); the worker uploads it. Example: SELECT pinecone.promote_index(''items_embedding_pinecone_idx'')';
    COMMENT ON FUNCTION pinecone.demote_index(regclass) IS 'Moves a remote USING pinecone index back to local mode; the worker rebuilds it. Example: SELECT pinecone.demote_index(''items_embedding_pinecone_idx'')';
    COMMENT ON FUNCTION pinecone.index_drift(regclass) IS 'Rows inserted into a native index since its last build, as a count and a fraction of the total. Example: SELECT * FROM pinecone.index_drift(''items_embedding_pinecone_idx'')';
    COMMENT ON FUNCTION pinecone.index_format(regclass) IS 'The on-disk format version of a pinecone index and whether this build reads it. Example: SELECT * FROM pinecone.index_format(''items_embedding_pinecone_idx'')';
    COMMENT ON FUNCTION pinecone.index_calibration(regclass) IS 'The probe count and rescore pool a native index calibrated at build time, and the defaults its scans use. Example: SELECT * FROM pinecone.index_calibration(''items_embedding_pinecone_idx'')';
    COMMENT ON FUNCTION pinecone.reindex_native_indexes(boolean) IS 'Rebuilds every native index below the current on-disk format, or only lists them with dry_run => true. Example: SELECT * FROM pinecone.reindex_native_indexes(true)';
    COMMENT ON FUNCTION pinecone.schedule_maintenance(regclass, double precision) IS 'Registers a native index for automatic REINDEX by the worker once its drift reaches drift_threshold (needs pinecone.auto_maintain = on). Example: SELECT pinecone.schedule_maintenance(''items_embedding_pinecone_idx'')';
    COMMENT ON FUNCTION pinecone.maintenance_status() IS 'One row per index registered with pinecone.schedule_maintenance, with its current drift and last error. Example: SELECT * FROM pinecone.maintenance_status()';
    COMMENT ON FUNCTION pinecone.last_scan_mode() IS 'Which scan path the last pg_pinecone index scan of this session took (flat, h or l; none before the first local scan of the session); for tuning and tests.';
    COMMENT ON FUNCTION pinecone.last_scan_stats() IS 'Counters of the last pg_pinecone index scan of this session: batches, rows rescored, whether it was capped or deepened.';
    -- documents (full-text search)
    COMMENT ON FUNCTION pinecone.track_docs(regclass, jsonb, text[], text, text, text, boolean, text) IS 'Declares a table for full-text search on Pinecone: creates or adopts the document index, installs the sync triggers and backfills. Example: SELECT pinecone.track_docs(''articles'', ''{"body": {"language": "en"}}'')';
    COMMENT ON FUNCTION pinecone.untrack_docs(regclass, boolean, boolean) IS 'Stops syncing a track_docs table and removes its triggers; drop_index => true deletes the Pinecone index too. Example: SELECT pinecone.untrack_docs(''articles'')';
    COMMENT ON FUNCTION pinecone.search_docs(regclass, text, text, text, jsonb, jsonb, real[], text, integer, anycompatible) IS 'Full-text or hybrid search over a track_docs table; returns (id, score, rank) to join back to the table. Example: SELECT * FROM pinecone.search_docs(''articles'', ''postgres extensions'')';
    COMMENT ON FUNCTION pinecone.headline(regclass, text, text, text, text) IS 'Highlights the query terms in a document column value, like ts_headline in the language declared to track_docs. Example: SELECT pinecone.headline(''articles'', ''body'', a.body, ''postgres'') FROM articles a';
    COMMENT ON FUNCTION pinecone.flush_docs(regclass, integer) IS 'Waits until every committed change of a track_docs table has been sent to Pinecone (true) or timeout_ms passes (false). Example: SELECT pinecone.flush_docs(''articles'')';
    COMMENT ON FUNCTION pinecone.backfill_docs(regclass, boolean) IS 'Queues a fresh upload of every row of a track_docs table; clear => true empties the namespace first. Example: SELECT pinecone.backfill_docs(''articles'')';
    COMMENT ON FUNCTION pinecone.unpark_docs(regclass) IS 'Reopens the parked document queue of a track_docs table once the cause is fixed. Example: SELECT pinecone.unpark_docs(''articles'')';
    COMMENT ON FUNCTION pinecone.failed_docs(regclass) IS 'The documents Pinecone refused for a track_docs table, with the error, oldest first. Example: SELECT * FROM pinecone.failed_docs(''articles'')';
    COMMENT ON FUNCTION pinecone.retry_failed_docs(regclass) IS 'Requeues the documents Pinecone refused for a track_docs table; returns how many. Example: SELECT pinecone.retry_failed_docs(''articles'')';
    COMMENT ON FUNCTION pinecone.create_doc_index(text, jsonb, text, text) IS 'Creates a Pinecone document index from a schema object, without a table. Example: SELECT pinecone.create_doc_index(''notes'', ''{"fields": {"body": {"type": "string", "full_text_search": {}}}}'')';
    COMMENT ON FUNCTION pinecone.drop_doc_index(text) IS 'Deletes a Pinecone document index. Example: SELECT pinecone.drop_doc_index(''notes'')';
    COMMENT ON FUNCTION pinecone.upsert_docs(text, jsonb, text) IS 'Upserts a jsonb array of documents (each with a string _id) into a Pinecone document index; returns the count. Example: SELECT pinecone.upsert_docs(''notes'', ''[{"_id": "1", "body": "hello"}]'')';
    COMMENT ON FUNCTION pinecone.search_doc_index(text, jsonb, integer, jsonb, text[], text) IS 'Searches a Pinecone document index with a score_by clause; returns (id, score, doc). Example: SELECT * FROM pinecone.search_doc_index(''notes'', ''{"type": "text", "fields": ["body"], "query": "hello"}'')';
    -- tables
    COMMENT ON TABLE pinecone.tables IS 'Registry of the vector tables pinecone.track, promote and create_index manage: columns, metric, mode and sync state. Read it through pinecone.status().';
    COMMENT ON TABLE pinecone.partitions IS 'The Pinecone namespace each partition value of a table has produced, per lane, with failures. Read it through pinecone.partitions_of().';
    COMMENT ON TABLE pinecone.outbox IS 'Queue of the writes to promoted tables not yet sent to Pinecone; the worker drains it. Inspect through pinecone.status(), repair with outbox_retry or outbox_discard.';
    COMMENT ON TABLE pinecone.doc_outbox IS 'Queue of the document changes of track_docs tables not yet sent to Pinecone; the worker drains it.';
    COMMENT ON TABLE pinecone.doc_tables IS 'Registry of the tables declared with pinecone.track_docs: text columns, index name and queue state.';
    COMMENT ON TABLE pinecone.index_maintenance IS 'The native indexes registered with pinecone.schedule_maintenance and their drift threshold. Read it through pinecone.maintenance_status().';
    COMMENT ON TABLE pinecone.pending_demotes IS 'The remote USING pinecone indexes a pinecone.demote_index call queued for the worker to rebuild locally.';
    COMMENT ON TABLE pinecone.pending_cleanups IS 'Pinecone indexes still to be deleted after a drop or demote; the worker retries until Pinecone confirms.';
    COMMENT ON TABLE pinecone.recover_quarantine IS 'Vectors pinecone.recover_from_remote(on_miss => ''quarantine'') found no row for; possibly their only copy, so kept across dump and restore.';
    COMMENT ON TABLE pinecone.secret IS 'The stored Pinecone API key and control-plane URL, written by pinecone.set_api_key; not readable by PUBLIC.';
    "#,
    name = "pg_pinecone_comments",
    finalize,
);
