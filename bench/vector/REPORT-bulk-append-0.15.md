# Vector benchmark: bulk append into an indexed table, pg_pinecone 0.15.0 native against pgvector hnsw (FP32 and FP16) (2026-12-15)

*One AWS box (`r6id.4xlarge`, 16 vCPU, 128 GB), PostgreSQL 17.12, pgvector 0.8.7, **pg_pinecone 0.15.0 release tarball** (pg17,
sha256 `892bcb14...5040`). wiki_dpr 1M x 768d (the first 1M rows of the 10M artifact), L2, k = 10, 500 held-out queries, one
session. `bulk_append.py` with `configs/bulk_append_1m.yaml`, harness `7f61f75` (internal issue 155). Per system: load 1M, build,
measure, keep the database as a template; each cell starts from a copy of it after a `CHECKPOINT`. Appended rows are the
artifact's rows 1,000,000 on, or for `shift` the next 1M rows whose nearest of 64 random base rows is one of 10 (a skewed append).
Durability is a production table's: `fsync`, `synchronous_commit` and `full_page_writes` on, `wal_level = replica`; autovacuum
off. COPY in 10,000-row transactions, INSERT in 1,000-row ones. Search load: 4 closed-loop clients at the lowest sweep value.
Recall@10 against exact truth over the rows live after the append. Box facts: `box/settings-2026-12-15-i155.json`; recipe:
`box/README.md`, "Internal issue 155".*

## Verdict

1. **Native appends about 12x faster than hnsw.** By COPY: native 5,377 to 5,512 rows/s, FP32 hnsw 388 to 454, FP16 hnsw
   443 to 447. +1M rows takes native 3 minutes and either hnsw 37.
2. **For a load that doubles the table, dropping the index and building again is faster than appending, for all three.** Native
   105 s (16 s COPY, 89 s build) against 184 s appending; FP32 hnsw 186 s against 2,204 s; FP16 hnsw 150 s against 2,236 s. The
   rebuilt native index reads 0.969 against the appended one's 0.942; the hnsw indexes read the same either way (within 0.012).
   The advice to load first and build after holds, and for hnsw it is worth 12 to 15x.
3. **Appending does not cost recall.** After +10 % every system reads within 0.013 of its base (hnsw 0.857 against 0.870 at
   worst, FP16 at `ef_search` 40); after +100 % every system reads higher at every sweep value. Native: 0.928 at the base, 0.928 after +10 %, 0.942 after +100 %, 0.969 after a REINDEX (`index_drift` 0.09 and 0.50).
4. **A skewed append keeps recall in its region; a REINDEX after it calibrates lower.** After the skewed +1M, native reads
   0.941 overall and 0.973 on the 118 queries in the region. A REINDEX then calibrates on the table's rows, now dense in that
   region, to 17 lists (27 after an even append) and reads 0.950 and 0.958. hnsw at `ef_search` 80: 0.951 (FP32) and 0.953 (FP16)
   overall, 0.975 and 0.977 in the region.
5. **Native writes the least WAL per appended row; most of it is the index's.** WAL per row: native 10.5 KB, FP16 hnsw 10.8 to
   12.2 KB, FP32 hnsw 14.0 to 14.9 KB. The heap's share is about 3.4 KB (native's load-then-build cell: 3.7 KB, less the 0.27 GB
   index its build writes). So native's index writes about 7.0 KB of WAL per row while it grows by 130 bytes a row, the same per row at +10 % and
   +100 %; hnsw grows 2 to 4 KB a row. That is a full-page image per insert: in 0.15 the in-place append logs its page whole,
   since the columnar arrays shift (`local/insert.rs`). [#87](https://github.com/pinecone-io/pg_pinecone/pull/87) logs a delta instead.
6. **Searches barely slow the appends; the appends barely slow hnsw's searches.** Native's append rate drops 1 to 3 % beside
   4 search clients, hnsw's 0 to 17 %. Search throughput: native 2,847 QPS alone, 2,833 during the +10 % appends and 2,559
   during the +1M COPY (p99 3.02 ms against 1.86 alone); hnsw 3,439 (FP32) and 3,182 (FP16) alone, within 3.1 % during every append. Not iso-recall: the clients run at the
   lowest sweep value, native 0.928 against hnsw 0.861 (FP32) and 0.870 (FP16).
7. **COPY beats INSERT only for native.** Native 5,512 against 4,019 rows/s; hnsw within 10 %, where the graph insert dominates.

## Base (1M rows)

| System | Build | Index | Recall@10 (sweep) | Search alone, 4 clients |
|---|---|---|---|---|
| Native (13 of 1,000 lists, pool 100) | 43 s | 0.14 GB | 0.928 (`rescore_multiplier` 0 and 3) | 2,847 QPS, p99 1.86 ms |
| FP32 hnsw (m 16, ef_construction 64) | 64 s | 4.09 GB | 0.861 / 0.931 / 0.969 (`ef_search` 40 / 80 / 160) | 3,439 QPS, p99 2.01 ms |
| FP16 hnsw (expression on the FP32 column) | 57 s | 2.05 GB | 0.870 / 0.931 / 0.967 | 3,182 QPS, p99 2.12 ms |

Native calibrated to 0.976 on 200 sample rows of the table; the 500 held-out queries are harder and read 0.928. At 13 lists
`rescore_multiplier` 3 reads the same recall: the lists probed limit it, not the pool.

## Appends

Rows/s, WAL bytes per appended row, recall@10 after (native at `rescore_multiplier` 0; hnsw at `ef_search` 40 / 80 / 160).

| Cell | Native | FP32 hnsw | FP16 hnsw |
|---|---|---|---|
| +100k COPY | 5,512, 10.5 KB, 0.928 | 416, 14.0 KB, 0.861 / 0.927 / 0.967 | 443, 12.1 KB, 0.862 / 0.925 / 0.964 |
| +100k INSERT | 4,019, 10.5 KB, 0.928 | 430, 14.0 KB, 0.861 / 0.926 / 0.966 | 405, 12.2 KB, 0.857 / 0.925 / 0.964 |
| +100k COPY, 4 search clients | 5,344, 10.5 KB, 0.928 | 395, 14.0 KB, 0.863 / 0.931 / 0.968 | 424, 12.1 KB, 0.861 / 0.927 / 0.966 |
| +100k INSERT, 4 search clients | 3,975, 10.5 KB, 0.928 | 358, 14.0 KB, 0.865 / 0.931 / 0.969 | 396, 12.1 KB, 0.866 / 0.929 / 0.968 |
| +1M COPY | 5,448 (184 s), 10.5 KB, 0.942 | 454 (2,204 s), 14.9 KB, 0.894 / 0.948 / 0.976 | 447 (2,236 s), 10.9 KB, 0.895 / 0.941 / 0.973 |
| +1M COPY, 4 search clients | 5,313 (188 s), 10.5 KB, 0.942 | 425 (2,354 s), 14.9 KB, 0.900 / 0.947 / 0.976 | 453 (2,206 s), 10.8 KB, 0.889 / 0.942 / 0.973 |
| +1M COPY, skewed | 5,377 (186 s), 10.5 KB, 0.941 | 388 (2,576 s), 14.8 KB, 0.892 / 0.951 / 0.979 | 447 (2,238 s), 10.8 KB, 0.893 / 0.953 / 0.976 |
| Drop, +1M COPY, build (WAL includes the build) | 105 s (16 + 89), 3.7 KB, 0.969 | 186 s (16 + 170), 10.3 KB, 0.894 / 0.943 / 0.974 | 150 s (16 + 133), 7.2 KB, 0.883 / 0.948 / 0.974 |

Index growth: native 0.01 GB at +100k and 0.13 GB at +1M; FP32 hnsw 0.41 and 4.09 GB; FP16 hnsw 0.20 and 2.05 GB. The table
grows 0.42 and 4.22 GB for all three. (In this run's JSON, from `7f61f75`, `heap_growth` is `pg_total_relation_size` and includes the index; the table's growth
above is it minus `index_growth`, so it still holds the primary key's growth. Later commits record the table alone, a little less.)

Skewed region (118 of 500 queries): native 0.973 after the append, 0.958 after a REINDEX; FP32 hnsw 0.914 / 0.975 / 0.986; FP16
hnsw 0.918 / 0.977 / 0.990.

Native REINDEX after +1M: 88 s, in memory (no `sample` phase, peak `RssAnon` 6.5 GB), 1,415 lists; 27 lists and 0.969 after
the even append, 17 lists and 0.950 after the skewed one.

Search during the appends, 4 clients: native 2,833 QPS (p99 2.29 ms) at +100k COPY, 2,559 (3.02 ms) at +1M; FP32 hnsw 3,456
and 3,410 (2.07, 2.01 ms); FP16 hnsw 3,233 and 3,282 (2.12, 2.17 ms). During the +100k INSERT: native 2,833, FP32 hnsw 3,346, FP16 hnsw 3,159.

## Not verified

- WAL per record: native's 7.0 KB a row matches a full-page image less the page's free hole, not measured per record.
- Checkpoints during the +1M cells: `max_wal_size` is 16 GB and they write 10.5 to 14.9 GB of WAL, so a checkpoint lands
  mid-cell and adds full-page images; probably why FP32 hnsw's WAL per row rises from 14.0 KB at +100k to 14.9 KB at +1M.
- One session, one box, 1M base rows, PostgreSQL 17. 10M, other batch sizes, and appends beside updates or deletes.
- Autovacuum off; each cell ends with `ANALYZE`. A live table would vacuum during the append.
- Native's held-out recall is below its 0.95 target at the default; the cells compare against that base, at the same settings.
