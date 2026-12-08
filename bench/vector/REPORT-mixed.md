# Vector benchmark: search sharing Postgres with OLTP and vector updates, pgvector hnsw and pg_pinecone 0.13.0 (2026-12-08)

*Two AWS boxes in us-east-1a: the server an `r6id.4xlarge` (16 vCPU, 128 GB) running PostgreSQL 17.11 from `box/mixed-pg.sh` (`pg/tuned.linux-aws.conf` with `fsync`, `synchronous_commit`, `full_page_writes` and autovacuum on, `wal_level = replica`), pgvector 0.8.7, **pg_pinecone 0.13.0 release tarball** (pg17); the client a `c6id.8xlarge` (32 vCPU) running the harness over TCP. wiki_dpr 1M x 768d, L2, 500 held-out queries, unfiltered, k = 10, 1 / 4 / 16 search clients. `configs/mixed_1m.yaml` through `phase.sh mixed_split`: no load, 1x (500 TPS of pgbench's TPC-B-like transaction over 16 connections, 50 vector updates/s over 2) and 4x (2,000 TPS over 64, 200 updates/s over 4), each three times; `harness/load.py` is the load, `scripts/summarize_mixed.py` the medians. 108 of 108 points valid; every load level reached its target rate with no errors. Facts of the boxes: `box/settings-2026-12-08-split-{server,client}.json`. Rerun: `box/README.md`, "Mixed-load session".*

## Verdict

1. **Search p99 at 16 clients, matched recall about 0.98: native is half of hnsw at every load.** Native (25 lists, recall 0.983 to 0.985) 3.96 / 4.28 / 6.88 ms with no load, 1x, 4x; hnsw (`ef_search` 160, 0.975 to 0.980) 9.64 / 9.77 / 12.82 ms. The ranges over three runs do not overlap. Throughput 5,597 / 5,426 / 5,103 against 3,989 / 3,819 / 3,471 QPS.
2. **The load barely moves search at 1 and 4 clients.** At 4x, search p99 rises 0.5 ms (native) and 0.4 to 0.8 ms (hnsw) over no load.
3. **OLTP pays for the searches only when they take the CPU.** OLTP p99 alone is 4.7 to 6.1 ms (seven round trips a transaction over TCP). Beside 1 or 4 search clients it stays within 1.4 ms of that with either engine; beside 16 it doubles, to 9.9 to 12.6 ms, the same for both engines.
4. **A vector update costs hnsw about 3x native alone, 1.5x beside 16 searchers.** p99 alone: 2.9 to 3.0 ms native, 8.1 to 8.6 ms hnsw (each update is a graph insert); beside 16 search clients 7.9 to 8.3 against 11.7 to 13.9 ms.
5. **Native's calibrated default moves between builds, not within a run.** The build calibrates its probe count on 200 table rows; it chose between 8 and 13 lists, so default recall read 0.921 to 0.958 across the nine builds, identical at every point of a build. Compare at the pinned probe count (point 1); `calibration_queries` is the fix for a workload ([reference](../../docs/reference.md#native-engine-calibrated-defaults)).
6. **Two harness artifacts found and fixed before this run.** (a) On one box (2026-12-07, `configs/mixed_1m.yaml` with the harness's own instance), the load-alone baseline after the 4 GB hnsw build read OLTP p99 at 3.5 to 5 s: the checkpoint writing out the new index and an autovacuum of the table. `settle_after_build` now runs `VACUUM ANALYZE` and `CHECKPOINT` first. (b) The first split attempt ran 4x over 8 connections at 250 TPS each, a 4 ms budget against about 3 ms a transaction over TCP: the generator queued behind itself (1,586 to 1,790 of 2,000 TPS, p99 in seconds with no search). 16 / 64 connections and `oltp_scale: 64` keep each connection and each branch row about 10% busy.
7. **The one-box run of 2026-12-07 agrees.** Same configuration with the harness on the server: search p99 at 16 clients, recall about 0.98, native 6.6 / 8.2 / 7.9 ms against hnsw 13.1 / 13.6 / 15.8 ms; OLTP p99 from about 1 ms alone to 5.5 to 8.2 ms beside 16 searchers, both engines.
8. **Cost:** AWS about $32: the server 22 h (it waited idle overnight between the two sessions), the client 3 h; no Pinecone.

## Search: p99 ms, median [min-max] of three runs

| Load | Clients | hnsw ef 80 (0.948-0.957) | native defaults (0.921-0.958) | hnsw ef 160 (0.973-0.981) | native 25 lists (0.982-0.985) |
|---|---|---|---|---|---|
| none | 1 | 4.27 [4.27-4.57] | 1.96 [1.95-2.06] | 5.26 [4.77-5.35] | 2.28 [2.21-2.45] |
| | 4 | 5.17 [5.16-5.60] | 2.39 [2.39-2.41] | 6.49 [6.29-6.62] | 3.17 [3.12-3.28] |
| | 16 | 7.99 [7.89-8.11] | 3.61 [3.54-3.81] | 9.64 [8.96-9.81] | 3.96 [3.90-4.10] |
| 1x | 1 | 4.36 [4.26-4.65] | 2.10 [2.02-2.32] | 5.60 [5.01-5.95] | 2.65 [2.58-2.82] |
| | 4 | 5.38 [5.34-5.95] | 2.55 [2.41-2.62] | 6.85 [6.35-7.26] | 3.37 [2.94-3.51] |
| | 16 | 7.98 [7.82-8.76] | 3.47 [3.30-3.64] | 9.77 [9.61-11.01] | 4.28 [4.14-4.30] |
| 4x | 1 | 4.73 [4.47-4.99] | 2.56 [2.49-2.63] | 5.61 [5.49-5.71] | 2.78 [2.76-3.13] |
| | 4 | 5.78 [5.12-5.82] | 2.75 [2.70-3.02] | 7.26 [7.26-7.35] | 3.71 [3.63-3.76] |
| | 16 | 9.54 [9.45-9.73] | 4.08 [3.94-4.33] | 12.82 [11.56-13.31] | 6.88 [6.83-7.22] |

QPS at 16 clients, same columns: none 6,196 / 6,696 / 3,989 / 5,597; 1x 6,155 / 6,973 / 3,819 / 5,426; 4x 5,679 / 6,506 / 3,471 / 5,103.

## Load: p99 ms beside the matched-recall arms, median [min-max]

OLTP is one TPC-B-like transaction (three updates, a select and an insert); a vector update rewrites one row's vector (`harness/load.py`). Latency counts from the scheduled start.

| Load | Search clients | OLTP, hnsw ef 160 | OLTP, native 25 lists | update, hnsw ef 160 | update, native 25 lists |
|---|---|---|---|---|---|
| 1x | alone | 4.8 [4.7-5.1] | 4.7 [4.6-4.9] | 8.6 [8.2-8.9] | 3.0 [2.9-3.1] |
| | 1 | 4.9 [4.8-5.0] | 4.8 [4.8-33.4] | 7.2 [6.7-8.1] | 3.2 [3.0-4.1] |
| | 4 | 5.0 [4.9-5.1] | 5.2 [5.0-5.4] | 7.7 [7.3-7.8] | 3.4 [3.4-3.4] |
| | 16 | 9.9 [9.8-11.6] | 10.5 [9.9-10.6] | 11.7 [11.7-12.6] | 8.3 [7.6-8.4] |
| 4x | alone | 6.1 [6.0-6.1] | 5.8 [5.8-5.9] | 8.1 [8.0-8.3] | 2.9 [2.9-3.0] |
| | 1 | 5.9 [5.9-6.1] | 6.1 [6.1-6.3] | 6.6 [6.4-7.4] | 3.2 [3.1-3.2] |
| | 4 | 6.3 [6.3-6.5] | 6.5 [6.3-6.6] | 7.3 [7.0-7.5] | 3.5 [3.4-3.5] |
| | 16 | 12.6 [12.4-12.9] | 12.4 [12.3-13.7] | 13.9 [13.3-15.1] | 8.3 [8.3-8.4] |

"Alone" is 30 s of the load after each build, before the sweep. The 33.4 ms maximum at 1x / 1 client is one run of three.

## Not verified

- Other instance types, a larger client fleet, a replica or synchronous standby, runs longer than a sweep (each run's updates touch about 1% of the rows at 1x, 4% at 4x), real inserts and deletes, filtered queries, k = 100, an index larger than memory under load.
