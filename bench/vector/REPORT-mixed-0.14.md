# Vector benchmark: search sharing Postgres with OLTP and vector updates, pgvector hnsw (FP32 and FP16) and pg_pinecone 0.14.0 (2026-12-10)

*Two AWS boxes in us-east-1a: the server an `r6id.4xlarge` (16 vCPU, 128 GB) running PostgreSQL 17.12 from `box/mixed-pg.sh`, pgvector 0.8.7, **pg_pinecone 0.14.0 release tarball** (pg17, sha256 `e87ce06e...6364`, installed `pg_pinecone.so` `3b734a6e...908c`); the client a `c6id.8xlarge` (32 vCPU) running the harness over TCP. wiki_dpr 1M x 768d, L2, 500 held-out queries, unfiltered, k = 10, 1 / 4 / 16 search clients. `configs/mixed_1m_halfvec.yaml` through `MIXED_CONFIG=configs/mixed_1m_halfvec.yaml phase.sh mixed_split`: the load levels of [REPORT-mixed.md](REPORT-mixed.md) (no load; 1x = 500 TPS of pgbench's TPC-B-like transaction over 16 connections and 50 vector updates/s over 2; 4x = 2,000 TPS over 64 and 200 updates/s over 4), each three times, with pgvector's FP16 hnsw added: an expression index over `embedding::halfvec(768)` on the FP32 column, as [REPORT-halfvec.md](REPORT-halfvec.md). Harness `b158587`. Every load level reached its target rate with no errors; no point was invalid. Facts of the boxes: `box/settings-2026-12-10-split-{server,client}.json`.*

## Verdict

1. **Search p99 at 16 clients, matched recall about 0.98: native's is 54 to 60% of FP16 hnsw's and 44 to 52% of FP32's at every load.** Native (`scan_fraction` 0.025, recall 0.983 to 0.984) 3.91 / 4.24 / 6.64 ms with no load, 1x, 4x; FP16 hnsw (`ef_search` 160, 0.975 to 0.978) 6.97 / 7.82 / 11.03 ms; FP32 hnsw (`ef_search` 160, 0.975 to 0.979) 8.97 / 9.40 / 12.74 ms. The ranges over three runs do not overlap. p95: 3.56 / 3.64 / 4.76 against 6.02 / 6.28 / 8.14 and 7.75 / 7.96 / 9.76 ms. Throughput 5,990 / 5,891 / 5,478 against 4,620 / 4,479 / 4,077 and 4,181 / 4,040 / 3,701 QPS.
2. **FP16 closes about a third of the FP32 gap under load, not the rest.** At 1x and 16 clients, FP32's p99 is 5.2 ms above native's and FP16's is 3.6 ms above.
3. **A vector update costs FP16 hnsw about 2x native and FP32 about 3.5x, alone.** p99 with no searches: 2.1 to 2.2 ms native, 4.4 ms FP16, 7.3 ms FP32 (each hnsw update is a graph insert). Beside 16 search clients: 7.3 / 9.4 / 10.6 ms at 1x, 9.0 / 12.1 / 13.2 ms at 4x.
4. **OLTP pays for the searches only when they take the CPU, the same for all three.** OLTP p99 alone is 2.7 ms (1x) and 3.4 to 3.7 ms (4x); beside 16 search clients 7.7 to 8.3 ms and 10.6 to 10.9 ms, within 1 ms across engines.
5. **Build and size, every build of the run:** native 43 s and 136 MB, FP16 hnsw 55 s and 2,047 MB, FP32 hnsw 76 s and 4,094 MB. Peak RSS is not sampled when the server is another box (`harness/util.py`, `local_backend_pid`); [REPORT-halfvec.md](REPORT-halfvec.md) has it at 1M.
6. **The 0.13.0 run agrees.** Native at 25 lists and FP32 hnsw at `ef_search` 160 read 3.96 / 4.28 / 6.88 against 9.64 / 9.77 / 12.82 ms p99 there, against 3.91 / 4.24 / 6.64 and 8.97 / 9.40 / 12.74 ms here. OLTP alone is lower here (2.7 to 3.7 against 4.7 to 6.1 ms); this run does not say why.
7. **Native's calibrated default still moves between builds:** recall 0.958, 0.953 to 0.972 and 0.938 to 0.944 across the nine builds, so compare at the pinned point (`scan_fraction` 0.025) as in point 1.

## Search: 16 clients, median [min-max] of three runs

Recall is the median over the three runs. Rows near 0.95 and 0.99 are in the full table below.

| Load | System | Recall | p95 ms | p99 ms | QPS |
|---|---|---|---|---|---|
| none | native, `scan_fraction` 0.025 | 0.983 | 3.56 [3.55-3.60] | 3.91 [3.76-3.94] | 5,990 |
| | FP16 hnsw, ef 160 | 0.978 | 6.02 [6.01-6.06] | 6.97 [6.74-7.04] | 4,620 |
| | FP32 hnsw, ef 160 | 0.979 | 7.75 [7.57-7.98] | 8.97 [8.94-9.40] | 4,181 |
| 1x | native, `scan_fraction` 0.025 | 0.984 | 3.64 [3.53-3.69] | 4.24 [4.17-4.43] | 5,891 |
| | FP16 hnsw, ef 160 | 0.977 | 6.28 [6.24-6.68] | 7.82 [7.75-8.28] | 4,479 |
| | FP32 hnsw, ef 160 | 0.978 | 7.96 [7.90-8.31] | 9.40 [9.05-9.62] | 4,040 |
| 4x | native, `scan_fraction` 0.025 | 0.983 | 4.76 [4.28-4.81] | 6.64 [6.50-6.66] | 5,478 |
| | FP16 hnsw, ef 160 | 0.975 | 8.14 [7.77-8.18] | 11.03 [10.16-11.18] | 4,077 |
| | FP32 hnsw, ef 160 | 0.975 | 9.76 [9.49-10.33] | 12.74 [12.65-13.40] | 3,701 |

At recall 0.99, FP16 hnsw (`ef_search` 320, 0.990 to 0.994) reads 9.97 / 11.48 / 15.48 ms p99 at 16 clients; this run has no native or FP32 point that high.

## Load: p99 ms beside the matched-recall arms, median [min-max]

| Load | Search clients | OLTP, native | OLTP, FP16 | OLTP, FP32 | update, native | update, FP16 | update, FP32 |
|---|---|---|---|---|---|---|---|
| 1x | alone | 2.7 [2.7-2.7] | 2.7 [2.6-2.7] | 2.7 [2.7-2.8] | 2.1 [2.0-2.2] | 4.4 [4.4-4.5] | 7.3 [6.7-7.4] |
| | 1 | 2.8 [2.7-2.8] | 2.7 [2.7-2.7] | 2.8 [2.8-2.8] | 2.2 [2.1-2.2] | 5.1 [4.9-5.3] | 6.0 [5.9-6.0] |
| | 4 | 3.0 [3.0-3.1] | 2.9 [2.9-3.0] | 3.0 [2.9-3.0] | 2.3 [2.3-2.4] | 5.1 [5.0-5.2] | 6.4 [6.3-7.2] |
| | 16 | 8.3 [8.2-8.6] | 7.7 [7.5-7.9] | 7.8 [7.6-8.0] | 7.3 [7.3-8.1] | 9.4 [9.4-9.7] | 10.6 [10.2-10.7] |
| 4x | alone | 3.4 [3.4-3.5] | 3.5 [3.4-3.6] | 3.7 [3.6-3.7] | 2.2 [2.2-2.2] | 4.4 [4.3-4.4] | 7.3 [7.3-7.4] |
| | 1 | 3.7 [3.7-3.7] | 3.5 [3.5-3.6] | 3.6 [3.5-3.7] | 2.5 [2.4-2.5] | 4.8 [4.8-4.9] | 5.7 [5.7-5.8] |
| | 4 | 4.1 [4.1-4.2] | 4.1 [4.1-4.2] | 4.4 [4.1-4.8] | 2.7 [2.6-2.8] | 5.3 [5.2-5.4] | 6.2 [6.1-6.3] |
| | 16 | 10.9 [10.6-10.9] | 10.6 [10.3-10.6] | 10.9 [10.8-11.3] | 9.0 [8.4-9.0] | 12.1 [12.0-12.3] | 13.2 [13.2-13.9] |

"Alone" is 30 s of the load after each build, before the sweep.

## All points

`scripts/summarize_mixed.py` over the nine result files; `sweep` is `ef_search` for hnsw and the rescore multiplier for native (0 = calibrated), `scan_frac` 0 is native's calibrated probe count.

<details><summary>Full table</summary>

| run | system | sweep | scan_frac | clients | repeats | recall | search p95 ms | search p99 ms | QPS | OLTP p99 ms | update p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mixed_split_load1x | pg_pinecone_native | load alone | - | - | 3 | - | - | - | - | 2.7 [2.7-2.7] | 2.1 [2.0-2.2] |
| mixed_split_load1x | pg_pinecone_native | 0 | 0 | 1 | 3 | 0.963 [0.953-0.972] | 1.97 [1.93-1.98] | 2.15 [2.08-2.20] | 698 [665-709] | 2.9 [2.9-3.0] | 2.3 [2.2-2.3] |
| mixed_split_load1x | pg_pinecone_native | 0 | 0 | 4 | 3 | 0.963 [0.953-0.972] | 2.29 [2.16-2.44] | 2.62 [2.58-2.72] | 2744 [2596-2808] | 3.2 [3.2-3.3] | 2.7 [2.6-4.6] |
| mixed_split_load1x | pg_pinecone_native | 0 | 0 | 16 | 3 | 0.963 [0.953-0.972] | 3.20 [3.14-3.45] | 3.89 [3.83-3.91] | 7005 [6728-7086] | 8.5 [8.5-9.3] | 10.5 [7.4-11.2] |
| mixed_split_load1x | pg_pinecone_native | 0 | 0.025 | 1 | 3 | 0.984 [0.984-0.986] | 2.15 [2.05-2.20] | 2.44 [2.36-2.52] | 586 [580-603] | 2.8 [2.7-2.8] | 2.2 [2.1-2.2] |
| mixed_split_load1x | pg_pinecone_native | 0 | 0.025 | 4 | 3 | 0.984 [0.984-0.986] | 2.71 [2.60-2.82] | 3.24 [2.90-3.36] | 2287 [2279-2295] | 3.0 [3.0-3.1] | 2.3 [2.3-2.4] |
| mixed_split_load1x | pg_pinecone_native | 0 | 0.025 | 16 | 3 | 0.984 [0.984-0.986] | 3.64 [3.53-3.69] | 4.24 [4.17-4.43] | 5891 [5866-5912] | 8.3 [8.2-8.6] | 7.3 [7.3-8.1] |
| mixed_split_load1x | pgvector_fp16_expression | load alone | - | - | 3 | - | - | - | - | 2.7 [2.6-2.7] | 4.4 [4.4-4.5] |
| mixed_split_load1x | pgvector_fp16_expression | 80 | - | 1 | 3 | 0.951 [0.946-0.953] | 2.78 [2.75-2.84] | 3.51 [3.51-3.58] | 558 [552-566] | 2.9 [2.9-3.0] | 5.2 [5.1-5.5] |
| mixed_split_load1x | pgvector_fp16_expression | 80 | - | 4 | 3 | 0.951 [0.946-0.953] | 3.35 [3.35-3.55] | 4.08 [3.82-4.13] | 2257 [2251-2266] | 3.3 [3.3-3.3] | 5.7 [5.3-6.2] |
| mixed_split_load1x | pgvector_fp16_expression | 80 | - | 16 | 3 | 0.951 [0.946-0.953] | 5.31 [5.08-5.44] | 6.30 [6.14-6.63] | 7034 [6871-7057] | 7.9 [7.8-9.0] | 10.4 [8.5-11.5] |
| mixed_split_load1x | pgvector_fp16_expression | 160 | - | 1 | 3 | 0.977 [0.973-0.979] | 4.24 [4.23-4.29] | 4.72 [4.62-4.76] | 355 [354-364] | 2.7 [2.7-2.7] | 5.1 [4.9-5.3] |
| mixed_split_load1x | pgvector_fp16_expression | 160 | - | 4 | 3 | 0.977 [0.973-0.979] | 4.39 [4.19-4.55] | 4.86 [4.85-5.31] | 1459 [1459-1476] | 2.9 [2.9-3.0] | 5.1 [5.0-5.2] |
| mixed_split_load1x | pgvector_fp16_expression | 160 | - | 16 | 3 | 0.977 [0.973-0.979] | 6.28 [6.24-6.68] | 7.82 [7.75-8.28] | 4479 [4439-4492] | 7.7 [7.5-7.9] | 9.4 [9.4-9.7] |
| mixed_split_load1x | pgvector_fp16_expression | 320 | - | 1 | 3 | 0.992 [0.990-0.994] | 6.88 [6.63-6.88] | 7.51 [7.33-7.66] | 221 [220-224] | 2.7 [2.7-2.8] | 4.9 [4.7-5.1] |
| mixed_split_load1x | pgvector_fp16_expression | 320 | - | 4 | 3 | 0.992 [0.990-0.994] | 6.79 [6.79-7.24] | 7.39 [7.30-8.03] | 894 [883-897] | 2.9 [2.9-3.0] | 5.5 [4.9-5.7] |
| mixed_split_load1x | pgvector_fp16_expression | 320 | - | 16 | 3 | 0.992 [0.990-0.994] | 9.62 [9.35-10.10] | 11.48 [11.44-11.91] | 2672 [2548-2691] | 8.5 [7.7-8.8] | 13.8 [12.6-14.4] |
| mixed_split_load1x | pgvector_hnsw | load alone | - | - | 3 | - | - | - | - | 2.7 [2.7-2.8] | 7.3 [6.7-7.4] |
| mixed_split_load1x | pgvector_hnsw | 80 | - | 1 | 3 | 0.950 [0.949-0.958] | 3.21 [3.05-3.28] | 4.01 [3.90-4.10] | 537 [522-544] | 2.9 [2.8-2.9] | 6.1 [5.9-6.4] |
| mixed_split_load1x | pgvector_hnsw | 80 | - | 4 | 3 | 0.950 [0.949-0.958] | 4.16 [4.14-4.18] | 4.89 [4.74-4.90] | 2127 [2086-2140] | 3.1 [3.1-3.3] | 6.7 [6.4-6.9] |
| mixed_split_load1x | pgvector_hnsw | 80 | - | 16 | 3 | 0.950 [0.949-0.958] | 6.72 [6.55-6.96] | 8.41 [8.01-8.70] | 6506 [6252-6590] | 8.1 [8.1-8.5] | 11.3 [10.1-11.4] |
| mixed_split_load1x | pgvector_hnsw | 160 | - | 1 | 3 | 0.978 [0.975-0.981] | 4.58 [4.51-4.58] | 5.17 [5.06-5.39] | 334 [331-344] | 2.8 [2.8-2.8] | 6.0 [5.9-6.0] |
| mixed_split_load1x | pgvector_hnsw | 160 | - | 4 | 3 | 0.978 [0.975-0.981] | 5.42 [5.20-5.54] | 5.97 [5.91-6.78] | 1334 [1329-1349] | 3.0 [2.9-3.0] | 6.4 [6.3-7.2] |
| mixed_split_load1x | pgvector_hnsw | 160 | - | 16 | 3 | 0.978 [0.975-0.981] | 7.96 [7.90-8.31] | 9.40 [9.05-9.62] | 4040 [3958-4076] | 7.8 [7.6-8.0] | 10.6 [10.2-10.7] |
| mixed_split_load4x | pg_pinecone_native | load alone | - | - | 3 | - | - | - | - | 3.4 [3.4-3.5] | 2.2 [2.2-2.2] |
| mixed_split_load4x | pg_pinecone_native | 0 | 0 | 1 | 3 | 0.942 [0.938-0.944] | 2.00 [1.97-2.04] | 2.44 [2.39-2.64] | 710 [708-724] | 3.9 [3.9-4.0] | 2.4 [2.4-2.5] |
| mixed_split_load4x | pg_pinecone_native | 0 | 0 | 4 | 3 | 0.942 [0.938-0.944] | 2.45 [2.26-2.57] | 3.06 [2.81-3.06] | 2673 [2608-2723] | 4.7 [4.7-4.9] | 3.1 [3.0-3.2] |
| mixed_split_load4x | pg_pinecone_native | 0 | 0 | 16 | 3 | 0.942 [0.938-0.944] | 3.48 [3.43-3.53] | 4.49 [4.43-5.01] | 6973 [6830-7111] | 10.9 [10.8-11.1] | 8.8 [8.6-8.9] |
| mixed_split_load4x | pg_pinecone_native | 0 | 0.025 | 1 | 3 | 0.983 [0.979-0.985] | 2.50 [2.28-2.53] | 2.94 [2.92-2.96] | 562 [543-566] | 3.7 [3.7-3.7] | 2.5 [2.4-2.5] |
| mixed_split_load4x | pg_pinecone_native | 0 | 0.025 | 4 | 3 | 0.983 [0.979-0.985] | 2.95 [2.90-2.98] | 3.59 [3.47-3.79] | 2091 [2068-2130] | 4.1 [4.1-4.2] | 2.7 [2.6-2.8] |
| mixed_split_load4x | pg_pinecone_native | 0 | 0.025 | 16 | 3 | 0.983 [0.979-0.985] | 4.76 [4.28-4.81] | 6.64 [6.50-6.66] | 5478 [5458-5484] | 10.9 [10.6-10.9] | 9.0 [8.4-9.0] |
| mixed_split_load4x | pgvector_fp16_expression | load alone | - | - | 3 | - | - | - | - | 3.5 [3.4-3.6] | 4.4 [4.3-4.4] |
| mixed_split_load4x | pgvector_fp16_expression | 80 | - | 1 | 3 | 0.949 [0.949-0.951] | 2.90 [2.90-2.93] | 3.50 [3.48-3.64] | 543 [536-546] | 4.1 [4.0-4.2] | 4.7 [4.6-5.2] |
| mixed_split_load4x | pgvector_fp16_expression | 80 | - | 4 | 3 | 0.949 [0.949-0.951] | 3.53 [3.51-3.70] | 4.07 [4.04-4.40] | 2120 [2107-2133] | 4.8 [4.4-4.9] | 5.6 [5.5-5.9] |
| mixed_split_load4x | pgvector_fp16_expression | 80 | - | 16 | 3 | 0.949 [0.949-0.951] | 6.08 [6.06-6.18] | 7.83 [7.53-8.12] | 6545 [6534-6568] | 10.2 [10.2-10.6] | 10.9 [10.7-10.9] |
| mixed_split_load4x | pgvector_fp16_expression | 160 | - | 1 | 3 | 0.975 [0.974-0.977] | 4.47 [4.41-4.48] | 5.09 [5.04-5.51] | 350 [348-353] | 3.5 [3.5-3.6] | 4.8 [4.8-4.9] |
| mixed_split_load4x | pgvector_fp16_expression | 160 | - | 4 | 3 | 0.975 [0.974-0.977] | 4.87 [4.87-4.94] | 5.84 [5.51-5.94] | 1362 [1354-1369] | 4.1 [4.1-4.2] | 5.3 [5.2-5.4] |
| mixed_split_load4x | pgvector_fp16_expression | 160 | - | 16 | 3 | 0.975 [0.974-0.977] | 8.14 [7.77-8.18] | 11.03 [10.16-11.18] | 4077 [4070-4145] | 10.6 [10.3-10.6] | 12.1 [12.0-12.3] |
| mixed_split_load4x | pgvector_fp16_expression | 320 | - | 1 | 3 | 0.991 [0.990-0.992] | 6.94 [6.79-7.03] | 7.96 [7.59-8.19] | 219 [208-220] | 3.6 [3.5-3.6] | 4.7 [4.7-5.1] |
| mixed_split_load4x | pgvector_fp16_expression | 320 | - | 4 | 3 | 0.991 [0.990-0.992] | 7.49 [7.25-7.59] | 8.44 [8.05-8.67] | 835 [822-845] | 3.9 [3.9-4.0] | 5.5 [5.4-5.6] |
| mixed_split_load4x | pgvector_fp16_expression | 320 | - | 16 | 3 | 0.991 [0.990-0.992] | 12.66 [11.99-13.13] | 15.48 [15.01-16.24] | 2389 [2388-2425] | 12.0 [11.5-12.4] | 16.1 [16.1-17.0] |
| mixed_split_load4x | pgvector_hnsw | load alone | - | - | 3 | - | - | - | - | 3.7 [3.6-3.7] | 7.3 [7.3-7.4] |
| mixed_split_load4x | pgvector_hnsw | 80 | - | 1 | 3 | 0.953 [0.946-0.954] | 3.30 [3.25-3.47] | 4.19 [4.15-4.30] | 520 [506-520] | 3.9 [3.9-4.0] | 5.8 [5.8-6.1] |
| mixed_split_load4x | pgvector_hnsw | 80 | - | 4 | 3 | 0.953 [0.946-0.954] | 4.45 [4.43-4.51] | 5.37 [5.03-5.58] | 1988 [1973-2009] | 4.4 [4.4-4.6] | 6.5 [6.5-6.5] |
| mixed_split_load4x | pgvector_hnsw | 80 | - | 16 | 3 | 0.953 [0.946-0.954] | 7.54 [7.45-7.55] | 9.37 [9.09-9.72] | 6016 [5982-6066] | 10.5 [10.2-10.7] | 12.2 [11.9-12.9] |
| mixed_split_load4x | pgvector_hnsw | 160 | - | 1 | 3 | 0.975 [0.975-0.977] | 4.91 [4.56-4.93] | 5.61 [5.12-5.79] | 321 [315-332] | 3.6 [3.5-3.7] | 5.7 [5.7-5.8] |
| mixed_split_load4x | pgvector_hnsw | 160 | - | 4 | 3 | 0.975 [0.975-0.977] | 5.89 [5.65-6.25] | 7.04 [7.02-7.41] | 1243 [1241-1275] | 4.4 [4.1-4.8] | 6.2 [6.1-6.3] |
| mixed_split_load4x | pgvector_hnsw | 160 | - | 16 | 3 | 0.975 [0.975-0.977] | 9.76 [9.49-10.33] | 12.74 [12.65-13.40] | 3701 [3696-3729] | 10.9 [10.8-11.3] | 13.2 [13.2-13.9] |
| mixed_split_none | pg_pinecone_native | 0 | 0 | 1 | 3 | 0.958 [0.958-0.958] | 1.78 [1.77-1.79] | 1.97 [1.91-2.04] | 721 [710-722] | - | - |
| mixed_split_none | pg_pinecone_native | 0 | 0 | 4 | 3 | 0.958 [0.958-0.958] | 2.08 [2.03-2.18] | 2.34 [2.31-2.44] | 2798 [2788-2833] | - | - |
| mixed_split_none | pg_pinecone_native | 0 | 0 | 16 | 3 | 0.958 [0.958-0.958] | 3.17 [3.16-3.22] | 3.45 [3.42-3.57] | 7100 [7073-7124] | - | - |
| mixed_split_none | pg_pinecone_native | 0 | 0.025 | 1 | 3 | 0.983 [0.983-0.983] | 1.94 [1.88-2.06] | 2.12 [2.02-2.20] | 594 [593-612] | - | - |
| mixed_split_none | pg_pinecone_native | 0 | 0.025 | 4 | 3 | 0.983 [0.983-0.983] | 2.62 [2.49-2.81] | 2.80 [2.76-3.24] | 2371 [2278-2372] | - | - |
| mixed_split_none | pg_pinecone_native | 0 | 0.025 | 16 | 3 | 0.983 [0.983-0.983] | 3.56 [3.55-3.60] | 3.91 [3.76-3.94] | 5990 [5968-6065] | - | - |
| mixed_split_none | pgvector_fp16_expression | 80 | - | 1 | 3 | 0.955 [0.954-0.955] | 2.79 [2.68-2.83] | 3.38 [3.13-3.43] | 553 [549-570] | - | - |
| mixed_split_none | pgvector_fp16_expression | 80 | - | 4 | 3 | 0.955 [0.954-0.955] | 3.27 [3.25-3.36] | 3.80 [3.75-3.84] | 2265 [2251-2311] | - | - |
| mixed_split_none | pgvector_fp16_expression | 80 | - | 16 | 3 | 0.955 [0.954-0.955] | 5.27 [5.19-5.28] | 6.05 [6.04-6.08] | 7230 [7190-7337] | - | - |
| mixed_split_none | pgvector_fp16_expression | 160 | - | 1 | 3 | 0.978 [0.978-0.979] | 4.07 [3.99-4.15] | 4.41 [4.37-4.62] | 372 [367-375] | - | - |
| mixed_split_none | pgvector_fp16_expression | 160 | - | 4 | 3 | 0.978 [0.978-0.979] | 4.19 [4.15-4.28] | 4.84 [4.75-4.94] | 1492 [1491-1513] | - | - |
| mixed_split_none | pgvector_fp16_expression | 160 | - | 16 | 3 | 0.978 [0.978-0.979] | 6.02 [6.01-6.06] | 6.97 [6.74-7.04] | 4620 [4552-4672] | - | - |
| mixed_split_none | pgvector_fp16_expression | 320 | - | 1 | 3 | 0.991 [0.990-0.993] | 6.54 [6.43-6.85] | 7.13 [7.10-7.53] | 229 [221-230] | - | - |
| mixed_split_none | pgvector_fp16_expression | 320 | - | 4 | 3 | 0.991 [0.990-0.993] | 6.60 [6.55-6.60] | 7.20 [7.19-7.24] | 920 [900-920] | - | - |
| mixed_split_none | pgvector_fp16_expression | 320 | - | 16 | 3 | 0.991 [0.990-0.993] | 8.92 [8.63-9.16] | 9.97 [9.69-10.14] | 2749 [2714-2802] | - | - |
| mixed_split_none | pgvector_hnsw | 80 | - | 1 | 3 | 0.955 [0.954-0.956] | 3.18 [3.15-3.18] | 4.00 [3.67-4.02] | 547 [545-550] | - | - |
| mixed_split_none | pgvector_hnsw | 80 | - | 4 | 3 | 0.955 [0.954-0.956] | 4.09 [3.92-4.15] | 4.76 [4.64-4.77] | 2166 [2146-2173] | - | - |
| mixed_split_none | pgvector_hnsw | 80 | - | 16 | 3 | 0.955 [0.954-0.956] | 6.39 [6.33-6.40] | 7.36 [7.21-7.54] | 6651 [6637-6697] | - | - |
| mixed_split_none | pgvector_hnsw | 160 | - | 1 | 3 | 0.979 [0.975-0.980] | 4.60 [4.51-4.67] | 5.09 [4.96-5.37] | 340 [338-341] | - | - |
| mixed_split_none | pgvector_hnsw | 160 | - | 4 | 3 | 0.979 [0.975-0.980] | 5.12 [5.03-5.17] | 5.96 [5.88-6.55] | 1370 [1355-1382] | - | - |
| mixed_split_none | pgvector_hnsw | 160 | - | 16 | 3 | 0.979 [0.975-0.980] | 7.75 [7.57-7.98] | 8.97 [8.94-9.40] | 4181 [4143-4190] | - | - |

</details>

## Not verified

- Peak build RSS on this setup (the harness cannot sample a backend on another box).
- An FP16 heap (`storage_type: halfvec`): the load writes FP32 vectors, so `background_load` refuses it.
- Native above recall 0.985 and FP32 hnsw above `ef_search` 160 under load.
- Other instance types, filtered queries, k = 100, real inserts and deletes, runs longer than a sweep, an index larger than memory under load.
- Why OLTP alone reads lower than the 0.13.0 run (PostgreSQL 17.12 against 17.11, another pair of hosts).
