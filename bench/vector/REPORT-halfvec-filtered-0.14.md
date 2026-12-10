# Vector benchmark: pgvector halfvec (FP16) in the filtered cells, against FP32 hnsw and pg_pinecone 0.14.0 (2026-12-10)

*One AWS box (`r6id.4xlarge`), PostgreSQL 17.12, pgvector 0.8.7, **pg_pinecone 0.14.0 release tarball** (pg17, sha256 `e87ce06e...6364`), wiki_dpr 1M x 768d, L2, 500 held-out queries. `configs/halfvec_filtered_1m_0.14.yaml`: the 1% and 10% correlated cells of [REPORT-halfvec-filtered.md](REPORT-halfvec-filtered.md) (FP32 hnsw, pgvector's FP16 expression index, native, exact) with native's `mode_l_threshold` left at the engine default, 0.01 since 0.14.0. 28 min, every point valid, harness `637f8c8`. The box of [REPORT-mixed-0.14.md](REPORT-mixed-0.14.md), after that run: `box/settings-2026-12-10-split-server.json`.*

## Verdict

1. **Neither hnsw reaches recall 0.95 for out-of-region queries; native does, at the engine defaults.** At the 1% key FP32 tops out at 0.926 and FP16 at 0.925 (`ef_search` 160); native reads 0.981. At the 10% key FP32 reads 0.918 and FP16 0.920; native reads 1.000.
2. **At the 1% key native is also about 5 times faster, and its p99 is 14 to 15 times shorter.** One client: native p50 / p99 11.6 / 15.0 ms, FP32 hnsw 56.7 / 226.6 ms, FP16 53.2 / 209.2 ms. The exact scan is 43.0 ms.
3. **At the 10% key hnsw has the faster median, native the shorter tail and the full recall.** One client: native 13.9 / 18.1 ms p50 / p99, FP32 hnsw 4.6 / 25.9 ms, FP16 4.3 / 24.7 ms. The exact scan is 156 ms.
4. **FP16 changes nothing filtered, as at 0.10.0.** At the same `ef_search` its recall is within 0.006 of FP32's in every cell, and its p99 is 3 to 10% lower out of region.
5. **0.14.0's lower threshold leaves both keys in mode H, as the pinned 0.10.0 run had them.** Realized selectivity is 1.02% and 10.10%, both over 0.01. Native's recall matches that run (0.981 and 1.000); p50 is 11.6 and 13.9 ms at its calibrated pool, 9.1 and 12.0 ms at `rescore_multiplier` 2, against 8.3 and 12.3 ms then (PostgreSQL 18.6, another host). The mode is inferred from the threshold; the run did not record scan stats.
6. **In region, hnsw does well:** recall 0.975 to 0.990 at `ef_search` 160 and p50 2.5 to 3.1 ms; native reads 1.000 at 9.0 to 16.4 ms p50.
7. **Cost:** with [REPORT-mixed-0.14.md](REPORT-mixed-0.14.md), AWS about $6: the server 2.5 h, the client 1.75 h; no Pinecone.

## Filtered cells: out-of-region queries, one client

hnsw uses `iterative_scan = relaxed_order` with the `auto` scan budget; native uses `auto` with its calibrated pool (`rescore_multiplier` 0). Best hnsw point of the `ef_search` 40 / 80 / 160 sweep by recall.

| Filter | System | Recall | p50 ms | p95 ms | p99 ms | QPS |
|---|---|---|---|---|---|---|
| 1% | native | 0.981 | 11.6 | 14.3 | 15.0 | 88 |
| | FP16 hnsw, ef 160 | 0.925 | 53.2 | 171.7 | 209.2 | 16 |
| | FP32 hnsw, ef 160 | 0.926 | 56.7 | 180.3 | 226.6 | 15 |
| | exact seqscan | 1.000 | 43.0 | 44.1 | 44.5 | 24 |
| 10% | native | 1.000 | 13.9 | 17.0 | 18.1 | 70 |
| | FP16 hnsw, ef 160 | 0.920 | 4.3 | 18.1 | 24.7 | 155 |
| | FP32 hnsw, ef 160 | 0.918 | 4.6 | 19.2 | 25.9 | 148 |
| | exact seqscan | 1.000 | 156.4 | 158.9 | 159.6 | 6 |

Eight clients, same points: at 1% native 0.981 at 11.5 / 18.6 ms p50 / p99 and 691 QPS, FP16 57.2 / 236.9 ms and 117 QPS, FP32 63.1 / 254.2 ms and 108 QPS; at 10% native 1.000 at 14.7 / 24.6 ms and 558 QPS, FP16 5.0 / 29.1 ms and 1,132 QPS, FP32 5.3 / 28.7 ms and 1,064 QPS.

## Sweeps, out of region, one client

| Filter | System | Point | Recall | p50 ms | p99 ms |
|---|---|---|---|---|---|
| 1% | FP32 hnsw | ef 40 / 80 / 160 | 0.920 / 0.922 / 0.926 | 57.5 / 58.2 / 56.7 | 228.4 / 230.5 / 226.6 |
| | FP16 hnsw | ef 40 / 80 / 160 | 0.919 / 0.921 / 0.925 | 54.7 / 51.7 / 53.2 | 217.3 / 208.5 / 209.2 |
| | native, `auto` | pool 0 / 2 / 4 | 0.981 | 11.6 / 9.1 / 10.5 | 15.0 / 10.7 / 12.7 |
| | native, `relaxed_order` | pool 0 / 2 / 4 | 0.981 | 14.0 / 9.1 / 10.2 | 15.8 / 11.7 / 13.0 |
| 10% | FP32 hnsw | ef 40 / 80 / 160 | 0.894 / 0.905 / 0.918 | 3.9 / 4.3 / 4.6 | 25.9 / 25.6 / 25.9 |
| | FP16 hnsw | ef 40 / 80 / 160 | 0.895 / 0.905 / 0.920 | 3.7 / 3.9 / 4.3 | 24.4 / 24.9 / 24.7 |
| | native, `auto` | pool 0 / 2 / 4 | 1.000 | 13.9 / 12.0 / 12.3 | 18.1 / 13.6 / 14.5 |
| | native, `relaxed_order` | pool 0 / 2 / 4 | 1.000 | 16.6 / 12.6 / 13.8 | 18.5 / 14.8 / 16.1 |

"Pool" is `rescore_multiplier`; 0 is the calibrated pool (100 rows, 13 lists probed unfiltered; calibration recall 0.976).

## Build and size

| System | Build s | Index MB |
|---|---|---|
| FP32 hnsw (m 16, ef_construction 64) | 60 | 4,094 |
| FP16 hnsw, expression index | 53 | 2,047 |
| native, 1% key | 44 | 136 |
| native, 10% key | 43 | 136 |

A native index holds one filter column, so the run builds one per key; one hnsw index serves both.

## Not verified

- The mode native picked per query (scan stats were not recorded; point 5 infers it from the threshold).
- Keys between 0.5% and 1%, where 0.14.0 keeps the exact filter-first scan (mode L).
- `ef_search` above 160, repeats, PostgreSQL 18, 10M rows.
