# Vector benchmark: pg_pinecone's native build-memory stack against pgvector HNSW (FP32 and FP16) on wiki_dpr 10M (2026-12-10)

*One AWS box (`r6id.4xlarge`, 16 vCPU, 123.8 GiB), PostgreSQL 17.12, pgvector 0.8.7, wiki_dpr 10M x 768d (the same base as
`REPORT-wikidpr-10m.md`, dataset `real_bb037a694f880840`), L2, k = 10, 500 held-out queries (the exact scan 50). pg_pinecone
built from source, pg17, x86-64-v3: **A** = `main` `512f31f`, **B** = the build-memory stack (pinecone-io/pg_pinecone #67 to
#74) at `eb550ba`, **C** = B plus its calibration fix `e520bd4`. C changes only the bounded path, so the in-memory numbers of B
are C's. `configs/local_10m_0.15.yaml` (`local_10m.yaml` plus an FP16 hnsw expression arm, `pinecone.mode_l_threshold` at its
0.01 default) ran on B; `configs/ab_native_10m.yaml` built A, B and the bounded builds on one loaded table. The 0.15.0 release
builds the same library if no other extension change lands before it. Box facts: `box/settings-2026-12-10-w10m.json`;
recipe: `box/README.md`, "Native build-memory A/B".*

## Verdict

1. **The native build holds half the memory and builds the same index.** A to B: private memory (`RssAnon`) after the scan
   62.65 GB to 30.90 GB, build 690 s to 685 s, same size (1,306 MB), calibration (68 lists, pool 100) and recall (0.990).
   The 31.75 GB was one detoasted copy per row, never freed.
2. **A build over its memory budget fits in 1.8 GB at the same recall.** In a 48 GB cgroup (budget 24 GB, floats 31 GB) C
   trained on a block sample and encoded the rows in one pass: peak `RssAnon` 1.77 GB, build 683 s, recall@10 0.990 at its
   calibrated default (49 lists, pool 200). B's bounded build drew its calibration queries from the k-means sample: it picked
   8 lists and read 0.888, below its 0.95 target. C draws them from blocks of their own.
3. **Unfiltered, native is ahead at recall 0.97 and above; FP16 halves HNSW's index and is between the two.** One session:
   near 0.97 native 4.3 ms (0.967), FP16 hnsw 4.8 ms (0.970), FP32 hnsw 5.6 ms (0.969); near 0.985 native 6.4 ms (0.987),
   FP16 7.8 ms (0.986), FP32 9.4 ms (0.985). Neither hnsw reaches 0.99 by `ef_search` 320; native reads 0.993 at 8.6 ms.
4. **The 1% key moved to mode H with the 0.01 default: ten times faster than 0.11.0's mode L, below 0.95 recall.** Native
   0.943 at 66 ms (0.11.0, mode L: 1.000 at 669 ms). The exact sequential scan is 385 ms; FP32 hnsw 0.855 at 479 ms, p99 3.1 s;
   FP16 0.848 at 356 ms, p99 2.4 s.
5. **The 10% key is unchanged: native 1.000 at 76 ms**, against hnsw's best 0.904 at 26 ms (p95 166 ms) and FP16's 0.905 at
   19 ms (p95 131 ms).
6. **Native builds in 11 minutes to 1.3 GB; FP32 hnsw takes 61 minutes to 41 GB, FP16 43 minutes to 20 GB.** Both hnsw graphs
   spilled out of `maintenance_work_mem` (8 GB).

## Build memory, one table

`ab_native_10m.yaml`, one sweep point (the calibrated default). Phase line: the `DEBUG1` `pg_pinecone: build phases:` line
(#66), `RssAnon` after each phase. ps RSS also counts `shared_buffers` pages the backend touched (16 GB here).

| Build | Phases (s): scan / kmeans / assign / calibrate / write | `RssAnon` after scan, peak | ps RSS peak | Lists / pool | recall@10 |
|---|---|---|---|---|---|
| A, `main`, in memory | 69.8 / 55.8 / 551.3 / 7.0 / 3.1 (690) | 62.65, 64.27 GB | 82.9 GB | 68 / 100 | 0.990 |
| B, in memory | 65.0 / 55.7 / 551.8 / 7.4 / 3.1 (685) | 30.90, 32.44 GB | 51.1 GB | 68 / 100 | 0.990 |
| B, bounded | sample 0.9 / kmeans 55.6 / scan 609.4 / 1.1 / 3.0 (670) | 0.39, 1.89 GB | 20.3 GB | 8 / 100 | **0.888** |
| C, bounded | sample 2.1 / kmeans 55.2 / scan 621.2 / 1.2 / 2.9 (683) | 0.39, 1.77 GB | 20.4 GB | 49 / 200 | 0.990 |

Assignment (nearest of 3,163 centroids for every row, then the RaBitQ code) is 80 % of a build; the heap scan is 10 %. One more
detoasting pass over the table, `SELECT sum(vector_dims(embedding))`, is 32.4 s cold and 15.6 s warm. The bounded build's
`scan` phase is the in-memory build's scan and assign together.

## Unfiltered, one session

Native sweeps `scan_fraction` at `rescore_multiplier` 0; hnsw sweeps `ef_search`. recall@10, p50.

| Target | native | FP16 hnsw | FP32 hnsw |
|---|---|---|---|
| 0.95 | 4.3 ms (cheapest point, 0.967) | 4.8 ms (0.970, `ef_search` 160) | 5.6 ms (0.969, 160) |
| 0.985 | 6.4 ms (0.987) | 7.8 ms (0.986, 320) | 9.4 ms (0.985, 320) |
| 0.99 | 8.6 ms (0.993) | not reached | not reached |

The calibrated default (68 lists) reads 0.990 at 8.9 ms. Four sessions near 0.97: native 4.4 ms / 895 QPS, FP16 4.4 ms / 961
QPS, FP32 4.3 ms / 993 QPS. An exact scan of all 10M rows is 15.2 s.

## Filtered, out-of-region, one session

Realized selectivity 1.04 % and 10.06 %. hnsw: one index per arm, `iterative_scan = relaxed_order`, the auto budget.

| Filter | native | FP16 hnsw | FP32 hnsw | exact (50 queries) |
|---|---|---|---|---|
| 1 % | 0.943 @ 66 ms, p99 71 ms (mode H, 914 rows rescored) | 0.848 @ 356 ms, p99 2.4 s | 0.855 @ 479 ms, p99 3.1 s | 1.000 @ 385 ms |
| 10 % | 1.000 @ 76 ms, p99 83 ms (mode H, `rescore_multiplier` 4) | 0.905 @ 19 ms, p95 131 ms | 0.904 @ 26 ms, p95 166 ms | 1.000 @ 1.7 s |

The 1 % key (1.04 %) is above the 0.01 threshold, so 0.14.0's default sends it to mode H. At 1M that change measured 0.976 at
worst; here the one point (pool 1,000, the ramp's lists) reads 0.943. A larger pool or `scan_fraction` was not swept.

## Build and size

| Index | Build | Size | ps RSS peak |
|---|---|---|---|
| native (unfiltered, 1 %, 10 %: three builds) | 684 / 673 / 673 s | 1,306 MB each | 51 GB |
| FP32 hnsw (m 16, ef_construction 64) | 3,672 s | 40,906 MB | 26 GB |
| FP16 hnsw expression index | 2,606 s | 20,453 MB | 26 GB |

## Not verified

- The 1 % key at more than one native point: its recall below 0.95 is one pool and the ramp's lists.
- A bounded build on more rows than fit in the box (it ran at 10M under a cgroup), and above 10M at all.
- A repeated A after B: the A-B latency differences at 10M (p50 16.7 against 9.0 ms at the default point) follow the cache
  order, not the build; the pages are the same.
- `STORAGE PLAIN` for the vector column, `ef_search` above 320, k other than 10.
