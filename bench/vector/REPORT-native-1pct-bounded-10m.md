# Vector benchmark: the 1 % key in mode H, and bounded native builds, at wiki_dpr 10M on 0.15.0 (2026-12-14)

*One AWS box (`r6id.4xlarge`, 16 vCPU, 123.8 GiB), PostgreSQL 17.12, pgvector 0.8.7, **pg_pinecone 0.15.0 release tarball**
(pg17, sha256 `892bcb14...5040`, build attestation verified), wiki_dpr 10M x 768d (dataset `real_bb037a694f880840`, as
`REPORT-wikidpr-10m-0.15.md`), L2, k = 10, 500 held-out out-of-region queries (the exact scan 50), one session.
`configs/native_1pct_10m.yaml` and `configs/native_bounded_10m.yaml`, `box/run-i157.sh` (internal issue 157). The same session
reran `local_10m_0.15.yaml` on the release: see `REPORT-wikidpr-10m-0.15.md`, build E. Box facts:
`box/settings-2026-12-14-i157.json`; recipe: `box/README.md`, "Internal issue 157". The runs record harness `d13b7bf`, this
branch's 9cf61d9 before its rebase onto c88c58d: `bench/vector/harness` and `bench/vector/configs` are the same trees in both,
and `box` differs only by the settings JSON, written after the runs.*

## Verdict

1. **The 1 % key's recall is set by the lists probed, not the pool.** Realized selectivity 1.04 %, so with
   `pinecone.mode_l_threshold` at its 0.01 default it runs mode H. The default filtered ramp, `min(0.5, 16 / sqrt(n_lists))`,
   probes 900 of 3,163 lists (0.285) and reads recall@10 **0.943**. At each `scan_fraction` recall is identical for every pool
   (200 to 2,000 rows) and both `iterative_scan` modes.
2. **0.95 needs about 0.31 of the lists; 0.35 reads 0.968 at 67 ms.** 0.5 reads 0.986 at 92 ms. Each step costs about
   0.05 to 0.06 ms per list probed.
3. **The default pool is larger than this key needs.** `rescore_multiplier` 2 (200 rows) reads the same recall as the
   mode-H default of 1,000 and is 4 to 5 ms faster at every fraction; 20 (2,000 rows) is 7 to 9.5 ms slower than 200.
4. **The exact routes are about 6x slower.** Mode L (threshold 0.03, the 0.11.0 route) reads 1.000 at 383 ms; the exact
   sequential scan 1.000 at 380 ms.
5. **A bounded build's centroids are as good as an in-memory build's.** On one table and one box, swept over the same
   `scan_fraction` values, the two read the same recall at every point (within 0.004), at the same latency. The bounded build
   calibrated to 57 lists (0.989) against 68 (0.990), in 1.6 GB of private memory against 32.5 GB.
6. **`target_recall` works on the bounded path.** At 0.99 the bounded build calibrated to 243 lists and read 0.998.

## The 1 % key, mode H

`pg_pinecone_native_1pct`, built with `filter_column = filt_correlated_0010_eq` (546 s, 1,306 MB). Lists probed and rows
rescored are means from `pinecone.last_scan_stats()`. Fastest of the two `iterative_scan` modes per cell; recall is the same in
both.

| `scan_fraction` | Lists | recall@10 | p50 at pool 200 | p50 at pool 1,000 (default) | p50 at pool 2,000 |
|---|---|---|---|---|---|
| 0.1 | 317 | 0.779 | 20.5 ms | 25.1 ms | 27.6 ms |
| 0.2 | 633 | 0.898 | 39.8 ms | 44.0 ms | 48.3 ms |
| **0 (the ramp)** | **900** | **0.943** | 55.8 ms | **60.0 ms** | 64.4 ms |
| **0.35** | **1,108** | **0.968** | **66.7 ms** | 71.2 ms | 76.2 ms |
| 0.5 | 1,582 | 0.986 | 92.6 ms | 98.0 ms | 101.2 ms |

p99 is within 4 to 6 ms of p50 at every point. A pool of 1,000 rescores 914 to 1,000 rows a query and a pool of 200 rescores
188 to 200, for the same answer: the neighbours a query can reach are in the lists it probes, and 200 rows already hold them.

## The 1 % key, exact routes

| Route | recall@10 | p50 | p99 |
|---|---|---|---|
| Mode L (`pg_pinecone_native_1pct_mode_l`, threshold 0.03) | 1.000 | 383.1 ms | 389.0 ms |
| Exact sequential scan (50 queries) | 1.000 | 380.1 ms | 390.6 ms |
| Mode H at 0.35 (for comparison) | 0.968 | 66.7 ms | 70.5 ms |

## Bounded against in-memory, one table

`configs/native_bounded_10m.yaml` on one loaded table: an in-memory build, then two bounded builds in a 48 GB cgroup (budget
24 GB, floats 31 GB), the cap lifted before the queries (`before_measure` hook), at the default target and at
`target_recall = 0.99`. Unfiltered, `rescore_multiplier` 0, recall@10 and p50.

| `scan_fraction` | In memory | Bounded | Bounded, `target_recall` 0.99 |
|---|---|---|---|
| 0 (calibrated default) | 0.990 (68 lists) | 0.989 (57 lists) | 0.998 (243 lists) |
| 0.0076 | 0.967 @ 3.69 ms | 0.971 @ 3.74 ms | 0.971 @ 3.60 ms |
| 0.0116 | 0.981 @ 4.59 ms | 0.980 @ 4.66 ms | 0.980 @ 4.52 ms |
| 0.0156 | 0.987 @ 5.91 ms | 0.987 @ 5.70 ms | 0.987 @ 5.62 ms |
| 0.0246 | 0.993 @ 8.06 ms | 0.992 @ 8.38 ms | 0.992 @ 8.01 ms |
| 0.0366 | 0.995 @ 11.11 ms | 0.995 @ 11.28 ms | 0.995 @ 11.27 ms |
| 0.0496 | 0.997 @ 14.51 ms | 0.997 @ 14.69 ms | 0.997 @ 14.73 ms |
| 0.0746 | 0.998 @ 21.32 ms | 0.998 @ 20.95 ms | 0.998 @ 21.09 ms |
| 0.0996 | 0.998 @ 27.54 ms | 0.998 @ 27.20 ms | 0.998 @ 27.46 ms |

The calibrated default point is each sweep's first, read cold (13.6 to 22.3 ms); the later points are warm. The two bounded
indexes differ only in their calibrated default: the target does not change the sample or the centroids.

| Build | Phases (s) | `RssAnon` after scan, peak | ps RSS peak | Build |
|---|---|---|---|---|
| In memory | scan 64.2 / kmeans 43.9 / assign 431.1 / calibrate 6.1 / write 2.7 | 30.90, 32.51 GB | 51.1 GB | 550 s |
| Bounded | sample 44.8 / kmeans 43.9 / scan 515.1 / calibrate 1.2 / write 2.9 | 0.46, 1.57 GB | 20.2 GB | 608 s |
| Bounded, `target_recall` 0.99 | sample 40.0 / kmeans 44.0 / scan 508.2 / calibrate 1.5 / write 2.8 | 0.46, 1.58 GB | 20.2 GB | 597 s |

## Not verified

- A 1 % key at other table sizes: whether the ramp falls short at 1M, 5M or 50M.
- Uncorrelated keys, and keys between 1 % and 3 % at 10M.
- More than one session, and concurrency above 1.
- Mode H's pool below 200 rows, and `iterative_scan` past its first batch (a `LIMIT` above 10).
