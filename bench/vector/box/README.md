# Box for the vector benchmark (pg_pinecone 0.10.0)

One `r6id.4xlarge` (16 vCPU, 128 GB, 950 GB NVMe instance store) on Ubuntu 24.04 x86_64 in us-east-1 with PGDG Postgres 17 (18 on demand) and pgvector, the
pg_pinecone release tarball and this harness on the same machine. The scripts in this directory provision it (`provision.sh`, `user-data.sh`,
`postgresql.bench.conf`), upload the committed harness (`upload.sh`), run steps detached (`step.sh`, `step-run.sh`) and tear it down (`teardown.sh`).
The resolved facts of each session (AMI, kernel, versions, settings, checksums) are in `BOX-2026-10-16-halfvec.md`, `BOX-2026-10-22-hvfilt.md` and
`BOX-2026-10-22-overram.md` with their `settings-*.json`; the sessions below say which one to follow.

## Run it again

Needs the AWS CLI v2 logged in (`aws sso login`) with `AWS_PROFILE` set, `BOX_OWNER` (the Owner tag), and `jq`. The Pinecone-backed phases also need a file `ee.env` holding
`PINECONE_API_KEY=...` (never committed, never printed) and spend real money: the harness tallies every request and stops at 6M write units, 1M read units or $40 (`harness/remote.py`).

```
curl -fsSLO https://github.com/pinecone-io/pg_pinecone/releases/download/v0.10.0/pg_pinecone-0.10.0-pg17-linux-x86_64.tar.gz
export AWS_PROFILE=<profile> BOX_OWNER=<you> BOX_DATE=<date> BOX_JSON=$HOME/.pg_pinecone-bench/box-<date>.json
bench/vector/box/provision.sh                                # key pair, security group (SSH from this IP only), instance
EE_ENV=/path/to/ee.env TARBALL=$PWD/pg_pinecone-0.10.0-pg17-linux-x86_64.tar.gz bench/vector/box/upload.sh
source bench/vector/box/conn.sh && bssh                      # a shell on the box
```

On the box (`B=~/pg_pinecone/bench`; every long step detached with `vector/box/step.sh <name> <command>`, log `/data/logs/<name>.log`, state `/data/state/step-<name>.json`):

```
$B/vector/box/install-pg_pinecone.sh                         # sha256-checked, into the PGDG directories
$B/vector/box/setup-box.sh                                   # env file, venv, key file mode, sar
$B/vector/box/step.sh data   $B/vector/box/phase.sh data     # wiki_dpr: 5.3 GB of shards, 3.4 GB npz, sha256 list
$B/vector/box/step.sh prep   $B/vector/box/phase.sh prep     # k-means and ground-truth caches of every config, no Postgres
$B/vector/box/step.sh smoke  $B/vector/box/phase.sh smoke    # 5k-row rehearsal of the Pinecone lane
```

`phase.sh` phases (finished ones leave `/data/state/done-<phase>` and are skipped when the chain is started again):

| Phase | What | Pinecone |
|---|---|---|
| `local_1m`, `c1`, `c2`, `ext`, `ext_model` | leg A: `local_1m_0.10.yaml`, `residual-c1-0.10.yaml`, `residual-c2-0.10.yaml`, `residual-ext-0.10.yaml`, `residual-ext-model.yaml` (its mode-L system alone) | no |
| `remote_1m_build`, `remote_1m`, `remote_filtered` | `remote_1m.yaml` (build, then measure) and `remote_filtered_keep.yaml` on the same index | one 1M-row index |
| `lane_am_build`, `lane_am`, `lane_topk_build`, `lane_topk` | the two 100k lane configs | two 100k-row indexes |
| `partition_build`, `partition` | `remote_partition.yaml`, 100 tenants on 500k rows | one index, 100 namespaces |
| `cost_prep`, `cost_smoke`, `cost_1m` | `native_cost_selectivity_wikidpr.yaml` (planner vs forced L/H native scan per key fraction; PostgreSQL 18 after `pg18_install`) and its rehearsal `smoke-native-cost.yaml` | no |
| `cleanup` | `pc_indexes.py delete-all --yes`: every index whose name contains `pg-pinecone-bench-vec` | deletes |

A `*_build` phase loads the table, creates the index, waits for the backfill and the gate and stops, leaving the cluster under `/data/cl/pgdata-<name>` and the index in place; the matching measure phase reuses both (`run.py --stage measure`). Backfills take hours at the default worker settings, so the build phases run beside leg A (a backfill is network-bound and uses well under one core); the measure phases run after it.

## Kernel microbench

The kernel microbench (Hamming over the native sketches, 1-bit code x 4-bit query planes in scalar, AVX2 and AVX-512, record-major and 64-code blocks, read roofline, core-frequency probe) needs only a Rust toolchain (`phase.sh tools` installs one; the VM has no PMU, so `perf` runs with `-e cpu-clock`):

```
cd bench/vector/kernels && cargo run --release -- --cpu 3
```

## Cohere residual cells

`residual-cohere-c1.yaml` and `residual-cohere-c2.yaml` on the box recipe above (Cohere wikipedia-22-12 1M, cosine), PostgreSQL 18 (copy the pg18 tarball as in the filtered halfvec session below), no Pinecone, no key file. `data_cohere` downloads the HDF5 and converts it (needs `h5py`, in `requirements.txt`).

```
$S cohere $P pg18_install data_cohere residual_cohere_c1_prep residual_cohere_c1 residual_cohere_c2_prep residual_cohere_c2
```

(`S=$B/vector/box/step.sh`, `P=$B/vector/box/phase.sh`.) Teardown as below.

## Halfvec session

`configs/halfvec_1m.yaml` (pgvector FP16 arms against FP32 hnsw and native) on the box recipe above, no Pinecone, no key file. Its native arms measure **pg_pinecone built from main** on the box, not the release tarball: the tarball is still uploaded and installed only because `upload.sh` and `setup-box.sh` expect one, and `hv_install` replaces it. The pg_pinecone commit is the `origin/main` uploaded below, stamped at run time in `/data/state/pg_pinecone-build.txt` (commit and library sha256); the run itself stamps `pg_pinecone_extversion` 0.10.0. Copy both into the session's facts file, and run `settings.py <label>` and copy `/data/state`, `/data/logs` and `/data/raw` off the box (check them) before `teardown.sh`: the 2026-10-16 session lost its state and logs (`BOX-2026-10-16-halfvec.md`, Gaps). Results: `../REPORT-halfvec.md`.

```
export BOX_DATE=<date>-halfvec BOX_JSON=$HOME/.pg_pinecone-bench/box-<date>-halfvec.json BOX_OWNER=<you> AWS_PROFILE=<profile>
bench/vector/box/provision.sh
TARBALL=$PWD/pg_pinecone-0.10.0-pg17-linux-x86_64.tar.gz bench/vector/box/upload.sh
git fetch origin && SRC_SHA=$(git rev-parse origin/main) && source bench/vector/box/conn.sh
git archive --format=tar --prefix=pg_pinecone-src/ "$SRC_SHA" Cargo.toml Cargo.lock pg_pinecone pg_pinecone-client \
    | bssh "rm -rf ~/pg_pinecone-src && tar -x -C ~ && echo $SRC_SHA > ~/pg_pinecone-src/COMMIT"
```

On the box (`B=~/pg_pinecone/bench`, `S=$B/vector/box/step.sh`, `P=$B/vector/box/phase.sh`): `$B/vector/box/install-pg_pinecone.sh`, `$B/vector/box/setup-box.sh`, then

```
$S hvinstall $P hv_install         # rustup, cargo-pgrx 0.19.5 (the workspace pin) under its own --root, pg_pinecone from ~/pg_pinecone-src into the PGDG Postgres 17
$S data $P data                    # wiki_dpr, as above
$S hvprep $P hv_prep               # k-means, FP32 and FP16-rounded ground truth (same dataset key as local_1m)
$S hvsmoke $P hv_smoke             # smoke-halfvec-native.yaml: every arm kind of hv_1m at 50k rows on the main build
$S hv1m $P hv_1m                   # halfvec_1m.yaml: 2.5 to 3 h, an estimate
```

`hv_install` builds with `RUSTFLAGS='-C target-cpu=x86-64-v3'`, as the release tarballs are. Nothing else runs beside `hv_1m`. Teardown as below.

## Filtered halfvec session

`configs/halfvec_filtered_1m_0.10.yaml` (the 1% and 10% filtered cells of the 0.10.0 release with pgvector's FP16 expression index added) on PostgreSQL 18 with the 0.10.0 tarballs, no Pinecone, no key file. Facts: `BOX-2026-10-22-hvfilt.md`; results: `../REPORT-halfvec-filtered.md`.

```
for pg in 17 18; do curl -fsSLO https://github.com/pinecone-io/pg_pinecone/releases/download/v0.10.0/pg_pinecone-0.10.0-pg$pg-linux-x86_64.tar.gz; done
export BOX_DATE=<date>-hvfilt BOX_JSON=$HOME/.pg_pinecone-bench/box-<date>-hvfilt.json BOX_OWNER=<you> AWS_PROFILE=<profile>
bench/vector/box/provision.sh
TARBALL=$PWD/pg_pinecone-0.10.0-pg17-linux-x86_64.tar.gz bench/vector/box/upload.sh
source bench/vector/box/conn.sh && bscp pg_pinecone-0.10.0-pg18-linux-x86_64.tar.gz ubuntu@$BOX_IP:
```

On the box: `$B/vector/box/install-pg_pinecone.sh`, `$B/vector/box/setup-box.sh`, then `$S hvf $P data pg18_install hvf_prep hvf_smoke hvf_1m` (about 40 min), `BOX_LABEL=<date>-hvfilt $P settings`; copy `/var/bench/{raw,logs,state}` off and check them before `teardown.sh`.

## Over-RAM session

`configs/overram_1m.yaml` against the PostgreSQL 17 unit of `overram-pg.sh` (cgroup v2, no swap), uncapped and at 4G, with the 0.10.0 pg17 tarball, no Pinecone. The harness's `hooks` lower the unit's `MemoryMax` after each index build and lift it after the sweep. Facts: `BOX-2026-10-22-overram.md`; results: `../REPORT-overram.md`.

As the filtered halfvec session, with the pg17 tarball only, then on the box: `$S setup bash -c "$B/vector/box/install-pg_pinecone.sh && $B/vector/box/setup-box.sh"` (detached: `setup-box.sh` leaves `sar` running), `$S ovr $P data overram_prep overram_smoke overram_1m` (about 25 min), `BOX_LABEL=<date>-overram $P settings`; copy off and check before `teardown.sh`.

## Mixed-load session

`configs/mixed_1m.yaml` on the harness's own PostgreSQL 17 (durability and autovacuum back on), with the 0.13.0 pg17 tarball (`PG_PINECONE_VERSION=0.13.0`), no Pinecone: no load, then 500 TPS of OLTP plus 50 vector updates/s, then 4x that (`harness/load.py`). As the over-RAM session, then `$S mixed $P data mixed_prep mixed_smoke mixed_1m`, `BOX_LABEL=<date>-mixed $P settings`; copy off and check before `teardown.sh`.

The run of `../REPORT-mixed.md` puts the harness on its own box: provision a second one with `INSTANCE_TYPE=c6id.8xlarge` (it needs an instance-store NVMe), allow its security group to the server's on TCP 55434, start the server with `box/mixed-pg.sh start <client private IP>/32`, then on the client `echo "export MIXED_PG_HOST=<server private IP>" >> ~/.bench-env` and `$S split $P data mixed_prep mixed_split_smoke mixed_split` (about 1 h with the download). `MIXED_CONFIG=configs/mixed_1m_halfvec.yaml` adds pgvector's FP16 hnsw arm (the run of `../REPORT-mixed-0.14.md`). `BOX_LABEL=<date>-split-client $P settings` writes to `/data/raw`. Revoke the cross-group rule before `teardown.sh`, or the server's group cannot be deleted. A run killed mid-sweep can leave a backend on the server that blocks the next run's `DROP DATABASE` until it finishes.

## Native build-memory A/B

The gate of the native build-memory stack (pinecone-io/pg_pinecone #67 to #74, internal issues 148, 149 and 151): build A
is `origin/main`, build B the top of the stack, both pg17 from source, no Pinecone, no key file. Configs
`ab_native_{1m,5m,10m}.yaml`. Each size loads its table once and runs A, B, A on it (`--reuse`), so the A-A spread is the
noise floor; 10M runs A and B for the `DEBUG1` build-phase line (time and `RssAnon` per phase), then B in a 48G cgroup
(the bounded path), then the cold and warm `sum(vector_dims(embedding))` over the 10M table.

```
curl -fsSLO https://github.com/pinecone-io/pg_pinecone/releases/download/v0.14.0/pg_pinecone-0.14.0-pg17-linux-x86_64.tar.gz
export BOX_DATE=<date>-ab BOX_JSON=$HOME/.pg_pinecone-bench/box-<date>-ab.json BOX_OWNER=<you> AWS_PROFILE=<profile>
bench/vector/box/provision.sh
TARBALL=$PWD/pg_pinecone-0.14.0-pg17-linux-x86_64.tar.gz bench/vector/box/upload.sh
git fetch origin && bench/vector/box/upload-ab-src.sh origin/main origin/aMahanna/native-build-bounded
```

On the box (`B=~/pg_pinecone/bench`, `S=$B/vector/box/step.sh`, `P=$B/vector/box/phase.sh`): `$B/vector/box/install-pg_pinecone.sh`,
`$B/vector/box/setup-box.sh`, then

```
$S ab $P ab_build data data_wikidpr10m ab_prep ab_1m ab_5m ab_10m ab_10m_bounded ab_vector_dims
```

`ab_build` writes both commits and library checksums to `/data/state/ab-builds.txt` and fails if their SQL differs;
`ab-in-use.txt` logs every swap. Read the results in `/data/raw/results` (`ab_native_<size>_{A1,B,A2}`, `ab_native_10m_{A,B,B_bounded}`):
build time, index size, the phase line in `build_notices`, recall@10 at the calibrated default (rescore 0, fraction 0.0),
p50/p99 at recall 0.95/0.99 and `pinecone.index_calibration`; and `/data/state/ab-vector-dims.txt`. Then
`BOX_LABEL=<date>-ab $P settings`, copy `/data/{raw,logs,state}` off and check them, and tear down as below.

## Internal issue 157: the 1 % key, bounded builds, and the 0.15.0 release at 10M

On the 0.15.0 release tarball (pg17), no Pinecone, no key file. `configs/native_1pct_10m.yaml` sweeps the 1 % key's pool
against `scan_fraction` in mode H, with a mode-L point and the exact scan. `configs/native_bounded_10m.yaml` sweeps one
`scan_fraction` grid on an in-memory build, a bounded build (48G cgroup, lifted before the queries) and a bounded build at
`target_recall` 0.99. `configs/local_10m_0.15.yaml` reruns the report's run on the release.

```
curl -fsSLO https://github.com/pinecone-io/pg_pinecone/releases/download/v0.15.0/pg_pinecone-0.15.0-pg17-linux-x86_64.tar.gz
export BOX_DATE=<date>-i157 BOX_JSON=$HOME/.pg_pinecone-bench/box-<date>-i157.json BOX_OWNER=<you> AWS_PROFILE=<profile>
bench/vector/box/provision.sh
TARBALL=$PWD/pg_pinecone-0.15.0-pg17-linux-x86_64.tar.gz bench/vector/box/upload.sh
```

On the box: `PG_PINECONE_VERSION=0.15.0 $B/vector/box/install-pg_pinecone.sh`, `$B/vector/box/setup-box.sh`, then
`BOX_LABEL=<date>-i157 $S i157 $B/vector/box/run-i157.sh`. The chain powers the box off 20 minutes after it ends. Copy
`/var/bench/{raw,logs,state}` off (`/data/raw` and the rest are symlinks into it), then tear down as below.

## Internal issue 155: bulk append into an indexed table

`bulk_append.py` with `configs/bulk_append_1m.yaml`, on the 0.15.0 release tarball (pg17), no Pinecone. Per system (native,
FP32 hnsw, FP16 hnsw): load the first 1M rows of the wiki_dpr 10M artifact, build, measure, and keep the database as a template.
Each cell starts from a copy of it: +10 % by COPY or batched INSERT, alone or beside a 4-client search load; +100 % by COPY,
alone, beside the load, and skewed (rows nearest 10 of 64 base rows); and drop, +100 %, build again. Each records rows/s, WAL
bytes per row, heap and index growth, recall (and native `pinecone.index_drift`); native REINDEXes after the +100 % cells.
Durability overrides restore fsync and full-page writes so the WAL compares with a production table's. Results go to
`/data/raw/results` (`bulk_append_1m_<time>.json`, `.partial.json` while it runs).

As the issue 157 session, with `run-i155.sh`: on the box, `PG_PINECONE_VERSION=0.15.0 $B/vector/box/install-pg_pinecone.sh`,
`$B/vector/box/setup-box.sh`, then `BOX_LABEL=<date>-i155 $S i155 $B/vector/box/run-i155.sh`. It powers the box off 20 minutes
after it ends.

## Teardown

```
$VENV/bin/python $B/vector/box/pc_indexes.py delete-all --yes     # then it lists: must print []
bench/vector/box/teardown.sh                                     # terminate, key pair, security group, leftovers listing
```

## Notes

- `/data` is the instance store: its contents are gone after a stop. Logs, state and raw results sit on the EBS root (`/data/logs`, `/data/state`, `/data/raw` are links); the clusters are on the NVMe.
- The AM names its Pinecone index `pv-<schema>-<table>` and offers no way to change it, so the tables are named `pg_pinecone_bench_vec_*` and every cleanup and listing check matches the substring `pg-pinecone-bench-vec`. The trigger lane takes an `index_name`: `pg-pinecone-bench-vec-lane-topk`.
- Postgres settings: `pg/tuned.linux-aws.conf` (memory, planner and `jit` as `postgresql.bench.conf`; durability traded for speed and autovacuum off as the harness always does); remote configs lower `shared_buffers` to 4 GB because several clusters run at once.
