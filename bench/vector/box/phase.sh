#!/usr/bin/env bash
# usage (on the box, detached through ./step.sh): phase.sh <phase>...
# phases: tools data prep smoke smoke_default smoke_tuned local_1m c1 c2 ext ext_model
#         remote_1m_build remote_1m remote_filtered lane_am_build lane_am lane_topk_build lane_topk partition_build partition cleanup
#         pg18_install   (PostgreSQL 18 and the pg18 tarball next to the 17 of user-data.sh)
#         data_cohere residual_cohere_c1_prep residual_cohere_c1 residual_cohere_c2_prep residual_cohere_c2   (residual cells on Cohere 1M, cosine; PostgreSQL 18 after pg18_install, no Pinecone)
#         hv_install hv_prep hv_smoke hv_1m   (the halfvec session: pg_pinecone built from main, no Pinecone, no key file)
#         hvf_prep hvf_smoke hvf_1m   (filtered halfvec: PostgreSQL 18 and the 0.10.0 pg18 tarball after pg18_install, no Pinecone)
#         hvf14_prep hvf14_smoke hvf14_1m   (the same on PostgreSQL 17 and 0.14.0, mode_l_threshold at its default)
#         cost_prep cost_smoke cost_1m   (native cost model vs filter selectivity: PostgreSQL 18 after pg18_install, no Pinecone)
#         overram_prep overram_smoke overram_1m   (search under a memory cap: box/overram-pg.sh, PostgreSQL 17, no Pinecone)
#         data_wikidpr10m local_10m_prep local_10m   (wiki_dpr 10M unfiltered and 1%/10% filtered: configs/local_10m.yaml)
#         mixed_prep mixed_smoke mixed_1m   (search under background OLTP and vector updates: configs/mixed_1m.yaml, PostgreSQL 17, no Pinecone)
#         mixed_split_smoke mixed_split   (the same from a client box against box/mixed-pg.sh on MIXED_PG_HOST; MIXED_REPEATS, default 3; MIXED_CONFIG, default configs/mixed_1m.yaml)
#         w10m_prep w10m   (configs/local_10m_0.15.yaml on build B of ab_build: internal issue 154)
#         i157_prep i157_confirm i157_1pct i157_bounded   (internal issue 157, on the installed release: PG_PINECONE_VERSION=0.15.0
#             install-pg_pinecone.sh first; no ab_build)
#         ab_build ab_prep ab_1m ab_5m ab_10m ab_10m_bounded ab_vector_dims   (native build-memory A/B: ~/pg_pinecone-src-A and -B
#             as box/README.md "Native build-memory A/B" says; A, B, A on one loaded table per size, no Pinecone)
#         append_prep append_smoke append_1m   (internal issue 155: bulk_append.py, configs/bulk_append_1m.yaml after
#             data_wikidpr10m, on the installed release; no Pinecone)
#         settings   (settings-<label>.json of the run; BOX_LABEL required)
# local_1m, c1, c2 and ext run the configs/*-0.10.yaml variants; remote_filtered keeps its index (remote_filtered_keep.yaml).
# No key sits in any environment: remote legs read it from the file $EE_ENV. Finished phases leave $STATE/done-<phase>.
set -euo pipefail
source "$HOME/.bench-env"
V=$HOME/pg_pinecone/bench/vector
cd "$V"
export BENCH_RESULTS_DIR=$RAW/results
PY=$VENV/bin/python
mkdir -p "$BENCH_RESULTS_DIR"

run() { local name=$1 cfg=$2; shift 2; env -u PINECONE_API_KEY "$PY" run.py --config "configs/$cfg.yaml" --data-dir "$CL/pgdata-$name" -v "$@"; }
split_pg() { echo "external_pg={host: ${MIXED_PG_HOST:?set MIXED_PG_HOST}, port: 55434, user: ubuntu, admin_dbname: postgres}"; }
run18() { PG_PINECONE_BENCH_PG=/usr/lib/postgresql/18 run "$@"; }

# Native build-memory A/B: two builds of pg_pinecone kept in ~/ab/<A|B>, swapped into the PGDG directory between runs.
ab_use() {
    local lib; lib=$("$PG_PINECONE_BENCH_PG/bin/pg_config" --pkglibdir)
    cp "$HOME/ab/$1/pg_pinecone.so" "$lib/pg_pinecone.so"
    echo "$(date '+%F %T') $1 $(sha256sum "$lib/pg_pinecone.so" | cut -d' ' -f1)" | tee -a "$STATE/ab-in-use.txt"
}
ab_run() { local name=$1 cfg=$2 tag=$3; shift 3; run "$name" "$cfg" --set "name=${cfg}_$tag" "$@"; }
ab_aba() { local name=$1 cfg=$2
    ab_use A; ab_run "$name" "$cfg" A1
    ab_use B; ab_run "$name" "$cfg" B --reuse
    ab_use A; ab_run "$name" "$cfg" A2 --reuse
}

phase() {
    case $1 in
        tools) "$V/box/tools.sh" ;;
        data)
            PY=$PY "$V/scripts/download-datasets.sh" wikidpr
            (cd "$PG_PINECONE_BENCH_DATA/vector/datasets_cache" && sha256sum wikidpr_shards/wiki_passages_{0..3} wikidpr_768d_1m.npz > "$STATE/data-sha256.txt")
            ;;
        prep)
            for c in local_1m_0.10 residual-c1-0.10 residual-c2-0.10 residual-ext-0.10 remote_1m remote_filtered_keep remote_partition remote_lanes_am_100k; do
                env -u PINECONE_API_KEY "$PY" run.py --config "configs/$c.yaml" --prep-only -v
            done
            ;;
        smoke) run smoke remote-smoke --allow-dirty ;;
        smoke_default) run smoke remote-smoke --allow-dirty --set postgres/pinecone.worker_naptime_ms=2000 ;;
        smoke_tuned) run smoke remote-smoke --allow-dirty --set postgres/pinecone.worker_naptime_ms=100 ;;
        local_1m) run local1m local_1m_0.10 ;;
        c1) run c1 residual-c1-0.10 ;;
        c2) run c2 residual-c2-0.10 ;;
        ext) run ext residual-ext-0.10 ;;
        ext_model) run extm residual-ext-model ;;
        remote_1m_build) run remote1m remote_1m --stage build ;;
        remote_1m) run remote1m remote_1m --stage measure ;;
        remote_filtered) run remote1m remote_filtered_keep --stage measure ;;
        lane_am_build) run laneam remote_lanes_am_100k --stage build ;;
        lane_am) run laneam remote_lanes_am_100k --stage measure ;;
        lane_topk_build) run lanetopk remote_lanes_topk_100k --stage build ;;
        lane_topk) run lanetopk remote_lanes_topk_100k --stage measure ;;
        partition_build) run part remote_partition --stage build ;;
        partition) run part remote_partition --stage measure ;;
        cleanup) "$PY" box/pc_indexes.py delete-all --yes ;;
        pg18_install) "$V/box/install-pg18.sh" ;;
        data_cohere)
            PY=$PY "$V/scripts/download-datasets.sh" cohere
            (cd "$PG_PINECONE_BENCH_DATA/vector/datasets_cache" && sha256sum cohere/cohere-wikipedia-22-12-1M-angular.hdf5 cohere_768d_1m.npz > "$STATE/data-cohere-sha256.txt")
            ;;
        residual_cohere_c1_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/residual-cohere-c1.yaml --prep-only -v ;;
        residual_cohere_c1) run18 rc1cohere residual-cohere-c1 ;;
        residual_cohere_c2_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/residual-cohere-c2.yaml --prep-only -v ;;
        residual_cohere_c2) run18 rc2cohere residual-cohere-c2 ;;
        hv_install)
            # pg_pinecone from main (~/pg_pinecone-src and its COMMIT, uploaded as box/README.md "Halfvec session" says) over the release
            # tarball: the workspace's cargo-pgrx pin under its own --root, x86-64-v3 as the release build; commit and sha256 to $STATE
            SRC=$HOME/pg_pinecone-src PGC=$PG_PINECONE_BENCH_PG/bin/pg_config
            PGRX=$(sed -n 's/^pgrx = "=\([0-9.]*\)".*/\1/p' "$SRC/pg_pinecone/Cargo.toml")
            CPGRX=$HOME/.cargo-pgrx-$PGRX/bin/cargo-pgrx
            sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 -y install clang libclang-dev libicu-dev pkg-config libssl-dev
            [ -x "$HOME/.cargo/bin/rustup" ] || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
            source "$HOME/.cargo/env"
            [ -x "$CPGRX" ] || cargo install cargo-pgrx --version "$PGRX" --locked --root "$HOME/.cargo-pgrx-$PGRX"
            "$CPGRX" pgrx init --pg17 "$PGC"
            sudo chown -R "$(whoami)" "$("$PGC" --pkglibdir)" "$("$PGC" --sharedir)/extension"
            (cd "$SRC/pg_pinecone" && RUSTFLAGS='-C target-cpu=x86-64-v3' "$CPGRX" pgrx install --release --pg-config "$PGC")
            echo "pg_pinecone $(cat "$SRC/COMMIT") $(sha256sum "$("$PGC" --pkglibdir)/pg_pinecone.so" | cut -d' ' -f1)" | tee "$STATE/pg_pinecone-build.txt"
            ;;
        hv_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/halfvec_1m.yaml --prep-only -v ;;
        hv_smoke) run hvsmoke smoke-halfvec-native ;;
        hv_1m) run hv1m halfvec_1m ;;
        hvf_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/halfvec_filtered_1m_0.10.yaml --prep-only -v ;;
        hvf_smoke) run18 hvfsmoke smoke-halfvec-filtered ;;
        hvf_1m) run18 hvf1m halfvec_filtered_1m_0.10 ;;
        hvf14_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/halfvec_filtered_1m_0.14.yaml --prep-only -v ;;
        hvf14_smoke) run hvf14smoke smoke-halfvec-filtered ;;
        hvf14_1m) run hvf14_1m halfvec_filtered_1m_0.14 ;;
        cost_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/native_cost_selectivity_wikidpr.yaml --prep-only -v ;;
        cost_smoke) run18 costsmoke smoke-native-cost ;;
        cost_1m) run18 cost1m native_cost_selectivity_wikidpr ;;
        overram_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/overram_1m.yaml --prep-only -v ;;
        overram_smoke) OVERRAM_SHARED_BUFFERS=64MB "$V/box/overram-pg.sh" start && env -u PINECONE_API_KEY "$PY" run.py --config configs/smoke-overram.yaml -v ;;
        overram_1m)
            for cap in infinity 4G; do
                "$V/box/overram-pg.sh" start
                OVERRAM_CAP=$cap env -u PINECONE_API_KEY "$PY" run.py --config configs/overram_1m.yaml --set "name=overram_1m_cap_$cap" -v
            done
            "$V/box/overram-pg.sh" stop
            ;;
        data_wikidpr10m)
            PY=$PY "$V/scripts/download-datasets.sh" wikidpr10m
            (cd "$PG_PINECONE_BENCH_DATA/vector/datasets_cache" && sha256sum wikidpr_768d_10m.vectors.npy wikidpr_768d_10m.npz > "$STATE/data-wikidpr10m-sha256.txt")
            ;;
        local_10m_prep) env -u PINECONE_API_KEY "$PY" run.py --config configs/local_10m.yaml --prep-only -v ;;
        local_10m) run local10m local_10m ;;
        mixed_prep) env -u PINECONE_API_KEY "$PY" run.py --config "${MIXED_CONFIG:-configs/mixed_1m.yaml}" --prep-only -v ;;
        mixed_smoke) run mixedsmoke smoke-mixed --set external_pg=null ;;
        mixed_1m)
            run mixed1m mixed_1m --set name=mixed_1m_none --set background_load=null
            run mixed1m mixed_1m --set name=mixed_1m_load1x
            run mixed1m mixed_1m --set name=mixed_1m_load4x --set background_load/oltp_tps=2000 --set background_load/oltp_clients=64 \
                --set background_load/vector_updates_per_sec=200 --set background_load/vector_writers=4
            ;;
        mixed_split_smoke) "$PY" run.py --config configs/smoke-mixed.yaml -v --set "$(split_pg)" ;;
        mixed_split)
            for r in $(seq 1 "${MIXED_REPEATS:-3}"); do
                "$PY" run.py --config "${MIXED_CONFIG:-configs/mixed_1m.yaml}" -v --set "$(split_pg)" --set name=mixed_split_r${r}_none --set background_load=null
                "$PY" run.py --config "${MIXED_CONFIG:-configs/mixed_1m.yaml}" -v --set "$(split_pg)" --set name=mixed_split_r${r}_load1x
                "$PY" run.py --config "${MIXED_CONFIG:-configs/mixed_1m.yaml}" -v --set "$(split_pg)" --set name=mixed_split_r${r}_load4x \
                    --set background_load/oltp_tps=2000 --set background_load/oltp_clients=64 \
                    --set background_load/vector_updates_per_sec=200 --set background_load/vector_writers=4
            done
            ;;
        ab_build)
            # Both trees with the workspace's cargo-pgrx pin and x86-64-v3, as hv_install; the generated SQL must hold the same
            # statements (the stack adds no SQL), so only the library is swapped between runs.
            PGC=$PG_PINECONE_BENCH_PG/bin/pg_config
            PGRX=$(sed -n 's/^pgrx = "=\([0-9.]*\)".*/\1/p' "$HOME/pg_pinecone-src-A/pg_pinecone/Cargo.toml")
            CPGRX=$HOME/.cargo-pgrx-$PGRX/bin/cargo-pgrx
            sudo DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=900 -y install clang libclang-dev libicu-dev pkg-config libssl-dev
            [ -x "$HOME/.cargo/bin/rustup" ] || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
            source "$HOME/.cargo/env"
            [ -x "$CPGRX" ] || cargo install cargo-pgrx --version "$PGRX" --locked --root "$HOME/.cargo-pgrx-$PGRX"
            "$CPGRX" pgrx init --pg17 "$PGC"
            sudo chown -R "$(whoami)" "$("$PGC" --pkglibdir)" "$("$PGC" --sharedir)/extension"
            : > "$STATE/ab-builds.txt"
            for v in A B; do
                SRC=$HOME/pg_pinecone-src-$v
                EXT=$("$PGC" --sharedir)/extension
                rm -f "$EXT"/pg_pinecone.control "$EXT"/pg_pinecone--*.sql    # so each copy below is this build's own set
                (cd "$SRC/pg_pinecone" && RUSTFLAGS='-C target-cpu=x86-64-v3' "$CPGRX" pgrx install --release --pg-config "$PGC")
                mkdir -p "$HOME/ab/$v"
                cp "$("$PGC" --pkglibdir)/pg_pinecone.so" "$HOME/ab/$v/"
                rm -f "$HOME/ab/$v"/*.sql "$HOME/ab/$v"/*.control
                cp "$EXT"/pg_pinecone.control "$EXT"/pg_pinecone--*.sql "$HOME/ab/$v/"
                echo "$v $(cat "$SRC/COMMIT") $(sha256sum "$HOME/ab/$v/pg_pinecone.so" | cut -d' ' -f1)" | tee -a "$STATE/ab-builds.txt"
            done
            # Same statements: pgrx orders entities by source location, so compare without comments, in sorted order.
            sql() { grep -vE '^[[:space:]]*--|^/\*|^[[:space:]]*$' "$1" | sort; }
            diff <(cd "$HOME/ab/A" && ls ./*.sql ./*.control) <(cd "$HOME/ab/B" && ls ./*.sql ./*.control)
            cmp "$HOME/ab/A/pg_pinecone.control" "$HOME/ab/B/pg_pinecone.control"
            for f in "$HOME"/ab/A/*.sql; do diff -q <(sql "$f") <(sql "$HOME/ab/B/$(basename "$f")"); done
            ;;
        w10m_prep) for c in ab_native_10m local_10m_0.15; do env -u PINECONE_API_KEY "$PY" run.py --config "configs/$c.yaml" --prep-only -v; done ;;
        w10m) ab_use B; run w10m local_10m_0.15 ;;
        i157_prep) for c in local_10m_0.15 native_1pct_10m native_bounded_10m; do env -u PINECONE_API_KEY "$PY" run.py --config "configs/$c.yaml" --prep-only -v; done ;;
        i157_confirm) run i157confirm local_10m_0.15 --set name=local_10m_0.15_release ;;
        i157_1pct) run i1571pct native_1pct_10m ;;
        i157_bounded)
            # In memory, then bounded (48G cgroup, budget 24 GB, floats 31 GB, lifted before the queries) at the default target
            # and at target_recall 0.99, on one table: the same scan_fraction grid for each.
            run i157bnd native_bounded_10m --set name=native_bounded_10m_in_memory
            for tr in default 0.99; do
                bp="{seed: 42}"; [ "$tr" = default ] || bp="{seed: 42, target_recall: $tr}"
                sudo systemctl stop i157-bounded.scope 2> /dev/null || true
                sudo systemctl reset-failed i157-bounded.scope 2> /dev/null || true
                sudo systemd-run --scope --unit=i157-bounded --quiet -p MemoryMax=48G --uid="$(id -u)" --gid="$(id -g)" \
                    env HOME="$HOME" PATH="$PATH" BENCH_RESULTS_DIR="$BENCH_RESULTS_DIR" PG_PINECONE_BENCH_PG="$PG_PINECONE_BENCH_PG" \
                    PG_PINECONE_BENCH_DATA="$PG_PINECONE_BENCH_DATA" BENCH_TUNED_CONF="$BENCH_TUNED_CONF" \
                    "$PY" run.py --config configs/native_bounded_10m.yaml --data-dir "$CL/pgdata-i157bnd" --reuse -v \
                    --set "name=native_bounded_10m_bounded_$tr" --set "systems/0/build_params=$bp" \
                    --set "hooks/before_measure=sudo systemctl set-property --runtime i157-bounded.scope MemoryMax=infinity"
            done
            ;;
        ab_prep) for c in ab_native_1m ab_native_5m ab_native_10m; do env -u PINECONE_API_KEY "$PY" run.py --config "configs/$c.yaml" --prep-only -v; done ;;
        ab_1m) ab_aba ab1m ab_native_1m ;;
        ab_5m) ab_aba ab5m ab_native_5m ;;
        ab_10m)
            ab_use A; ab_run ab10m ab_native_10m A
            ab_use B; ab_run ab10m ab_native_10m B --reuse
            ;;
        ab_10m_bounded)
            # B under a 48G cgroup v2 scope: budget 24 GB, below the 31 GB of floats, so the build takes the bounded path.
            # The cap is lifted before the queries, so they run from the same cache as the in-memory builds'.
            ab_use B
            # A run interrupted earlier can leave Postgres alive in the scope, which keeps the name taken.
            sudo systemctl stop ab-bounded.scope 2> /dev/null || true
            sudo systemctl reset-failed ab-bounded.scope 2> /dev/null || true
            sudo systemd-run --scope --unit=ab-bounded --quiet -p MemoryMax=48G --uid="$(id -u)" --gid="$(id -g)" \
                env HOME="$HOME" PATH="$PATH" BENCH_RESULTS_DIR="$BENCH_RESULTS_DIR" PG_PINECONE_BENCH_PG="$PG_PINECONE_BENCH_PG" \
                PG_PINECONE_BENCH_DATA="$PG_PINECONE_BENCH_DATA" BENCH_TUNED_CONF="$BENCH_TUNED_CONF" \
                "$PY" run.py --config configs/ab_native_10m.yaml --data-dir "$CL/pgdata-ab10m" --reuse -v --set name=ab_native_10m_B_bounded \
                --set "hooks/before_measure=sudo systemctl set-property --runtime ab-bounded.scope MemoryMax=infinity"
            ;;
        ab_vector_dims)
            # The cost of one more detoasting pass over the 10M table (a two-scan build would pay it): cold (caches dropped),
            # then warm. The cluster ab_10m left, on its own port.
            D=$CL/pgdata-ab10m PGB=$PG_PINECONE_BENCH_PG/bin
            q="\\timing on
SELECT sum(vector_dims(embedding)) FROM items;"
            "$PGB/pg_ctl" -D "$D" -m fast stop 2> /dev/null || true
            sync; echo 3 | sudo tee /proc/sys/vm/drop_caches > /dev/null
            "$PGB/pg_ctl" -D "$D" -l "$LOGS/ab-vector-dims-pg.log" -o "-p 55498 -c unix_socket_directories=/tmp" -w start
            for pass in cold warm; do
                echo "== $pass"; echo "$q" | "$PGB/psql" -h /tmp -p 55498 -U postgres -d bench -X
            done | tee "$STATE/ab-vector-dims.txt"
            "$PGB/pg_ctl" -D "$D" -m fast stop
            ;;
        append_prep) env -u PINECONE_API_KEY "$PY" bulk_append.py --config configs/bulk_append_1m.yaml --prep-only -v ;;
        append_smoke)
            # A 20k-row synthetic artifact for the rehearsal; no download.
            "$PY" -c "import numpy as np, json; r=np.random.default_rng(0); c=r.normal(size=(40,64)).astype(np.float32)*3
v=(c[r.integers(40,size=40000)]+r.normal(size=(40000,64))).astype(np.float32); q=(c[r.integers(40,size=50)]+r.normal(size=(50,64))).astype(np.float32)
np.savez('$PG_PINECONE_BENCH_DATA/vector/datasets_cache/smoke_bulk_append.npz', vectors=v, queries=q, warmup_pool=q[:10], query_bank=q, meta_json=np.array(json.dumps({'base_content_sha': 'smoke'})))"
            env -u PINECONE_API_KEY "$PY" bulk_append.py --config configs/smoke-bulk-append.yaml --data-dir "$CL/pgdata-appendsmoke" -v
            ;;
        append_1m) env -u PINECONE_API_KEY "$PY" bulk_append.py --config configs/bulk_append_1m.yaml --data-dir "$CL/pgdata-append1m" -v ;;
        settings) "$PY" "$V/box/settings.py" "${BOX_LABEL:?set BOX_LABEL}" ;;
        *) echo "unknown phase $1" >&2; return 2 ;;
    esac
}

for p in "$@"; do
    mark=$STATE/done-$p
    if [ -f "$mark" ]; then echo "== $p: done earlier, skipped"; continue; fi
    echo "== $(date '+%F %T') $p"
    phase "$p"
    date '+%F %T' > "$mark"
done
echo "== phase.sh finished: $*"
