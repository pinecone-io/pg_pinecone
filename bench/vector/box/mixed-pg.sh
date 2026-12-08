#!/usr/bin/env bash
# usage (on the server box): mixed-pg.sh start <client CIDR> | stop   (the Postgres 17 that phase.sh mixed_split reaches over TCP)
# The harness's tuned conf with durability and autovacuum on, as configs/mixed_1m.yaml sets them on its own instance.
set -euo pipefail
source "$HOME/.bench-env"
BIN=$PG_PINECONE_BENCH_PG/bin
PGDATA=$CL/pgdata-mixedsrv
PORT=55434
case ${1:-} in
    start)
        CIDR=${2:?client CIDR, e.g. 172.31.5.6/32}
        "$BIN/pg_ctl" -D "$PGDATA" -m fast stop 2> /dev/null || true
        rm -rf "$PGDATA"
        "$BIN/initdb" -D "$PGDATA" -A trust -E UTF8 --locale=C.UTF-8 > /dev/null
        { cat "$BENCH_TUNED_CONF"
          printf "\nfsync = on\nsynchronous_commit = on\nfull_page_writes = on\nwal_level = replica\nautovacuum = on\n"
          printf "port = %s\nlisten_addresses = '*'\nunix_socket_directories = '/tmp'\n" "$PORT"
        } >> "$PGDATA/postgresql.conf"
        echo "host all all $CIDR trust" >> "$PGDATA/pg_hba.conf"
        "$BIN/pg_ctl" -D "$PGDATA" -l "$CL/pgdata-mixedsrv.log" -w start
        ;;
    stop) "$BIN/pg_ctl" -D "$PGDATA" -m fast stop ;;
    *) echo "usage: $0 start <client CIDR> | stop" >&2; exit 2 ;;
esac
