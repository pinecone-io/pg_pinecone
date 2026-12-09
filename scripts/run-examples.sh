#!/usr/bin/env bash
# Runs every examples/*.sql against the pg_pinecone installed in <pg_config>'s Postgres, keyless,
# on a scratch cluster (unix socket only). Usage: scripts/run-examples.sh [pg_config]. KEEP=1 keeps the work dir.
set -euo pipefail
PG_CONFIG="${1:-$(command -v pg_config)}"
BINDIR="$("$PG_CONFIG" --bindir)"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
unset PINECONE_API_KEY
WORK="$(mktemp -d /tmp/pg_pinecone-examples.XXXXXX)"; PGDATA="$WORK/data"; SOCK="$WORK/sock"; mkdir -p "$SOCK"
cleanup() { s=$?; set +e; [ -f "$PGDATA/postmaster.pid" ] && "$BINDIR/pg_ctl" -D "$PGDATA" -m fast -w stop >/dev/null; [ "${KEEP:-0}" = 1 ] || rm -rf "$WORK"; exit $s; }
trap cleanup EXIT
"$BINDIR/initdb" -D "$PGDATA" -U postgres -A trust -E UTF8 --locale=C --no-sync >/dev/null
printf "port = 54329\nlisten_addresses = ''\nunix_socket_directories = '%s'\nfsync = off\n" "$SOCK" >> "$PGDATA/postgresql.conf"
"$BINDIR/pg_ctl" -D "$PGDATA" -l "$WORK/postgres.log" -w -t 60 start >/dev/null
PSQL=("$BINDIR/psql" -h "$SOCK" -p 54329 -U postgres -X -q -v ON_ERROR_STOP=1 -P pager=off)
failed=0
for f in "$REPO_ROOT"/examples/*.sql; do
  name="$(basename "$f" .sql)"; db="ex_${name//-/_}"
  "${PSQL[@]}" -d postgres -c "CREATE DATABASE $db" >/dev/null
  if "${PSQL[@]}" -d "$db" -f "$f" > "$WORK/$name.log" 2>&1; then echo "PASS: $name"
  else echo "FAIL: $name"; tail -n 40 "$WORK/$name.log"; failed=1; fi
done
exit $failed
