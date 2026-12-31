#!/usr/bin/env bash
# What works when pg_pinecone is installed but not in shared_preload_libraries, so no background worker runs
# (docs/runbook.md#without-preload). On a scratch cluster against the fake Pinecone (scripts/upgrade/fake_pinecone),
# with the extension already installed in <pg_config>'s Postgres:
#   works: pgvector and native engines; promote(.., sync_mode => 'sync') writes and topk
#   needs the worker: async promote, remote engine and track_docs queue (NO WORKER); flush returns false
#   pinecone.drain delivers the async and remote-engine queues from the session; track_docs still waits
#   doctor(remote => false) warns about the preload and fails the worker check
# Usage: scripts/no-preload-drill.sh [pg_config]. KEEP=1 keeps the work dir. On PostgreSQL 18+, STAGE=<dir> loads
# the extension from a `cargo pgrx package` tree instead (extension_control_path), leaving the install dirs alone.
set -euo pipefail
PG_CONFIG="${1:-$(command -v pg_config)}"
BINDIR="$("$PG_CONFIG" --bindir)"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
unset PINECONE_API_KEY
WORK="$(mktemp -d /tmp/pg_pinecone-no-preload.XXXXXX)"; PGDATA="$WORK/data"; SOCK="$WORK/sock"; mkdir -p "$SOCK"
read -r FAKE_PORT PG_PORT <<< "$(python3 -c '
import socket
while True:
    a, b = socket.socket(), socket.socket()
    a.bind(("127.0.0.1", 0)); b.bind(("127.0.0.1", 0))
    try:
        socket.socket().bind(("127.0.0.1", a.getsockname()[1] + 1))
    except (OSError, OverflowError):
        continue
    print(a.getsockname()[1], b.getsockname()[1]); break')"
FAKE_URL="http://127.0.0.1:$FAKE_PORT"; FAKE_CTL="http://127.0.0.1:$((FAKE_PORT + 1))"; fake_pid=""
cleanup() {
  s=$?; set +e
  [ -f "$PGDATA/postmaster.pid" ] && "$BINDIR/pg_ctl" -D "$PGDATA" -m fast -w stop >/dev/null
  [ -n "$fake_pid" ] && kill "$fake_pid" 2>/dev/null
  [ "$s" -ne 0 ] && tail -n 30 "$WORK/postgres.log" >&2 && echo "work dir kept: $WORK" >&2
  [ "$s" -eq 0 ] && [ "${KEEP:-0}" != 1 ] && rm -rf "$WORK"
  exit $s
}
trap cleanup EXIT
pass() { echo "PASS: $*"; }
fail() { echo "FAIL: $*" >&2; exit 1; }
sql() { "$BINDIR/psql" -h "$SOCK" -p "$PG_PORT" -U postgres -d postgres -X -q -At -v ON_ERROR_STOP=1 "$@"; }
expect() { local got; got="$(sql -c "$2")"; [ "$got" = "$3" ] || fail "$1: got '$got', want '$3'"; pass "$1"; }

PYTHONDONTWRITEBYTECODE=1 python3 "$REPO_ROOT/scripts/upgrade/fake_pinecone/fake_pinecone.py" "$FAKE_PORT" > "$WORK/fake.log" 2>&1 &
fake_pid=$!
disown "$fake_pid"
for _ in $(seq 50); do curl -s --max-time 2 "$FAKE_CTL/__state" >/dev/null && break; sleep 0.2; done
curl -s --max-time 2 "$FAKE_CTL/__state" >/dev/null || fail "the fake Pinecone did not start (see $WORK/fake.log)"

"$BINDIR/initdb" -D "$PGDATA" -U postgres -A trust -E UTF8 --locale=C --no-sync >/dev/null
printf "port = %s\nlisten_addresses = ''\nunix_socket_directories = '%s'\nfsync = off\n" "$PG_PORT" "$SOCK" >> "$PGDATA/postgresql.conf"
if [ -n "${STAGE:-}" ]; then
  printf "extension_control_path = '%s:\$system'\ndynamic_library_path = '%s:\$libdir'\n" \
    "$STAGE$("$PG_CONFIG" --sharedir)" "$STAGE$("$PG_CONFIG" --pkglibdir)" >> "$PGDATA/postgresql.conf"
fi
"$BINDIR/pg_ctl" -D "$PGDATA" -l "$WORK/postgres.log" -w -t 60 start >/dev/null

expect "pg_pinecone is not preloaded" "SELECT current_setting('shared_preload_libraries') NOT LIKE '%pg_pinecone%'" t
sql -c "CREATE EXTENSION vector" -c "CREATE EXTENSION pg_pinecone" \
    -c "SELECT pinecone.set_api_key('drill-key', '$FAKE_URL')" >/dev/null
sql >/dev/null <<'SQL'
CREATE TABLE hv (id bigint PRIMARY KEY, embedding vector(3));
CREATE TABLE nat (id bigint PRIMARY KEY, embedding vector(3));
CREATE TABLE syn (id bigint PRIMARY KEY, embedding vector(3));
CREATE TABLE asy (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO hv  SELECT g, ARRAY[g, g % 7, 1]::vector FROM generate_series(1, 50) g;
INSERT INTO nat SELECT * FROM hv;
INSERT INTO syn SELECT * FROM hv;
INSERT INTO asy SELECT * FROM hv;
SELECT pinecone.create_index('hv', 'embedding', engine => 'pgvector');
SELECT pinecone.create_index('nat', 'embedding');
INSERT INTO hv VALUES (51, '[-5,-5,-5]');
INSERT INTO nat VALUES (51, '[-5,-5,-5]');
SQL

nearest() { echo "SET enable_seqscan = off; SELECT id FROM $1 ORDER BY embedding <=> '[-5,-5,-5]' LIMIT 1"; }
# enable_seqscan = off still falls back to a seqscan when no index path exists, and row 51 is the
# seqscan's answer too: check the plan names the table's vector index.
served_by_index() {
  local index plan
  index="$(sql -c "SELECT indexname FROM pg_indexes WHERE tablename = '$1' AND indexname <> '$1_pkey'")"
  plan="$(sql -c "SET enable_seqscan = off; EXPLAIN (COSTS OFF) SELECT id FROM $1 ORDER BY embedding <=> '[-5,-5,-5]' LIMIT 1")"
  [ -n "$index" ] && grep -q "Index Scan using $index on $1" <<<"$plan" || fail "$2: plan does not use the index '$index': $plan"
  pass "$2"
}
served_by_index hv "pgvector engine: the query plan uses its index"
expect "pgvector engine serves a query and sees a row inserted after the build" "$(nearest hv)" 51
served_by_index nat "native engine: the query plan uses its index"
expect "native engine serves a query and sees a row inserted after the build" "$(nearest nat)" 51

sql >/dev/null <<'SQL'
SELECT pinecone.promote('syn', sync_mode => 'sync');
INSERT INTO syn VALUES (51, '[-5,-5,-5]');
UPDATE syn SET embedding = '[2,2,2]' WHERE id = 1;
DELETE FROM syn WHERE id = 2;
SQL
fake_matches() {
  local index
  index="$(sql -c "SELECT index_name FROM pinecone.status() WHERE table_name = 'public.$1'")"
  [ "$(curl -s "$FAKE_CTL/__dump?index=$index&kind=vec" | python3 -c 'import json,sys; print("\n".join(sorted(i for ids in json.load(sys.stdin).values() for i in ids)))')" \
    = "$(sql -c "SELECT id::text FROM $1" | sort)" ]
}
fake_matches syn || fail "sync promote: the fake's ids differ from the table's"
pass "sync promote: Pinecone holds exactly the table's ids after insert, update and delete, with no worker"
expect "sync promote: topk reads it back" "SELECT id FROM pinecone.topk('syn', ARRAY[-5,-5,-5]::real[], 1)" 51

sql -c "SELECT pinecone.promote('asy')" -c "INSERT INTO asy VALUES (51, '[-5,-5,-5]')" >/dev/null 2>&1
expect "async promote: writes queue with no worker" "SELECT queue_state FROM pinecone.status() WHERE table_name = 'public.asy'" "NO WORKER"
expect "async promote: flush gives up at once" "SELECT pinecone.flush('asy', 60000)" f

sql >/dev/null 2>&1 <<'SQL'
CREATE TABLE rem (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO rem SELECT * FROM hv;
SELECT pinecone.create_index('rem', 'embedding', engine => 'remote');
CREATE TABLE docs (id bigint PRIMARY KEY, body text);
INSERT INTO docs VALUES (1, 'hello world');
SELECT pinecone.track_docs('docs', '["body"]'::jsonb);
SQL
expect "remote engine: the build queues with no worker" "SELECT queue_state FROM pinecone.status() WHERE table_name = 'public.rem'" "NO WORKER"
expect "track_docs: the backfill queues with no worker" "SELECT docs_queue_state FROM pinecone.status() WHERE table_name = 'public.docs'" "NO WORKER"
expect "doctor: preload warns, worker fails" \
  "SELECT string_agg(check_name || '=' || status, ',' ORDER BY check_name) FROM pinecone.doctor(remote => false)
   WHERE check_name IN ('shared_preload_libraries', 'worker')" "shared_preload_libraries=warn,worker=fail"

sql -c "SELECT pinecone.drain('asy')" -c "SELECT pinecone.drain('rem')" >/dev/null
expect "drain: delivers the async queue from the session" "SELECT backlog FROM pinecone.status() WHERE table_name = 'public.asy'" 0
fake_matches asy || fail "drain: the fake's ids differ from the async table's"
pass "drain: Pinecone holds exactly the async table's ids"
expect "drain: finishes the remote engine's build, which then serves queries" "$(nearest rem)" 51
