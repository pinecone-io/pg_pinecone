#!/usr/bin/env bash
# usage: filter-span.sh <cluster data dir>   (a before_measure hook; the harness sets SYSTEM)
# Prints how many lists of the native index on items hold rows of its filter key (= 1), of how many, and the
# share of the key's rows that the fullest 1 %, 5 % and 10 % of ALL lists hold: JSON on one line.
set -euo pipefail
D=$1
port=$(sed -n 4p "$D/postmaster.pid"); sock=$(sed -n 5p "$D/postmaster.pid")
q() { "$PG_PINECONE_BENCH_PG/bin/psql" -h "$sock" -p "$port" -U postgres -d bench -XAtq -c "$1"; }
idx=$(q "SELECT i.indexrelid::regclass FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid
         JOIN pg_am a ON a.oid = c.relam WHERE i.indrelid = 'items'::regclass AND a.amname = 'pinecone'")
col=$(q "SELECT a.attname FROM pg_index i JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[1]
         WHERE i.indexrelid = '$idx'::regclass")
total=$(q "SELECT count(DISTINCT list_idx) FROM pinecone._debug_local_list_pages('$idx')")
q "WITH m AS (
     SELECT p.list_idx, count(*) AS n FROM pinecone._debug_local_list_pages('$idx') p,
       unnest(p.tids) t JOIN items it ON it.ctid = t::tid WHERE it.$col = 1 GROUP BY p.list_idx),
   r AS (SELECT n, row_number() OVER (ORDER BY n DESC) AS rk, count(*) OVER () AS lists, sum(n) OVER () AS rows FROM m)
   SELECT json_build_object('system', '$SYSTEM', 'index', '$idx', 'column', '$col',
     'lists_total', $total,
     'lists_with_key', max(lists), 'key_rows', max(rows),
     'share_in_top_1pct_lists', round(sum(n) FILTER (WHERE rk <= ceil($total * 0.01)) / max(rows), 3),
     'share_in_top_5pct_lists', round(sum(n) FILTER (WHERE rk <= ceil($total * 0.05)) / max(rows), 3),
     'share_in_top_10pct_lists', round(sum(n) FILTER (WHERE rk <= ceil($total * 0.10)) / max(rows), 3))
   FROM r"
