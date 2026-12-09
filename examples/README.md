# Examples

Short, runnable examples. Each SQL file creates its own tables and drops them at the end, so it
can be re-run.

The error handling in the Python and TypeScript apps needs pg_pinecone 0.15.0 or later: 0.14.0 reports
`XX000` with the hint in the message.

| File | Shows | Needs a key? |
|---|---|---|
| [01-quickstart.sql](01-quickstart.sql) | Native index, kNN query, `EXPLAIN` | no |
| [02-filtered-search.sql](02-filtered-search.sql) | Which filters are pushed into the search | no |
| [03-switch-engine.sql](03-switch-engine.sql) | pgvector, native, remote with the same query | remote part |
| [04-hybrid-search.sql](04-hybrid-search.sql) | Full-text + vector search fused by RRF | remote part |
| [05-partitioned.sql](05-partitioned.sql) | `partition_column` per tenant | remote part |
| [06-troubleshoot.sql](06-troubleshoot.sql) | `doctor()`, `status()`, scan stats, reading errors | no |
| [python/](python/) | psycopg 3 app: search, hybrid, error handling | no |
| [typescript/](typescript/) | node-postgres app: same | no |

## Run

```bash
psql -v ON_ERROR_STOP=1 -f examples/01-quickstart.sql
```

Needs `CREATE EXTENSION vector` and `pg_pinecone` (superuser). Steps that need Pinecone sit
behind a psql `\if :{?PINECONE_API_KEY}` guard and are skipped unless you pass
`-v PINECONE_API_KEY=pcsk_...` (remote also needs `shared_preload_libraries = 'pg_pinecone'`).

CI runs every SQL file keyless (`scripts/run-examples.sh`) and type-checks `python/` and
`typescript/`, so they stay in step with the code.

See [docs/reference.md](../docs/reference.md) and [docs/runbook.md](../docs/runbook.md).
