# TypeScript example (node-postgres)

Vector and hybrid search over a native pg_pinecone index. No API key needed. Node 22.6+ (runs the
`.ts` file directly with `--experimental-strip-types`).

```bash
npm install
export DATABASE_URL=postgresql://localhost/postgres   # a superuser, for CREATE EXTENSION
npm start -- init                       # table rag_docs, 8 rows, native index
npm start -- search "vector search"
npm start -- hybrid "postgres full text"   # vector + Postgres full-text, fused by RRF
npm run typecheck
```

The embedding is a deterministic 64-d hashing trick so the example runs offline. Swap it for
`pinecone.embed()` or your model; vectors stay in the `vector(64)` column.

## Errors

Catch `DatabaseError` (from `pg`) and read the structured fields:

- `err.code` the SQLSTATE, e.g. `42704`
- `err.message` the message
- `err.hint` the fix, when there is one
- `err.detail` extra context

Try it: drop `engine => 'local'` from the `search_docs` call in `hybrid`. You get `SQLSTATE 42704`
with a HINT pointing at `engine => 'local'` and `field =>`. `SELECT * FROM pinecone.doctor()`
lists setup problems.
