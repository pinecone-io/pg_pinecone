# Python example (psycopg 3)

Vector and hybrid search over a native pg_pinecone index. No API key needed.

```bash
pip install -r requirements.txt
export DATABASE_URL=postgresql://localhost/postgres   # a superuser, for CREATE EXTENSION
python3 search.py init                # table rag_docs, 8 rows, native index
python3 search.py search "vector search"
python3 search.py hybrid "postgres full text"   # vector + Postgres full-text, fused by RRF
```

The embedding is a deterministic 64-d hashing trick so the example runs offline. Swap it for
`pinecone.embed()` or your model; vectors stay in the `vector(64)` column.

## Errors

Catch `psycopg.Error` and read the structured fields:

- `e.sqlstate` the SQLSTATE, e.g. `42704`
- `e.diag.message_primary` the message
- `e.diag.message_hint` the fix, when there is one
- `e.diag.message_detail` extra context

Try it: drop `engine => 'local'` from the `search_docs` call in `hybrid`. You get `SQLSTATE 42704`
with a HINT pointing at `engine => 'local'` and `field =>`. `SELECT * FROM pinecone.doctor()`
lists setup problems.
