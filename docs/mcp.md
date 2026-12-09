# pg_pinecone through a Postgres MCP server

An MCP client (Claude Code, Claude Desktop, Cursor, any client that speaks MCP) reaches a
pg_pinecone database the way it reaches any Postgres: through a Postgres MCP server that runs the
SQL the agent writes. pg_pinecone adds nothing to that path. Everything the agent needs is SQL:
`ORDER BY embedding <=> ...` for vector search, `pinecone.search_docs()` for full-text search,
`pinecone.status()` and `pinecone.doctor()` for health. This recipe sets that up read-only.

This recipe uses [DBHub](https://github.com/bytebase/dbhub) (`@bytebase/dbhub`, MIT), the server
Claude Code's own [MCP docs](https://code.claude.com/docs/en/mcp) use for Postgres and the maintained
replacement for the archived `@modelcontextprotocol/server-postgres`. Its read-only mode accepts only
read-only statements (`SELECT`, `WITH`, `VALUES`, `TABLE`, `EXPLAIN`, `SHOW`) and runs them in a `BEGIN READ ONLY` transaction (DBHub 0.22.6 or later; the commands below use `@latest`), so
`pinecone.search_docs(...)` and `pinecone.doctor()` are allowed and nothing is written. Alternatives:
[MCP Toolbox for Databases](https://github.com/googleapis/genai-toolbox) (Google, Apache-2.0,
`--prebuilt postgres`; read-only only through the database role) and
[Postgres MCP Pro](https://github.com/crystaldba/postgres-mcp), whose `--access-mode=restricted`
checks function names against an allow-list that does not include `pinecone.*`, so it refuses
`pinecone.doctor()` and `pinecone.search_docs()` (its unrestricted mode works, with no guard; it
has had no tagged release since May 2025). Do not use `@modelcontextprotocol/server-postgres`: it is
archived, and its read-only mode accepted `COMMIT; DROP ...`.

## 1. A read-only role

The MCP server's read-only mode is a guardrail (DBHub's own words: "not a permission boundary"). The
grants are the boundary. Run as a superuser, in the database that holds the tables:

```sql
CREATE ROLE pinecone_agent LOGIN PASSWORD '<password>';
ALTER ROLE pinecone_agent SET statement_timeout = '15s';
ALTER ROLE pinecone_agent SET default_transaction_read_only = on;

GRANT CONNECT ON DATABASE <db> TO pinecone_agent;
GRANT USAGE ON SCHEMA public TO pinecone_agent;         -- and every schema the tables live in
GRANT SELECT ON ALL TABLES IN SCHEMA public TO pinecone_agent;  -- or one GRANT SELECT per table
GRANT USAGE ON SCHEMA pinecone TO pinecone_agent;

-- Optional: queue depth and errors in status() and doctor(); without these the columns are NULL
-- and doctor()'s outbox check is a warn.
GRANT EXECUTE ON FUNCTION pinecone._outbox_stats(oid), pinecone._doc_outbox_stats(oid)
  TO pinecone_agent;
```

That is the whole bundle: `pinecone.search_docs`, `headline`, `status` and `doctor` need `SELECT`
on the table and `USAGE` on schema `pinecone`, nothing on the extension's own tables (see the
[grant bundles](reference.md#grant-bundles-per-verb)). `status()` and `doctor()` show the tables the
role can `SELECT`.

Never grant `SELECT ON pinecone.secret` to this role, and never `ALTER ROLE pinecone_agent SET
pinecone.api_key`: either lets the agent read the key (`pg_db_role_setting` is readable by every
user). Without a key the role cannot use the remote engine; section 4 covers that. `doctor()`'s
`credentials` row and a keyless `search_docs` both hint at `GRANT SELECT ON pinecone.secret`; for this
role the answer is the wrapper in section 4, never the grant.

## 2. Connect Claude Code

DBHub is read-only only with a config file; `--dsn` alone can write. Put this outside the repository,
for example `~/.config/dbhub/pg_pinecone.toml`, and `chmod 600` it:

```toml
[[sources]]
id = "pg_pinecone"
dsn = "postgresql://pinecone_agent:<password>@localhost:5432/<db>"

[[tools]]
name = "execute_sql"
source = "pg_pinecone"
readonly = true

[[tools]]
name = "search_objects"
source = "pg_pinecone"
```

```bash
claude mcp add --transport stdio pg_pinecone -- npx -y @bytebase/dbhub@latest \
  --config ~/.config/dbhub/pg_pinecone.toml
```

`/mcp` in Claude Code (or `claude mcp list`) shows `pg_pinecone` connected. `claude mcp add` does
not validate the connection, so a wrong password shows up there, not at `add`.

Any other MCP client takes the same server in its `mcpServers` config:

```json
{
  "mcpServers": {
    "pg_pinecone": {
      "command": "npx",
      "args": ["-y", "@bytebase/dbhub@latest", "--config", "/home/me/.config/dbhub/pg_pinecone.toml"]
    }
  }
}
```

## 3. What the agent runs

The server exposes `execute_sql` and `search_objects`; the agent reads the schema, then writes SQL.
Prompts and the SQL they lead to, on a table `articles (id bigint PRIMARY KEY, tenant_id int,
title text, body text, embedding vector(768))` with `pinecone.create_index('articles', 'embedding',
filter_column => 'tenant_id')` and `pinecone.track_docs('articles', text_columns => ...)`:

**"Is pg_pinecone set up correctly on this database?"**

```sql
SELECT check_name, status, detail, hint FROM pinecone.doctor(remote => false) WHERE status <> 'ok';
```

`remote => false` makes no request to Pinecone. Two `warn`s are expected for this role, not faults:
`credentials` ("a key is stored, but this role cannot read pinecone.secret") and
`shared_preload_libraries` (reading the setting needs superuser or `pg_read_all_settings`).
`reachability` is `ok` with `skipped` in `detail`, so this query does not list it.

**"Which tables have a vector index?"**

`status()` lists only tables that sync to Pinecone (`remote` and `track_docs`); a `native` index is
not in it. The catalog lists every vector index (`pinecone`: native or remote; `hnsw`, `ivfflat`:
pgvector):

```sql
SELECT i.indrelid::regclass AS table_name, i.indexrelid::regclass AS index_name, a.amname
FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid JOIN pg_am a ON a.oid = c.relam
WHERE a.amname IN ('pinecone', 'hnsw', 'ivfflat');
```

**"Is anything queued for Pinecone?"**

```sql
SELECT table_name, mode, local_rows, queue_state, docs_queue_state, last_error FROM pinecone.status();
```

**"Find the 5 articles most similar to article 42"** (kNN; the `native` and `pgvector` engines need no
key):

```sql
SELECT id, title, embedding <=> (SELECT embedding FROM articles WHERE id = 42) AS distance
FROM articles
WHERE id <> 42
ORDER BY embedding <=> (SELECT embedding FROM articles WHERE id = 42)
LIMIT 5;
```

**"The same, but only tenant 7"** (filtered search: the `native` engine applies the filter inside the
scan when the index was built with `filter_column`):

```sql
SELECT id, title
FROM articles
WHERE id <> 42 AND tenant_id = 7
ORDER BY embedding <=> (SELECT embedding FROM articles WHERE id = 42)
LIMIT 10;
```

A query vector can also come from the application as a literal: `ORDER BY embedding <=> '[...]'`.
The agent cannot embed free text itself: `pinecone.embed` needs the key (section 4).

**"Search the articles for 'postgres vector search'"** (full-text search, with a snippet):

```sql
SELECT a.id, a.title, s.score,
       pinecone.headline('articles', 'body', a.body, 'postgres vector search') AS snippet
FROM pinecone.search_docs('articles', 'postgres vector search', engine => 'local', k => 10) s
JOIN articles a ON a.id = s.id::bigint
ORDER BY s.rank;
```

`engine => 'local'` is required: the default, `'remote'`, needs the key. The local engine is Postgres
full-text search, not Pinecone's BM25 index, so the ranking differs; it runs as the agent role, so
row-level security applies. An untracked table needs `field => 'body'`.

## 4. Remote search without the key (optional)

To let the agent search the Pinecone index (`engine => 'remote'`, hybrid search, `pinecone.embed`)
without reading the key, wrap the call in a `SECURITY DEFINER` function owned by a role that may
read `pinecone.secret`, and grant the agent `EXECUTE` on the wrapper only. Own it with a dedicated
role that holds only `SELECT ON pinecone.secret`, `USAGE ON SCHEMA pinecone` and `SELECT` on the table,
not the superuser. The key is resolved as the wrapper's owner and never leaves the function:

```sql
CREATE FUNCTION public.search_articles(query text, k integer DEFAULT 10)
RETURNS TABLE (id text, score real, rank integer)
LANGUAGE sql SECURITY DEFINER
SET search_path = pg_catalog, pg_temp
AS $$ SELECT id, score, rank FROM pinecone.search_docs('public.articles', query, k => LEAST(GREATEST(k, 1), 50)) $$;
REVOKE ALL ON FUNCTION public.search_articles(text, integer) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION public.search_articles(text, integer) TO pinecone_agent;
```

The agent joins the ids to the table as itself, so row-level security still applies to the rows it
sees; the ids and scores Pinecone returns are visible to it (see
[search_docs](reference.md#search-search_docs)). Each call is one request to Pinecone on your
account; the wrapper caps `k` at 50.

## Safety notes

- The grants are the boundary. The role holds `SELECT` on the tables it may search, `USAGE` on
  `pinecone`, and nothing else: no `pinecone.secret`, no `pinecone.tables`, no `pinecone.outbox`
  (a DML grant there lets a hand-inserted row empty a remote namespace, see the
  [warning](reference.md#grant-bundles-per-verb)).
- DBHub's read-only mode (`readonly = true` on `execute_sql`) rejects statements that don't start with
  `SELECT`, `WITH`, `VALUES`, `TABLE`, `EXPLAIN` or `SHOW`, so a bare `SET` is refused. `set_config()`
  inside a `SELECT` is not. Treat it as a second layer, not the first.
- `statement_timeout` and `pinecone.max_scan_tuples` (20,000 rows by default; see the
  [runbook](runbook.md#local-engine-mode--local-maintenance)) set on the role are defaults the agent can
  override with `set_config()`, not limits. They bound an honest agent's scans; a hard cap on work has
  to live outside the session, such as a connection pooler's limits or the wrapper in section 4.
- Never put the key in a prompt, a `.mcp.json` committed to a repository, or a role setting. The
  only place pg_pinecone keeps it is `pinecone.secret`, behind `REVOKE ALL FROM PUBLIC`.
- `doctor(remote => true)` makes one authenticated request; without a key readable by the role it
  reports `reachability` as "not checked". Use `remote => false` from the agent and run the full check
  as an operator.
