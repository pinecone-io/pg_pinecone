# pg_pinecone

[![CI](https://github.com/pinecone-io/pg_pinecone/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pinecone-io/pg_pinecone/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

An open-source PostgreSQL extension that brings Pinecone's vector search into the Postgres
database you already run. Keep your tables and your pgvector queries, and choose an engine per
table.

- **Three engines behind one index**: `pgvector`, `native` (the default), and `remote`. Switch a
  table between them without changing a query.
- **Filtered search inside Postgres**: the `native` engine applies a filter such as a tenant ID
  during the search, with no account or network access.
- **Scale out when you need to**: the `remote` engine moves a table's search to a Pinecone
  serverless index, and Postgres keeps every row.
- **Full-text search**: keep a Pinecone index for full-text search in sync with a table and run
  BM25, vector, or hybrid searches from SQL.
- **pgvector compatible**: index existing `vector` columns as they are.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/pg-pinecone-overview-dark.svg">
  <img alt="An application sends pgvector SQL to Postgres, which keeps the rows and their vector column. pg_pinecone searches them with the native engine (the default), the pgvector engine, or the remote engine, which syncs to a Pinecone serverless index and returns the results." src="docs/images/pg-pinecone-overview-light.svg" width="720">
</picture>

## Engines

| Engine | Where the search runs | Use it for |
|---|---|---|
| `pgvector` | pgvector's own HNSW or IVFFlat index, in Postgres | Tables that already have a pgvector index and don't filter |
| `native` (default) | The search engine Pinecone uses at scale, in Postgres | Filtered and unfiltered search, with a small index and no network calls |
| `remote` | A Pinecone serverless index | A table that has outgrown one Postgres server |

Every switch can be reversed. The [pg_pinecone docs][docs] cover how the engines compare and how
to switch between them.

## Quickstart

**Requirements:** PostgreSQL 17, 18 or 19, superuser access, and [pgvector][pgvector] installed on the
server.

Install it one of six ways:

- **Prebuilt release**: download the archive for your platform (`linux-x86_64`, `linux-arm64` or
  `darwin-arm64`) and Postgres version from the
  [releases page](https://github.com/pinecone-io/pg_pinecone/releases) and copy its files into your
  Postgres installation, as step 1 of the [quickstart][quickstart] shows.
- **Postgres.app** (PostgreSQL 18, Apple silicon): download `pg_pinecone-pg18-<version>.pkg` from the
  [releases page](https://github.com/pinecone-io/pg_pinecone/releases), open it, and restart the
  server.
- **Docker**: [`pineconeteam/pg_pinecone`](https://hub.docker.com/r/pineconeteam/pg_pinecone) is the
  [`pgvector/pgvector`](https://hub.docker.com/r/pgvector/pgvector) image with `pg_pinecone` added
  (`amd64` and `arm64`).
  `pg17`, `pg18`, `pg19`, and `latest` track the current release (`latest` is Postgres 18):
  `docker run -d -e POSTGRES_PASSWORD=secret pineconeteam/pg_pinecone:pg17`
  (add `-c shared_preload_libraries=pg_pinecone` for the `remote` engine).
  The same images, with their signatures, are on Hugging Face as
  [`cr.hf.co/pinecone/pg_pinecone`](https://huggingface.co/containers/pinecone/pg_pinecone).
- **PGXN**: with Rust, cargo-pgrx 0.20.1, ICU's headers, and the [PGXN client](https://pgxn.github.io/pgxnclient/),
  `pgxn install pg_pinecone` builds the [PGXN release](https://pgxn.org/dist/pg_pinecone/) for the
  `pg_config` on your `PATH`.
- **Homebrew** (Homebrew's `postgresql@18`): `brew install pinecone-io/tap/pgpinecone` builds it from
  source and installs `pgvector` too (add `shared_preload_libraries = 'pg_pinecone'` to
  `postgresql.conf` for the `remote` engine).
- **Pigsty** (PostgreSQL 17–19; EL 9/10, Debian 12/13, Ubuntu 22.04/24.04/26.04): with the
  [Pigsty](https://pigsty.io) repo, `pig install pg_pinecone` installs its RPM or DEB package and
  `pgvector`. Pigsty maintains the package.

Then create the extensions and index a vector column:

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_pinecone;

CREATE TABLE items (id bigint PRIMARY KEY, embedding vector(3));
INSERT INTO items VALUES (1, '[1,2,3]'), (2, '[4,5,6]'), (3, '[7,8,9]');

-- Builds a native index. No API key or network access needed.
SELECT pinecone.create_index('items', 'embedding');

SELECT id FROM items ORDER BY embedding <=> '[1,2,4]' LIMIT 2;
```

For a full walkthrough on a sample table, including semantic search with embeddings, see the
[quickstart in the pg_pinecone docs][quickstart].

## Deploy

One-click Postgres 18 with pg_pinecone already installed:

- **[Railway](https://railway.com/deploy/pg-pinecone)**: a database and a connection URL.
- **[Render](https://render.com/deploy?repo=https://github.com/pinecone-io/pg_pinecone_render)**:
  a private service. Other services in the same workspace and region connect over the private
  network.

## Where it runs

pg_pinecone needs a Postgres where you can install extensions as a superuser.

| Postgres | pg_pinecone |
|---|---|
| Your own server or VM | Yes: any install method above |
| A host that runs containers, such as Fly.io, Northflank or Coolify | Yes: the Docker image |
| Railway, Render | Yes: the one-click deploys above |
| Dokploy, CapRover | Yes: the pg_pinecone template in their catalogs |
| Postgres.app, Homebrew, Pigsty | Yes |
| Managed Postgres: Supabase, Neon, PlanetScale, Amazon RDS and Aurora, Azure, Google Cloud SQL, Elestio, Archil | Not yet: these install only the extensions on their own list. Run a Postgres with pg_pinecone next to it, for example on Railway or Render. |

Already have a Pinecone index? [Attach it](docs/runbook.md#attach-an-existing-index) to a table instead of
creating a new one.

## Examples

| Project | What it shows |
|---|---|
| [Filtered search on the Met collection](https://github.com/pinecone-io/pg-pinecone-examples/tree/main/filtered-search-with-pg-pinecone) | The same filtered SQL on pgvector HNSW and pg_pinecone over 503,480 artworks. pg_pinecone returns a full, accurate page on 93% of searches; default HNSW on 7%. Runs locally with no API key. |
| [pg-pinecone-search](https://github.com/pinecone-io/pg-pinecone-search) | A CLI that searches any docs site with an `llms.txt`, or a folder of markdown, for you and your coding agent. Hybrid vector and full-text search in one SQL statement. |

More sample apps: [pg-pinecone-examples](https://github.com/pinecone-io/pg-pinecone-examples).

Short, runnable SQL and app examples in this repository: [examples/](examples/) (CI runs the SQL ones against every build).

## Build from source

pg_pinecone is built with [pgrx](https://github.com/pgcentralfoundation/pgrx). You need Rust 1.99.1
or later, the headers of the Postgres you're building for (`pg_config` on your `PATH`, or
pass its path to `--pg-config`), and ICU's headers (`libicu-dev` on Debian/Ubuntu, `libicu-devel` on RHEL).

```bash
git clone https://github.com/pinecone-io/pg_pinecone.git
cd pg_pinecone/pg_pinecone
cargo install cargo-pgrx --version 0.20.1 --locked
cargo pgrx init --pg17 "$(which pg_config)"   # --pg18 / --pg19 for PostgreSQL 18 / 19
cargo pgrx install --release                  # builds and installs into that Postgres
```

`cargo pgrx install` writes the extension into the Postgres `pg_config` points at; then
`CREATE EXTENSION vector; CREATE EXTENSION pg_pinecone;` as above. The vector kernels pick AVX-512,
AVX2 or NEON at runtime, so no `target-cpu` flag is needed. For running the tests, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Verifying releases

Release tarballs, the source zip, the Postgres.app package, and the SBOM
(`pg_pinecone-<version>.cdx.json`) carry GitHub build-provenance attestations. The Docker
images are also signed with keyless cosign. Pin the signer to this repo's release workflows
on `main` or a `v*` tag; a run from any other branch is not a release.

```bash
ID='^https://github\.com/pinecone-io/pg_pinecone/\.github/workflows/(release|docker-publish)\.yml@refs/(heads/main|tags/v.+)$'

gh attestation verify pg_pinecone-<version>-pg18-linux-x86_64.tar.gz \
  --repo pinecone-io/pg_pinecone --cert-identity-regex "$ID"
gh attestation verify oci://pineconeteam/pg_pinecone:<version>-pg18 \
  --repo pinecone-io/pg_pinecone --cert-identity-regex "$ID"

cosign verify pineconeteam/pg_pinecone:<version>-pg18 \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  --certificate-identity-regexp "$ID"
```

## Using with AI agents

A Claude Code plugin in this repository ships a skill that teaches an agent which engine to pick,
the first calls to make, and the common mistakes. In a Claude Code session:

```text
/plugin marketplace add pinecone-io/pg_pinecone
/plugin install pg-pinecone@pg-pinecone
```

The skill itself is [skills/pg-pinecone/SKILL.md](skills/pg-pinecone/SKILL.md); any agent can read it directly.

To let an agent query a pg_pinecone database, the [Postgres MCP recipe](docs/mcp.md) connects Claude Code or any
MCP client through a read-only Postgres MCP server.

## Documentation

The [pg_pinecone docs][docs] on docs.pinecone.io cover installation, the storage engines,
switching engines, and full-text search.

In this repository:

- [SQL reference](docs/reference.md): every function, setting, and error message
- [Operator runbook](docs/runbook.md): monitoring, upgrades, and maintenance; start with `SELECT * FROM pinecone.doctor()`
- [Disaster recovery](docs/disaster-recovery.md): restoring a `remote` table
- [Changelog](CHANGELOG.md)
- [llms.txt](llms.txt): index of these docs for AI agents; [llms-full.txt](llms-full.txt) is all of them in one file

## Support

- **Questions and feedback**: the [Pinecone Discord community](https://discord.gg/tJ8V62S3sH)
- **Bugs and feature requests**: [GitHub issues](https://github.com/pinecone-io/pg_pinecone/issues)
- **Security issues**: see [SECURITY.md](SECURITY.md)

## Contributing

Start with an issue. See [CONTRIBUTING.md](CONTRIBUTING.md) for how proposals and pull requests
work.

## License

[Apache License 2.0](LICENSE)

<!-- Links -->
[pgvector]: https://github.com/pgvector/pgvector
[docs]: https://docs.pinecone.io/guides/pg-pinecone/overview
[quickstart]: https://docs.pinecone.io/guides/pg-pinecone/quickstart
