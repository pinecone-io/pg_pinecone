// Vector and hybrid search over pg_pinecone with node-postgres.
// Usage: npm start -- init | search <text> | hybrid <text>   (DATABASE_URL selects the database)
import pg from "pg";
const { Client, DatabaseError } = pg;

const DIM = 64;
const URL = process.env.DATABASE_URL ?? "postgresql://localhost/postgres";

const DOCS: [string, string][] = [
  ["Postgres basics", "Postgres is a relational database with strong SQL support."],
  ["Vector search", "Vector search finds the nearest neighbours of an embedding."],
  ["Hybrid search", "Hybrid search fuses vector search with postgres full text search."],
  ["Pinecone serverless", "Pinecone serverless stores vectors and scales to zero."],
  ["Indexing", "An index trades build time for faster queries."],
  ["Backups", "Take base backups and archive the WAL for point in time recovery."],
  ["Embeddings", "An embedding model turns text into a vector of numbers."],
  ["Replication", "Streaming replication keeps a standby in sync with the primary."],
];

// Hashing-trick embedding as a pgvector literal.
// Swap for pinecone.embed() or your model; vectors stay in the vector(64) column.
function embed(text: string): string {
  const vec: number[] = new Array(DIM).fill(0);
  for (const word of text.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    let h = 0x811c9dc5; // FNV-1a, 32 bit
    for (const b of Buffer.from(word)) h = Math.imul(h ^ b, 0x01000193) >>> 0;
    vec[h % DIM] += h >>> 31 ? -1 : 1;
  }
  const norm = Math.sqrt(vec.reduce((s, x) => s + x * x, 0)) || 1;
  return "[" + vec.map((x) => (x / norm).toFixed(6)).join(",") + "]";
}

async function main(): Promise<void> {
  const [cmd, ...rest] = process.argv.slice(2);
  const text = rest.join(" ");
  if (!["init", "search", "hybrid"].includes(cmd ?? "") || (cmd !== "init" && !text)) {
    console.error("Usage: search.ts init | search <text> | hybrid <text>");
    process.exit(2);
  }
  const client = new Client({ connectionString: URL });
  await client.connect();
  try {
    if (cmd === "init") {
      await client.query("CREATE EXTENSION IF NOT EXISTS vector");
      await client.query("CREATE EXTENSION IF NOT EXISTS pg_pinecone");
      await client.query("DROP TABLE IF EXISTS rag_docs");
      await client.query(
        "CREATE TABLE rag_docs (id bigint PRIMARY KEY, title text, body text, embedding vector(64))",
      );
      for (const [i, [title, body]] of DOCS.entries()) {
        await client.query("INSERT INTO rag_docs VALUES ($1, $2, $3, $4::vector)", [
          i + 1,
          title,
          body,
          embed(`${title} ${body}`),
        ]);
      }
      await client.query("SELECT pinecone.create_index('rag_docs', 'embedding')");
      console.log(`created rag_docs with ${DOCS.length} rows and a native index`);
    } else if (cmd === "search") {
      const res = await client.query(
        `SELECT id, title, embedding <=> $1::vector AS distance FROM rag_docs
         ORDER BY embedding <=> $1::vector LIMIT 5`,
        [embed(text)],
      );
      for (const r of res.rows) console.log(`${r.id}\t${Number(r.distance).toFixed(4)}\t${r.title}`);
    } else {
      // Reciprocal rank fusion (k = 60) of Postgres full-text and vector rankings.
      const res = await client.query(
        `WITH lexical AS (
           SELECT s.id::bigint AS id, s.rank
           FROM pinecone.search_docs('rag_docs', $1, engine => 'local', field => 'body', k => 10) s
         ), semantic AS (
           SELECT id, row_number() OVER (ORDER BY embedding <=> $2::vector) AS rank
           FROM rag_docs ORDER BY embedding <=> $2::vector LIMIT 10
         )
         SELECT d.id, d.title,
                coalesce(1.0 / (60 + l.rank), 0) + coalesce(1.0 / (60 + v.rank), 0) AS rrf
         FROM lexical l FULL JOIN semantic v USING (id)
         JOIN rag_docs d USING (id)
         ORDER BY rrf DESC, d.id LIMIT 5`,
        [text, embed(text)],
      );
      for (const r of res.rows) console.log(`${r.id}\t${Number(r.rrf).toFixed(4)}\t${r.title}`);
    }
  } catch (err) {
    if (err instanceof DatabaseError) {
      console.error(`SQLSTATE ${err.code}: ${err.message}`);
      if (err.hint) console.error(`HINT: ${err.hint}`);
      process.exit(1);
    }
    throw err;
  } finally {
    await client.end();
  }
}

await main();
