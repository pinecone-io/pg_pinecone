#!/usr/bin/env python3
"""Bulk append into an indexed table (internal issue 155).

Per system: load the base rows of a wiki_dpr artifact, build the index, measure recall@10 and a search-only
load, and keep the database as a template. Each cell the config lists then starts from a fresh copy of that
template and appends rows by COPY or batched INSERT, alone or beside a closed-loop search load:

- the next rows of the artifact, the same distribution as the base;
- `shift: true`: artifact rows nearest a few of `shift.seeds` base rows, a skewed append;
- `rebuild: true`: drop the index, append, build again, the load-then-build baseline.

Each cell records rows/s, WAL bytes per row, heap and index growth, recall@10 against exact truth over the
live rows (and over the queries in the shifted region), and the search latency during the append. For
pg_pinecone native it also records `pinecone.index_drift`, and with `reindex: true` the REINDEX time, path
NOTICEs and recall.

    python bulk_append.py --config configs/bulk_append_1m.yaml [--data-dir DIR] [--prep-only] [-v]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psycopg
import yaml
from pgvector import HalfVector
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import groundtruth as gt_mod
from harness import loader as loader_mod
from harness import util
from harness import workloads as wl_mod
from harness.datasets import CACHE_DIR
from harness.pgctl import PgInstance
from harness.runner import BENCH_DIR, RESULTS_DIR, _machine_info
from harness.systems import default_systems, distance_operator

log = logging.getLogger("bulk_append")
TABLE, COLUMN, K = "items", "embedding", 10
TEMPLATE = "bench_tmpl"
SETTINGS = ("fsync", "synchronous_commit", "full_page_writes", "wal_level", "autovacuum", "shared_buffers",
            "maintenance_work_mem", "max_wal_size")


def load_artifact(artifact: str):
    path = CACHE_DIR / artifact
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta_json"]))
    if "vectors" in d.files:
        vectors = d["vectors"]
    else:
        vectors = np.load(path.parent / f"{path.stem}.vectors.npy", mmap_mode="r")
    return vectors, d["queries"], meta


def nearest_seed(x: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    return np.argmin((seeds * seeds).sum(1)[None, :] - 2.0 * (x @ seeds.T), axis=1)


def shifted_ids(vectors, base_n: int, rows: int, shift: dict, seed: int, content: str):
    """Ids of the first `rows` artifact rows past the base whose nearest of `seeds` random base rows is one of
    the first `keep`; and those seeds."""
    rng = np.random.default_rng(seed)
    seeds = np.asarray(vectors[np.sort(rng.choice(base_n, int(shift["seeds"]), replace=False))], np.float32)
    keep = int(shift["keep"])
    path = CACHE_DIR / f"bulk_append_shift_{util.stable_hash(dict(content=content, base=base_n, rows=rows, seed=seed, **shift))}.npy"
    if path.exists():
        return np.load(path), seeds[:keep], seeds
    out, chunk = [], 200_000
    for lo in range(base_n, len(vectors), chunk):
        x = np.asarray(vectors[lo:lo + chunk], np.float32)
        out.append(lo + np.flatnonzero(nearest_seed(x, seeds) < keep))
        if sum(map(len, out)) >= rows:
            break
    ids = np.concatenate(out)[:rows]
    if len(ids) < rows:
        raise ValueError(f"shift found {len(ids)} rows; the config appends {rows}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, ids)
    return ids, seeds[:keep], seeds


def truth(queries, vectors, base_n: int, ids, metric: str, content: str):
    live = np.concatenate([np.arange(base_n), ids])
    return gt_mod.brute_force_topk(
        queries, np.asarray(vectors[live], np.float32), k=100, metric=metric, row_ids=live,
        cache_key=util.stable_hash(dict(kind="bulk_append_live", content=content, live=util.bytes_hash(live.tobytes()),
                                        metric=metric, k=100, q=util.bytes_hash(queries.tobytes()))))


def rel_size(conn, rel: str) -> int:
    return int(conn.execute("SELECT pg_total_relation_size(%s)", (rel,)).fetchone()[0])


def table_size(conn) -> int:
    return int(conn.execute("SELECT pg_table_size(%s)", (TABLE,)).fetchone()[0])


def measure(dsn: str, system, metric: str, queries, gt, sweep_values, region=None) -> list[dict]:
    op = distance_operator(metric)
    out = []
    with psycopg.connect(dsn, autocommit=True) as conn:
        register_vector(conn)
        # An append can tip the planner to a seqscan; the point is the index's recall.
        conn.execute("SET enable_seqscan = off")
        for sv in sweep_values:
            system.set_session_params(conn, sv)
            for q in queries[:10]:
                conn.execute(*system.query_sql(TABLE, COLUMN, op, "", q, K))
            recalls, lat = [], []
            for i, q in enumerate(queries):
                sql, params = system.query_sql(TABLE, COLUMN, op, "", q, K)
                t0 = time.perf_counter()
                ids = [r[0] for r in conn.execute(sql, params).fetchall()]
                lat.append((time.perf_counter() - t0) * 1000)
                recalls.append(gt_mod.recall_at_k(ids, gt[0][i], K, gt[1][i]))
            recalls, lat = np.array(recalls), np.array(lat)
            rec = dict(sweep_value=sv, recall=float(np.mean(recalls)),
                       p50_ms=float(np.percentile(lat, 50)), p99_ms=float(np.percentile(lat, 99)))
            if region is not None:
                rec.update(region_queries=int(region.sum()), recall_region=float(np.mean(recalls[region])))
            out.append(rec)
    return out


class SearchLoad:
    def __init__(self, dsn, system, metric, queries, sweep_value, clients):
        self.args = (dsn, system, distance_operator(metric), queries, sweep_value)
        self.clients, self.stop, self.lat, self.threads, self.errors = clients, threading.Event(), [], [], []

    def _run(self, seed):
        try:
            self._search(seed)
        except Exception as e:
            self.errors.append(e)

    def _search(self, seed):
        dsn, system, op, queries, sv = self.args
        rng = np.random.default_rng(seed)
        with psycopg.connect(dsn, autocommit=True) as conn:
            register_vector(conn)
            system.set_session_params(conn, sv)
            while not self.stop.is_set():
                q = queries[rng.integers(len(queries))]
                t0 = time.perf_counter()
                conn.execute(*system.query_sql(TABLE, COLUMN, op, "", q, K)).fetchall()
                self.lat.append((time.perf_counter() - t0) * 1000)

    def __enter__(self):
        for c in range(self.clients):
            t = threading.Thread(target=self._run, args=(c,), daemon=True)
            t.start()
            self.threads.append(t)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for t in self.threads:
            t.join()
        if self.errors and exc[0] is None:
            raise RuntimeError(f"{len(self.errors)} of {self.clients} search clients failed") from self.errors[0]

    def summary(self, seconds: float) -> dict:
        lat = np.array(self.lat or [float("nan")])
        return dict(clients=self.clients, queries=len(self.lat), qps=len(self.lat) / seconds,
                    p50_ms=float(np.percentile(lat, 50)), p99_ms=float(np.percentile(lat, 99)))


def append(conn, vectors, ids, method: str, batch: int, storage_type: str):
    wrap = HalfVector if storage_type == "halfvec" else (lambda v: v)
    for lo in range(0, len(ids), batch):
        part = ids[lo:lo + batch]
        vecs = np.asarray(vectors[part], np.float32)
        with conn.transaction():
            if method == "copy":
                with conn.cursor().copy(
                        f"COPY {TABLE} (id, {COLUMN}, cluster_id) FROM STDIN WITH (FORMAT BINARY)") as cp:
                    cp.set_types(["int8", storage_type, "int4"])
                    for i, v in zip(part, vecs):
                        cp.write_row([int(i), wrap(v), 0])
            elif method == "insert":
                with conn.cursor() as cur:
                    cur.executemany(f"INSERT INTO {TABLE} (id, {COLUMN}, cluster_id) VALUES (%s, %s, 0)",
                                    [(int(i), wrap(v)) for i, v in zip(part, vecs)])
            else:
                raise ValueError(f"append method {method!r}: insert or copy")


def admin(pg):
    return pg.connect(dbname=getattr(pg, "admin_dbname", "postgres"))


def copy_db(pg, src: str, dst: str):
    with admin(pg) as conn:
        conn.execute(f"DROP DATABASE IF EXISTS {dst} WITH (FORCE)")
        conn.execute(f"CREATE DATABASE {dst} TEMPLATE {src} STRATEGY FILE_COPY")


def reindex(pg, idx: str) -> dict:
    notices = []
    with pg.connect() as conn:
        conn.add_notice_handler(lambda d: notices.append(d.message_primary))
        conn.execute("SET client_min_messages = debug1")
        with util.timed() as t:
            conn.execute(f"REINDEX INDEX {idx}")
        conn.execute("RESET client_min_messages")
        return dict(seconds=t["seconds"], index_size=rel_size(conn, idx),
                    calibration=wl_mod._index_calibration(conn, idx), notices=notices)


def run_cell(pg, system, cfg, cell, vectors, queries, ids, gt, region, sweep, idx, base) -> dict:
    metric, clients = cfg["metric"], int(cell.get("search_clients", 0))
    copy_db(pg, TEMPLATE, "bench")
    with pg.connect() as conn:
        register_vector(conn)
        conn.execute("CHECKPOINT")
        if cell.get("rebuild"):
            wl_mod.drop_all_secondary_indexes(conn, TABLE)
        lsn = conn.execute("SELECT pg_current_wal_lsn()").fetchone()[0]
        load = (SearchLoad(pg.dsn(), system, metric, queries, sweep[0], clients) if clients else None)
        with util.timed() as t:
            if load:
                with load:
                    append(conn, vectors, ids, cell["method"], int(cell["batch"]), system.storage_type)
            else:
                append(conn, vectors, ids, cell["method"], int(cell["batch"]), system.storage_type)
    rec = dict(cell=cell, rows=len(ids), append_seconds=t["seconds"], rows_per_s=len(ids) / t["seconds"],
               search_during=load.summary(t["seconds"]) if load else None)
    if cell.get("rebuild"):
        rec["build"] = wl_mod.build_index(pg, TABLE, COLUMN, metric, system, base["rows"] + len(ids))
        rec["total_seconds"] = rec["append_seconds"] + rec["build"]["build_seconds"]
    with pg.connect() as conn:
        wal = int(conn.execute("SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), %s)", (lsn,)).fetchone()[0])
        heap, isz = table_size(conn), rel_size(conn, idx)
        conn.execute(f"ANALYZE {TABLE}")
        if system.kind == "pg_pinecone_native":
            rec["index_drift"] = dict(zip(
                ("inserted_since_build", "total", "drift_fraction"),
                conn.execute("SELECT inserted_since_build, total, drift_fraction "
                             "FROM pinecone.index_drift(%s::regclass)", (idx,)).fetchone()))
    rec.update(wal_bytes=wal, wal_bytes_per_row=wal / len(ids), heap_growth=heap - base["heap"],
               index_growth=isz - base["index"], index_size=isz,
               recall=measure(pg.dsn(), system, metric, queries, gt, sweep, region))
    if system.kind == "pg_pinecone_native" and cell.get("reindex"):
        rec["reindex"] = reindex(pg, idx)
        rec["reindex"]["recall"] = measure(pg.dsn(), system, metric, queries, gt, sweep, region)
    return rec


def save(results: dict, path: Path):
    path.write_text(json.dumps(util.sanitize_for_json(results), indent=2, default=str))


def run(cfg: dict, data_dir: str | None, prep_only: bool, out: Path) -> dict | None:
    metric, base_n, cells = cfg["metric"], int(cfg["base_rows"]), cfg["cells"]
    vectors, queries, meta = load_artifact(cfg["artifact"])
    queries = np.asarray(queries[:int(cfg["n_queries"])], np.float32)
    content = meta.get("base_content_sha", cfg["artifact"])
    plan = {}
    for c in cells:
        rows = int(c["rows"])
        if c.get("shift"):
            ids, kept, seeds = shifted_ids(vectors, base_n, rows, cfg["shift"], cfg["seed"], content)
            region = nearest_seed(queries, seeds) < len(kept)
        else:
            if base_n + rows > len(vectors):
                raise ValueError(f"{cfg['artifact']} holds {len(vectors)} rows; cell {c['name']} needs {base_n + rows}")
            ids, region = np.arange(base_n, base_n + rows), None
        plan[c["name"]] = (ids, region, truth(queries, vectors, base_n, ids, metric, content))
    base_gt = truth(queries, vectors, base_n, np.arange(0), metric, content)
    log.info("ground truth for the base and %d cells", len(plan))
    if prep_only:
        return None

    results = dict(name=cfg["name"], started=dt.datetime.now(dt.timezone.utc).isoformat(), config=cfg,
                   git_sha=util.git_sha(str(BENCH_DIR)), git_dirty=util.git_dirty(str(BENCH_DIR)), machine=_machine_info(),
                   systems={})
    partial = out.with_suffix(".partial.json")
    with PgInstance(data_dir=Path(data_dir) if data_dir else None, conf_overrides=cfg["postgres"],
                    external=cfg.get("external_pg")) as pg:
        with pg.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            results["server_version"] = conn.execute("SHOW server_version").fetchone()[0]
            results["pg_settings"] = {s: conn.execute(f"SHOW {s}").fetchone()[0] for s in SETTINGS}
        for system in default_systems(cfg["systems"]):
            system.dimension = vectors.shape[1]
            log.info("== %s", system.name)
            idx, sweep = system.index_name(TABLE), list(system.sweep_values)
            with pg.connect() as conn:
                loader_mod.create_and_load(conn, TABLE, np.asarray(vectors[:base_n], np.float32),
                                           np.zeros(base_n, np.int32), filter_specs=[], seed=cfg["seed"],
                                           n_centers=1, storage_type=system.storage_type)
            build = wl_mod.build_index(pg, TABLE, COLUMN, metric, system, base_n)
            with pg.connect() as conn:
                conn.execute(f"VACUUM ANALYZE {TABLE}")
                results["versions"] = dict(conn.execute("SELECT extname, extversion FROM pg_extension").fetchall())
                base = dict(rows=base_n, heap=table_size(conn), index=rel_size(conn, idx))
            base["recall"] = measure(pg.dsn(), system, metric, queries, base_gt, sweep)
            secs = float(cfg.get("search_alone_seconds", 30))
            with SearchLoad(pg.dsn(), system, metric, queries, sweep[0], int(cfg["search_clients"])) as load:
                time.sleep(secs)
            base["search_alone"] = load.summary(secs)
            log.info("  base: recall %s, search alone %.1f qps", [round(r["recall"], 3) for r in base["recall"]],
                     base["search_alone"]["qps"])
            copy_db(pg, "bench", TEMPLATE)
            sys_res = dict(kind=system.kind, build_params=system.build_params, build=build, base=base, cells={})
            results["systems"][system.name] = sys_res
            for c in cells:
                ids, region, gt = plan[c["name"]]
                rec = run_cell(pg, system, cfg, c, vectors, queries, ids, gt, region, sweep, idx, base)
                log.info("  %s: %.0f rows/s, %.0f WAL B/row, recall %s", c["name"], rec["rows_per_s"],
                         rec["wal_bytes_per_row"], [round(r["recall"], 3) for r in rec["recall"]])
                sys_res["cells"][c["name"]] = rec
                save(results, partial)
            with admin(pg) as conn:
                conn.execute(f"DROP DATABASE IF EXISTS {TEMPLATE} WITH (FORCE)")
            with pg.connect() as conn:
                conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
    results["finished"] = dt.datetime.now(dt.timezone.utc).isoformat()
    partial.unlink(missing_ok=True)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{cfg['name']}_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.json"
    results = run(cfg, args.data_dir, args.prep_only, out)
    if results is None:
        print("prep done")
        return
    save(results, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
