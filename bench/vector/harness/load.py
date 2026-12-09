"""Background write load during each sweep point (config key `background_load`).

OLTP is pgbench's TPC-B-like transaction on `oltp_*` tables. A vector update toggles the
lowest mantissa bit of one coordinate: the indexed column changes, so the update is not HOT
and every vector index takes an insert, while distances move ~1e-7 relative, far inside
`groundtruth.TIE_EPS_REL`, so the cached ground truth stays valid.

Both are open loop and latency counts from the scheduled start (no coordinated omission).
"""
from __future__ import annotations

import multiprocessing as mp
import random
import time

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from . import metrics as metrics_mod

ACCOUNTS_PER_SCALE = 100_000
TELLERS_PER_SCALE = 10


def normalize(cfg: dict) -> dict:
    out = dict(oltp_tps=0.0, oltp_clients=4, oltp_scale=None,
               vector_updates_per_sec=0.0, vector_writers=2, baseline_seconds=20.0)
    unknown = set(cfg) - set(out)
    if unknown:
        raise ValueError(f"background_load: unknown keys {sorted(unknown)}")
    out.update(cfg)
    if out["oltp_scale"] is None:
        out["oltp_scale"] = max(10, int(out["oltp_clients"]))
    return out


def setup_oltp(conn, scale: int):
    with conn.transaction():
        for t in ("oltp_history", "oltp_tellers", "oltp_branches", "oltp_accounts"):
            conn.execute(f"DROP TABLE IF EXISTS {t}")
        conn.execute("CREATE TABLE oltp_branches (bid int PRIMARY KEY, bbalance int NOT NULL, filler char(88))")
        conn.execute("CREATE TABLE oltp_tellers (tid int PRIMARY KEY, bid int NOT NULL, tbalance int NOT NULL,"
                     " filler char(84))")
        conn.execute("CREATE TABLE oltp_accounts (aid int PRIMARY KEY, bid int NOT NULL, abalance int NOT NULL,"
                     " filler char(84))")
        conn.execute("CREATE TABLE oltp_history (tid int, bid int, aid int, delta int, mtime timestamp,"
                     " filler char(22))")
        conn.execute("INSERT INTO oltp_branches SELECT b, 0, '' FROM generate_series(1, %s) b", (scale,))
        conn.execute("INSERT INTO oltp_tellers SELECT t, (t - 1) / %s + 1, 0, '' FROM generate_series(1, %s) t",
                     (TELLERS_PER_SCALE, TELLERS_PER_SCALE * scale))
        conn.execute("INSERT INTO oltp_accounts SELECT a, (a - 1) / %s + 1, 0, '' FROM generate_series(1, %s) a",
                     (ACCOUNTS_PER_SCALE, ACCOUNTS_PER_SCALE * scale))
    conn.execute("VACUUM ANALYZE oltp_branches, oltp_tellers, oltp_accounts, oltp_history")


def _oltp_txn(conn, rng: random.Random, scale: int):
    aid = rng.randint(1, ACCOUNTS_PER_SCALE * scale)
    tid = rng.randint(1, TELLERS_PER_SCALE * scale)
    bid = rng.randint(1, scale)
    delta = rng.randint(-5000, 5000)
    with conn.transaction():
        conn.execute("UPDATE oltp_accounts SET abalance = abalance + %s WHERE aid = %s", (delta, aid))
        conn.execute("SELECT abalance FROM oltp_accounts WHERE aid = %s", (aid,)).fetchone()
        conn.execute("UPDATE oltp_tellers SET tbalance = tbalance + %s WHERE tid = %s", (delta, tid))
        conn.execute("UPDATE oltp_branches SET bbalance = bbalance + %s WHERE bid = %s", (delta, bid))
        conn.execute("INSERT INTO oltp_history (tid, bid, aid, delta, mtime) "
                     "VALUES (%s, %s, %s, %s, CURRENT_TIMESTAMP)", (tid, bid, aid, delta))


def _vector_update_txn(conn, rng: random.Random, table: str, column: str, n_rows: int):
    rid = rng.randrange(n_rows)
    with conn.transaction():
        v = conn.execute(f"SELECT {column} FROM {table} WHERE id = %s FOR UPDATE", (rid,)).fetchone()[0]
        arr = np.array(v.to_numpy(), dtype=np.float32)
        arr.view(np.uint32)[0] ^= 1
        conn.execute(f"UPDATE {table} SET {column} = %s WHERE id = %s", (arr, rid))


def _generator(kind: str, dsn: str, rate: float, seed: int, args: tuple, ready, stop, out):
    conn = psycopg.connect(dsn)
    register_vector(conn)
    rng = random.Random(seed)
    ops = []
    errors = 0
    ready.wait()
    start = time.perf_counter()
    i = 0
    while not stop.is_set():
        scheduled = start + i / rate
        now = time.perf_counter()
        if scheduled > now:
            time.sleep(min(scheduled - now, 0.05))
            continue
        try:
            if kind == "oltp":
                _oltp_txn(conn, rng, *args)
            else:
                _vector_update_txn(conn, rng, *args)
            ops.append((scheduled, time.perf_counter() - scheduled))
        except psycopg.Error:
            errors += 1
        i += 1
    conn.close()
    out.put((kind, ops, errors))


class BackgroundLoad:
    def __init__(self, cfg: dict, dsn: str, table: str, column: str, n_rows: int):
        self.cfg = cfg
        specs = []
        if cfg["oltp_tps"] > 0:
            n = int(cfg["oltp_clients"])
            specs += [("oltp", cfg["oltp_tps"] / n, (int(cfg["oltp_scale"]),)) for _ in range(n)]
        if cfg["vector_updates_per_sec"] > 0:
            n = int(cfg["vector_writers"])
            specs += [("vector_update", cfg["vector_updates_per_sec"] / n, (table, column, n_rows))
                      for _ in range(n)]
        ctx = mp.get_context("spawn")
        self.ready = ctx.Barrier(len(specs) + 1)
        self.stop = ctx.Event()
        self.out = ctx.Queue()
        self.procs = [ctx.Process(target=_generator, daemon=True,
                                  args=(kind, dsn, rate, 1000 + i, args, self.ready, self.stop, self.out))
                      for i, (kind, rate, args) in enumerate(specs)]

    def __enter__(self):
        for p in self.procs:
            p.start()
        self.ready.wait(timeout=120)
        return self

    def stats(self, t0: float, t1: float) -> dict:
        self.stop.set()
        by_kind: dict[str, tuple[list, int]] = {}
        for _ in self.procs:
            kind, ops, errors = self.out.get(timeout=120)
            lat, err = by_kind.get(kind, ([], 0))
            lat += [lat_s for sched, lat_s in ops if t0 <= sched <= t1]
            by_kind[kind] = (lat, err + errors)
        span = t1 - t0
        out = {}
        for kind, (lat, errors) in by_kind.items():
            s = metrics_mod.latency_stats(lat)
            target = self.cfg["oltp_tps"] if kind == "oltp" else self.cfg["vector_updates_per_sec"]
            out[kind] = dict(p50_ms=s["p50_ms"], p95_ms=s["p95_ms"], p99_ms=s["p99_ms"],
                             max_ms=max(lat) * 1000 if lat else float("nan"), n=s["n"],
                             target_per_sec=target, achieved_per_sec=s["n"] / span if span > 0 else float("nan"),
                             errors=errors)
        return out

    def __exit__(self, *exc):
        self.stop.set()
        for p in self.procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        return False
