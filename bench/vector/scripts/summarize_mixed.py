"""Median [min-max] across repeats of mixed_1m results.

usage: summarize_mixed.py <result.json>...   (runs named <prefix>_r<N>_<level>; repeats group by <prefix>_<level>)
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict


def cell(vals, fmt):
    vals = [v for v in vals if v == v]
    if not vals:
        return "-"
    med = fmt.format(statistics.median(vals))
    return med if len(vals) == 1 else f"{med} [{fmt.format(min(vals))}-{fmt.format(max(vals))}]"


def main(paths):
    points = defaultdict(lambda: defaultdict(list))
    baselines = defaultdict(lambda: defaultdict(list))
    reps = defaultdict(set)
    builds = defaultdict(lambda: defaultdict(list))
    for path in paths:
        r = json.load(open(path))
        m = re.fullmatch(r"(.*)_r(\d+)_(.*)", r["run_name"])
        group = f"{m.group(1)}_{m.group(3)}" if m else r["run_name"]
        reps[group].add(r["run_name"])
        for name, sysres in r["systems"].items():
            bld = sysres.get("build") or {}
            builds[name]["seconds"].append(bld.get("build_seconds", float("nan")))
            builds[name]["mb"].append(bld.get("index_size_bytes", float("nan")) / 1e6)
            for kind, b in (sysres.get("load_baseline") or {}).items():
                baselines[(group, name)][kind].append(b["p99_ms"])
            for p in sysres["unfiltered"]["sweep"]:
                if not p.get("valid", True):
                    raise SystemExit(f"{path}: invalid point {p.get('abort_reason')}")
                key = (group, name, p["sweep_value"], p.get("scan_fraction"), p["n_conns"])
                d = points[key]
                d["recall"].append(p["recall"])
                d["p95"].append(p["p95_ms"])
                d["p99"].append(p["p99_ms"])
                d["qps"].append(p["qps_wall"])
                for kind in ("oltp", "vector_update"):
                    op = (p.get("load") or {}).get(kind)
                    d[kind].append(op["p99_ms"] if op else float("nan"))
                    if op and op["achieved_per_sec"] < 0.95 * op["target_per_sec"]:
                        d["short"].append(f"{kind} {op['achieved_per_sec']:.0f}/{op['target_per_sec']:.0f}")
    print("| system | builds | build s | index MB |")
    print("|---|---|---|---|")
    for name in sorted(builds):
        print(f"| {name} | {len(builds[name]['seconds'])} | {cell(builds[name]['seconds'], '{:.0f}')} | "
              f"{cell(builds[name]['mb'], '{:,.0f}')} |")
    print()
    print("| run | system | sweep | scan_frac | clients | repeats | recall | search p95 ms | search p99 ms | QPS | OLTP p99 ms | update p99 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for group, name in sorted({(k[0], k[1]) for k in points}):
        b = baselines.get((group, name))
        if b:
            print(f"| {group} | {name} | load alone | - | - | {len(reps[group])} | - | - | - | - | "
                  f"{cell(b.get('oltp', []), '{:.1f}')} | {cell(b.get('vector_update', []), '{:.1f}')} |")
        for key in sorted(k for k in points if k[:2] == (group, name)):
            d = points[key]
            short = f" (short: {', '.join(d['short'])})" if d["short"] else ""
            print(f"| {group} | {name} | {key[2]} | {'-' if key[3] is None else key[3]} | {key[4]} | {len(d['p99'])} | "
                  f"{cell(d['recall'], '{:.3f}')} | {cell(d['p95'], '{:.2f}')} | {cell(d['p99'], '{:.2f}')} | {cell(d['qps'], '{:.0f}')} | "
                  f"{cell(d['oltp'], '{:.1f}')} | {cell(d['vector_update'], '{:.1f}')}{short} |")


if __name__ == "__main__":
    main(sys.argv[1:])
