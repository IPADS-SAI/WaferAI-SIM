#!/usr/bin/env python3
"""Round-trip time from people to the nearest of k data center sites (Table 4).

Needs numpy. City data: GeoNames (CC BY 4.0), cities of 15,000 people or more.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EARTH_KM = 6371.0
C_KM_S = 299792.458
INFLATION = 3.2          # RTT over speed-of-light RTT; Bozkurt 2017 finds just over 3
SITES = (1, 2, 3, 4, 8, 16)


def rtt_ms(km):
    return INFLATION * 2 * km / C_KM_S * 1000


def load():
    with gzip.open(HERE / "data/cities15000.csv.gz", "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lat = np.radians([float(r["latitude"]) for r in rows])
    lon = np.radians([float(r["longitude"]) for r in rows])
    pop = np.array([float(r["population"]) for r in rows])
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    return [r["name"] for r in rows], pop, xyz


def solve(max_sites=16):
    """Place sites greedily, improving by swaps after each addition."""
    names, pop, xyz = load()
    cand = np.where(pop >= 1e6)[0]
    dist = EARTH_KM * np.arccos(np.clip(xyz @ xyz[cand].T, -1, 1))
    far = np.full(len(pop), 1e9)

    def best_addition(nearest):
        cost = [pop @ np.minimum(nearest, dist[:, j]) for j in range(len(cand))]
        j = int(np.argmin(cost))
        return j, cost[j]

    sites, nearest, out = [], far, {"cities": len(pop), "people": pop.sum(), "sites": {}}
    for k in range(1, max_sites + 1):
        sites.append(best_addition(nearest)[0])
        improved = True
        while improved:
            improved = False
            for i in range(k):
                rest = sites[:i] + sites[i + 1:]
                j, cost = best_addition(dist[:, rest].min(1) if rest else far)
                if cost < pop @ dist[:, sites].min(1) - 1:
                    sites[i], improved = j, True
        nearest = dist[:, sites].min(1)
        if k in SITES:
            order = np.argsort(nearest)
            share = np.cumsum(pop[order]) / pop.sum()
            res = {"mean_ms": rtt_ms(pop @ nearest / pop.sum()),
                   "p95_ms": rtt_ms(nearest[order][np.searchsorted(share, 0.95)]),
                   "places": [names[cand[s]] for s in sites]}
            if k > 1:
                between = dist[cand[sites]][:, sites] + np.diag([1e9] * k)
                res["neighbor_ms"] = rtt_ms(between.min(1).mean())
            out["sites"][str(k)] = res
    return out


def main():
    out = solve()
    print(f"{out['cities']} cities, {out['people']/1e9:.1f} billion people")
    print("Table 4: modeled round-trip time (ms)\n  sites   mean    p95")
    for k, r in out["sites"].items():
        print(f"  {k:>5} {r['mean_ms']:6.0f} {r['p95_ms']:6.0f}")
    r1, r8 = out["sites"]["1"], out["sites"]["8"]
    n = (r1["mean_ms"] - r8["mean_ms"]) / (r8["neighbor_ms"] - 0.5)
    print(f"One campus is faster above {n:.1f} serial exchanges between sites")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
