#!/usr/bin/env python3
"""Turn a defect scan into cells to avoid, routes around them, and an entropy budget.

A scan counts hard and mild defects in 1 mm2 blocks, 25 to a cell. A block with a hard
defect is switched off. A cell with too few working blocks is dead. The scans here are
random draws, not measurements.
"""
import argparse
from collections import deque
from dataclasses import dataclass

import numpy as np

BLOCKS = 5                      # blocks along each side of a cell
# Assumptions, to be replaced by measurements (paper, Appendix B)
HARD_SHARE = 0.7                # share of defects that break a block
CLUSTERING = 2.0                # negative-binomial alpha; smaller means more clustered
MIN_WORKING = 0.8               # a cell below this share of working blocks is dead
RNG_MIN_SOURCES = 2             # mild defects needed to give a cell over to entropy
SAMPLE_HZ = 1e6                 # samples per second from one source
MIN_ENTROPY = 0.1               # bits per sample, before conditioning
CONDITIONING = 0.5              # share of input entropy credited after conditioning


@dataclass
class Scan:
    hard: np.ndarray            # defects per block
    mild: np.ndarray


def scan(cells, per_cm2, seed=1):
    """Random defect scan for a (rows, columns) grid of cells."""
    rng = np.random.default_rng(seed)
    per_block = per_cm2 / 100
    rate = rng.gamma(CLUSTERING, per_block / CLUSTERING, cells)
    rate = rate.repeat(BLOCKS, 0).repeat(BLOCKS, 1)
    return Scan(rng.poisson(rate * HARD_SHARE), rng.poisson(rate * (1 - HARD_SHARE)))


def per_cell(blocks):
    h, w = blocks.shape
    return blocks.reshape(h // BLOCKS, BLOCKS, w // BLOCKS, BLOCKS).sum((1, 3))


class Harvest:
    def __init__(self, s):
        self.good_share = 1 - per_cell(s.hard > 0) / BLOCKS ** 2
        self.dead = self.good_share < MIN_WORKING
        self.sources = per_cell((s.mild > 0) & (s.hard == 0))
        self.rng = (self.sources >= RNG_MIN_SOURCES) & ~self.dead

    def entropy_bits_s(self):
        """Conditioned entropy per second from the cells given over to it."""
        return float(self.sources[self.rng].sum() * SAMPLE_HZ * MIN_ENTROPY * CONDITIONING)


def hops_from(blocked, start):
    """Shortest hop count from start to every cell on a mesh; -1 if unreachable."""
    h, w = blocked.shape
    dist = np.full((h, w), -1)
    dist[start] = 0
    queue = deque([start])
    while queue:
        y, x = queue.popleft()
        for ny, nx in ((y, x + 1), (y + 1, x), (y, x - 1), (y - 1, x)):
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] < 0 and not blocked[ny, nx]:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((ny, nx))
    return dist


def xy_route_ok(blocked, a, b):
    """True if the fixed route (along the row, then the column) meets no dead cell."""
    (ay, ax), (by, bx) = a, b
    return not (blocked[ay, min(ax, bx):max(ax, bx) + 1].any()
                or blocked[min(ay, by):max(ay, by) + 1, bx].any())


def route_stats(blocked, sources=20, targets=200, seed=1):
    """Compare fixed and adaptive routing between random working cells."""
    rng = np.random.default_rng(seed)
    alive = np.argwhere(~blocked)
    fixed = reached = total = 0
    extra = []
    for a in map(tuple, alive[rng.choice(len(alive), sources)]):
        dist = hops_from(blocked, a)
        for b in map(tuple, alive[rng.choice(len(alive), targets)]):
            straight = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if not straight:
                continue
            total += 1
            fixed += xy_route_ok(blocked, a, b)
            if dist[b] >= 0:
                reached += 1
                extra.append(dist[b] / straight - 1)
    return {"fixed_ok": fixed / total, "adaptive_ok": reached / total,
            "extra_hops": float(np.mean(extra))}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cells", type=int, default=168, help="cells along each side (5 mm each)")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    print("defects  working  dead    fixed    adaptive  extra  entropy")
    print("per cm2  blocks   cells   routes   routes    hops   Mbit/s")
    for density in (0.1, 1, 3, 10):
        h = Harvest(scan((a.cells, a.cells), density, a.seed))
        r = route_stats(h.dead, seed=a.seed)
        print(f"{density:7g}  {h.good_share.mean():6.1%}  {h.dead.mean():6.2%}  {r['fixed_ok']:6.1%}  "
              f"{r['adaptive_ok']:7.1%}  {r['extra_hops']:5.1%}  {h.entropy_bits_s()/1e6:7.2f}")


if __name__ == "__main__":
    main()
