#!/usr/bin/env python3
"""Map of a slab: what each cell holds, how districts are placed, and how full it gets.

The slab is a mosaic of square tiles. A cell is 5 mm on a side. Written ROM cannot
be erased, so a retired district never becomes free again.
"""
import argparse
import csv
import heapq
from enum import IntEnum
from pathlib import Path

import numpy as np

import slabmodel as m

CELL_MM = 5
CELL_CM2 = (CELL_MM / 10) ** 2
TILE_CELLS = 42                 # 210 mm, about the largest square in a 300 mm wafer


class District(IntEnum):
    FREE = 0
    ROM_WEIGHTS = 1
    SCRATCHPAD = 2
    COLD_DB = 3
    DEFECT_RNG = 4
    STITCH_BOUNDARY = 5
    DEAD = 6
    RETIRED = 7


class SlabMap:
    """2D grid of District values, plus the usable share of each cell."""

    def __init__(self, tiles_x=4, tiles_y=4):
        self.shape = (tiles_y * TILE_CELLS, tiles_x * TILE_CELLS)
        self.kind = np.zeros(self.shape, dtype=np.int8)
        self.good = np.ones(self.shape)         # share of a cell that works
        self.owner = np.full(self.shape, -1)    # district number
        self.kind[TILE_CELLS::TILE_CELLS, :] = District.STITCH_BOUNDARY
        self.kind[:, TILE_CELLS::TILE_CELLS] = District.STITCH_BOUNDARY
        self.next_id = 0

    def apply_defects(self, harvest):
        """Take dead cells, entropy cells and lost area from defect_harvest.Harvest."""
        inside = self.kind == District.FREE
        self.good = harvest.good_share.copy()
        self.kind[inside & harvest.dead] = District.DEAD
        self.kind[inside & harvest.rng & ~harvest.dead] = District.DEFECT_RNG

    def area_cm2(self, kind):
        return float(self.good[self.kind == kind].sum() * CELL_CM2)

    # --- placement ----------------------------------------------------------------
    def _commit(self, cells, kind):
        ys, xs = zip(*cells)
        self.kind[ys, xs] = kind
        self.owner[ys, xs] = self.next_id
        self.next_id += 1
        return self.next_id - 1

    def _neighbors(self, y, x):
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            if 0 <= y + dy < self.shape[0] and 0 <= x + dx < self.shape[1]:
                yield y + dy, x + dx

    def place_flexible(self, area_cm2, kind=District.ROM_WEIGHTS):
        """Grow a compact region around whatever is in the way. Returns an id or None.

        A region may cross a stitch boundary but does not use its area.
        """
        tried = np.zeros(self.shape, dtype=bool)
        free = self.kind == District.FREE
        order = np.add.outer(np.arange(self.shape[0]), np.arange(self.shape[1]))
        while (free & ~tried).any():
            start = np.where(free & ~tried, order, order.max() + 1).argmin()
            y0, x0 = np.unravel_index(start, self.shape)
            heap, seen, cells, got = [(0, y0, x0)], {(y0, x0)}, [], 0.0
            while heap and got < area_cm2:
                _, y, x = heapq.heappop(heap)
                if free[y, x]:
                    cells.append((y, x))
                    got += self.good[y, x] * CELL_CM2
                for n in self._neighbors(y, x):
                    if n not in seen and (free[n] or self.kind[n] == District.STITCH_BOUNDARY):
                        seen.add(n)
                        heapq.heappush(heap, ((n[0] - y0) ** 2 + (n[1] - x0) ** 2, *n))
            if got >= area_cm2:
                return self._commit(cells, kind)
            for c in cells:             # this whole pocket is too small
                tried[c] = True
        return None

    def place_rigid(self, area_cm2, kind=District.ROM_WEIGHTS):
        """Place an unbroken rectangle of free cells inside one tile, or return None."""
        need = int(np.ceil(area_cm2 / CELL_CM2))
        blocked = np.pad((self.kind != District.FREE).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        for h in range(TILE_CELLS, 0, -1):
            w = -(-need // h)
            if w > TILE_CELLS or w > 3 * h or h > 3 * w:
                continue
            s = blocked[h:, w:] - blocked[:-h, w:] - blocked[h:, :-w] + blocked[:-h, :-w]
            hits = np.argwhere(s == 0)
            if len(hits):
                y, x = hits[0]
                return self._commit([(i, j) for i in range(y, y + h) for j in range(x, x + w)], kind)
        return None

    def retire(self, ident):
        self.kind[self.owner == ident] = District.RETIRED

    # --- fragmentation --------------------------------------------------------------
    def free_pockets(self):
        """Usable area (cm2) of each connected free region, largest first."""
        free = self.kind == District.FREE
        link = free | (self.kind == District.STITCH_BOUNDARY)
        seen, out = np.zeros(self.shape, dtype=bool), []
        for start in map(tuple, np.argwhere(free)):
            if seen[start]:
                continue
            seen[start], stack, total = True, [start], 0.0
            while stack:
                c = stack.pop()
                total += self.good[c] * CELL_CM2 if free[c] else 0.0
                for n in self._neighbors(*c):
                    if link[n] and not seen[n]:
                        seen[n] = True
                        stack.append(n)
            out.append(total)
        return sorted(out, reverse=True)

    def spread_mm(self, idents):
        """Mean Manhattan distance between the centers of the given districts."""
        c = np.array([np.argwhere(self.owner == i).mean(0) for i in idents])
        if len(c) < 2:
            return 0.0
        d = np.abs(c[:, None] - c[None]).sum(-1)
        return float(d.sum() / (len(c) * (len(c) - 1)) * CELL_MM)

    def distance_mm(self, a, b):
        """Manhattan distance between the centers of all cells of two kinds."""
        ca, cb = (np.argwhere(self.kind == k).mean(0) for k in (a, b))
        return float(np.abs(ca - cb).sum() * CELL_MM)


def history(slab, area_cm2, models=4, months=12, rigid=False, memory_cm2=0.0):
    """Reprint each of several models every `months` until the slab is full.

    `area_cm2` is retired with each version. `memory_cm2` is rewritable, so each model
    gets it once and keeps it.
    """
    place = slab.place_rigid if rigid else slab.place_flexible
    live, rows, prints = {}, [], 0
    while True:
        slot = prints % models
        if slot not in live and memory_cm2 and place(memory_cm2, District.SCRATCHPAD) is None:
            return rows
        ident = place(area_cm2)
        if ident is None:
            return rows
        if slot in live:
            slab.retire(live[slot])
        live[slot] = ident
        prints += 1
        pockets = slab.free_pockets()
        free = sum(pockets)
        rows.append({
            "print": prints,
            "years": max(0, (prints - models)) / models * months / 12,
            "free_cm2": round(free, 1),
            "stranded_share": round(sum(p for p in pockets if p < area_cm2) / free, 3) if free else 0,
            "live_spread_mm": round(slab.spread_mm(list(live.values())), 1),
        })


def draw(slab, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    colors = ["#f2f2f2", "#0072b2", "#009e73", "#56b4e9", "#cc79a7", "#ffffff", "#222222", "#b8b8b8"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    w, h = slab.shape[1] * CELL_MM / 10, slab.shape[0] * CELL_MM / 10
    ax.imshow(slab.kind, cmap=ListedColormap(colors), vmin=-0.5, vmax=7.5,
              extent=(0, w, 0, h), interpolation="nearest")
    edge = np.zeros(slab.shape, dtype=bool)
    edge[:, 1:] |= slab.owner[:, 1:] != slab.owner[:, :-1]
    edge[1:, :] |= slab.owner[1:, :] != slab.owner[:-1, :]
    ax.imshow(np.where(edge & (slab.owner >= 0), 1.0, np.nan), cmap=ListedColormap(["#ffffff"]),
              alpha=0.55, extent=(0, w, 0, h), interpolation="nearest")
    ax.set(xlabel="cm", ylabel="cm", title=title)
    present = [d for d in District if (slab.kind == d).any()]
    ax.legend(handles=[Patch(facecolor=colors[d], edgecolor="#888888",
                             label=d.name.replace("_", " ").capitalize().replace("Rom", "ROM").replace("rng", "RNG"))
                       for d in present], loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    from defect_harvest import Harvest, scan
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--tiles", type=int, default=4, help="tiles along each side")
    p.add_argument("--models", type=int, default=4, help="models kept in service")
    p.add_argument("--months", type=float, default=12, help="months between versions of a model")
    p.add_argument("--node", type=int, default=28, choices=(65, 28))
    p.add_argument("--context", type=int, default=4096,
                   help="tokens per conversation, for the reused cache memory (28 nm only)")
    p.add_argument("--density", type=float, default=0.1, help="defects per cm2")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("build"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    area = m.district(a.node)["area_cm2"]

    for policy in ("rigid", "flexible"):
        slab = SlabMap(a.tiles, a.tiles)
        slab.apply_defects(Harvest(scan(slab.shape, a.density, a.seed)))
        usable = slab.area_cm2(District.FREE)
        rows = history(slab, area, a.models, a.months, policy == "rigid")
        if not rows:
            print(f"{policy:<9} no {area:.0f} cm2 district fits")
            continue
        with open(a.out / f"history_{policy}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)
        last = rows[-1]
        print(f"{policy:<9} {last['print']:>3} districts printed, {last['print']*area/usable:4.0%} of usable "
              f"area used, full after {last['years']:.1f} years, live models {last['live_spread_mm']:.0f} mm apart")
        draw(slab, a.out / f"slab_{policy}.png", f"{policy.capitalize()} placement, when full")
    if a.node == 28:
        import cache_memory as cm
        rom, burst = cm.rom_cm2(), cm.BURSTS[1]
        memory = cm.cache_cm2(cm.MRAM, a.context, burst)
        slab = SlabMap(a.tiles, a.tiles)
        slab.apply_defects(Harvest(scan(slab.shape, a.density, a.seed)))
        rows = history(slab, rom, a.models, a.months, memory_cm2=memory)
        if rows:
            print(f"With {memory:.0f} cm2 of MRAM kept for each model ({a.context} tokens, "
                  f"{burst}x burst) and only the\n{rom:.0f} cm2 of ROM retired: "
                  f"{rows[-1]['print']} versions, full after {rows[-1]['years']:.1f} years")
            far = slab.distance_mm(District.SCRATCHPAD, District.ROM_WEIGHTS)
            print(f"By then ROM and memory are {far:.0f} mm apart, which costs "
                  f"{cm.travel_energy(far) * 1e3:.1f} mJ per token\n(ideal; the weights take "
                  f"{m.WEIGHTS * m.weight_energy(a.node) * 1e3:.0f} mJ)")
            draw(slab, a.out / "slab_reuse.png", "Memory kept, only ROM retired, when full")
    print(f"1 TB of ROM at {a.node} nm covers {m.rom_mm2(8e12, a.node)/1e6:.2f} m2, "
          f"against {usable/1e4:.2f} m2 usable on this slab")


if __name__ == "__main__":
    main()
