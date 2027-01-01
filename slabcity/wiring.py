#!/usr/bin/env python3
"""Is there room in the metal for the data of mixed tiles, and how small must tiles be?

power_delivery.py spreads each matrix over a region that it shares with others. It takes
the current as even, which holds only for small tiles: each tile still draws the full
pulse. This script adds the size of the tiles and the wires between them.

Layout: the region is a grid of cells, and each cell holds one tile of every matrix. The
tiles of a matrix keep their order, so a tile's row and column in the matrix are its row
and column in the region. Inputs run down the columns. Sums run along the rows and grow
by one tile's result at each cell. A bus can serve all matrices of the region, because
only one is at work at a time.
"""
import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import splu

import cache_memory as cm
import power_delivery as pd
import rom_speed as rs
import slabmodel as m

# --- Published. Sources are in README.md -------------------------------------------
DELAY_S_MM = 155e-12                # wire with repeaters, 28 nm
MIN_PITCH_UM = 0.09                 # closest wires in the lower layers, 28 nm
SLICES = 144                        # independent parts of an FSDB macro

# --- Assumptions -------------------------------------------------------------------
PITCH_UM = 2 * MIN_PITCH_UM         # twice the closest, for speed
TRACKS = 0.5                        # share of a layer's tracks that data can use
WIRE_HZ = rs.FSDB_HZ                # one bit per wire and cycle
TRANSFER = 0.1                      # inputs, and again sums, take this share of a read
END_UM2 = 10.0                      # adder and register for each wire, at each tile
DETOUR = 4 / 3                      # bus, plus on average 1/3 cell from it to the tile
SIDE = math.sqrt(m.WEIGHTS / pd.MATRICES)       # rows and columns of a square matrix


# --- Geometry ----------------------------------------------------------------------
def tile_mm(rom, parts=1):
    """Width of a macro as large as FSDB's, cut into parts."""
    return math.sqrt(pd.TILE_WEIGHTS / parts * m.SLAB_WEIGHT_BITS / rom.bits_mm2)


def cell_mm(tile, g):
    """Distance between tiles of one matrix, with as much memory as ROM around them."""
    return tile * math.sqrt(g * m.AREA_FACTOR)


def region_mm(rom, g):
    return math.sqrt(g * rs.rom_cm2(rom) * 100 / pd.MATRICES * m.AREA_FACTOR)


# --- Wires -------------------------------------------------------------------------
def wires(rom, bits):
    """To carry that many bits for each row or column of a matrix in time."""
    return SIDE * bits / (TRANSFER * rom.read_s * WIRE_HZ)


def layer_share(rom, g, shared=True):
    """Of the usable tracks of one layer, for the sums, which need the most."""
    n = wires(rom, pd.SUM_BITS) * DETOUR * (1 if shared else g)
    return n * PITCH_UM * 1e-3 / region_mm(rom, g) / TRACKS


def wire_j_per_token(rom, g):
    bits = SIDE * (pd.INPUT_BITS + pd.SUM_BITS) * pd.MATRICES
    return bits * region_mm(rom, g) * DETOUR * cm.WIRE_J_BIT_MM


def end_share(rom, tile):
    """Area of the adders and registers at a tile, over the tile."""
    rows = math.sqrt(tile ** 2 * rom.bits_mm2 / m.SLAB_WEIGHT_BITS)
    n = rows * (pd.INPUT_BITS + pd.SUM_BITS) / (TRANSFER * rom.read_s * WIRE_HZ)
    return n * END_UM2 * 1e-6 / tile ** 2


def crossing_s(rom, g, tile):
    """For a sum to cross the region: flight, and one cycle at each tile."""
    return region_mm(rom, g) * DELAY_S_MM + region_mm(rom, g) / cell_mm(tile, g) / WIRE_HZ


# --- Supply pads under tiles ---------------------------------------------------------
@lru_cache
def pad_grid(pads=3, n=150):
    """(solver, nodes without pad) for pads x pads supply pads on a repeating sheet."""
    ring = diags([1.0, 1.0, 1.0, 1.0], [-1, 1, n - 1, 1 - n], shape=(n, n))
    lap = 2 * eye(n) - ring
    a = (kron(lap, eye(n)) + kron(eye(n), lap)).tocsc()
    x = ((np.arange(n) + 0.5) / n * pads) % 1       # a pad in the middle of each pitch
    x = np.abs(x - 0.5) < pd.PAD_SHARE / 2
    free = np.flatnonzero(~np.outer(x, x).ravel())
    return splu(a[free][:, free]), free


def pad_loss_v(a_mm2, tile, cell, pitch, pads=3, n=150):
    """Largest loss when one tile lies as far from the pads as it can."""
    size = pads * pitch
    per_side = max(1, math.ceil(size / cell))       # rounds up, so never too few tiles
    edges = np.arange(n + 1) / n * size
    cover = np.zeros(n)
    for k in range(per_side):
        mid = (pitch + k * size / per_side) % size  # 0, 1, 2 .. pitches: between pads
        for shift in (-size, 0, size):
            lo, hi = mid + shift - tile / 2, mid + shift + tile / 2
            cover += np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0, None)
    solver, free = pad_grid(pads, n)
    v = solver.solve(a_mm2 * np.outer(cover, cover).ravel()[free])
    return pd.SHEET_OHM * v.max()


def pad_pitch_mm(a_mm2, tile, cell):
    """Farthest pads that keep the loss within the limit."""
    return brentq(lambda p: pad_loss_v(a_mm2, tile, cell, p) - pd.DIP, 0.05, 40, xtol=0.01)


# --- Dip under tiles -----------------------------------------------------------------
def dip_v(a_mm2, tile, cell, farad_mm2, hz):
    """Largest dip in the middle of a tile after a sudden start.

    As in power_delivery.py, with regulators everywhere, but the charge has to reach the
    tile through the sheet. Solved for each wave of the repeating pattern of tiles.
    """
    w = 2 * math.pi * hz / math.sqrt(2 + math.sqrt(5))
    k = np.arange(min(300, math.ceil(6 * cell / tile)) + 1)
    one = tile / cell * np.sinc(k * tile / cell) * np.where(k, 2, 1)
    load = np.outer(one, one)
    k2 = (2 * np.pi / cell) ** 2 * np.add.outer(k ** 2, k ** 2)
    b = w + k2 / (pd.SHEET_OHM * farad_mm2) / 2
    root = np.sqrt(np.maximum(b ** 2 - w ** 2, (1e-6 * w) ** 2))
    slow = w ** 2 / (b + root)
    worst = 0.0
    for t in np.logspace(-2.5, 0.7, 80) / w:
        v = np.exp(-slow * t) * -np.expm1(-2 * root * t) / (2 * root)
        worst = max(worst, (load * v).sum())
    return a_mm2 / farad_mm2 * worst


def bandwidth(a_mm2, tile, cell, farad_mm2):
    return 10 ** brentq(lambda x: math.log(dip_v(a_mm2, tile, cell, farad_mm2, 10 ** x)
                                           / pd.DIP), 4, 11, xtol=1e-3)


# --- Output ------------------------------------------------------------------------
PARTS = (1, 4, 16, SLICES)


def row(rom, g, parts):
    a, tile = pd.pulse_a_mm2(rom), tile_mm(rom, parts)
    cell = cell_mm(tile, g)
    return dict(rom=rom.name, matrices=g, tile_mm=tile, cell_mm=cell,
                pad_pitch_mm=pad_pitch_mm(a, tile, cell),
                trench_mhz=bandwidth(a, tile, cell, pd.TRENCH_F_MM2) / 1e6,
                flat_mhz=bandwidth(a, tile, cell, pd.MIM_F_MM2) / 1e6,
                layer_shared=layer_share(rom, g), layer_own=layer_share(rom, g, False),
                wire_energy=wire_j_per_token(rom, g) / (m.WEIGHTS * rs.PAPER_J),
                adders_area=end_share(rom, tile), crossing_ns=crossing_s(rom, g, tile) * 1e9)


def tables():
    rows = []
    for r in (rs.FSDB, rs.DSC_ROM):
        print(f"\n{r.name}: {pd.pulse_a_mm2(r):.1f} A/mm2 in a tile, read {r.read_s * 1e6:.1f}"
              f" us, {wires(r, pd.SUM_BITS):,.0f} wires for sums\n"
              "  matrices  region |  one layer used by wires | wire   |\n"
              "  mixed         mm |  shared    one per matrix | energy |")
        for g in sorted({1, 4, 16, 64, pd.smooth_g(r)}):
            print(f"  {g:>8}{region_mm(r, g):>9.0f} |{layer_share(r, g):>8.1%}"
                  f"{layer_share(r, g, False):>18.0%} |"
                  f"{wire_j_per_token(r, g) / (m.WEIGHTS * rs.PAPER_J):>7.1%} |")
        print("  matrices   tile  apart |   pads | regulators, MHz | adders | to cross\n"
              "  mixed        mm     mm |     mm | trench    flat  |   area |       ns")
        for g in sorted({16, pd.smooth_g(r)}):
            for parts in PARTS:
                d = row(r, g, parts)
                rows.append(d)
                print(f"  {g:>8}{d['tile_mm']:>7.2f}{d['cell_mm']:>7.1f} |"
                      f"{d['pad_pitch_mm']:>7.1f} |{d['trench_mhz']:>7.2g}"
                      f"{d['flat_mhz']:>8.2g}  |{d['adders_area']:>7.1%} |"
                      f"{d['crossing_ns']:>9.0f}")
    return rows


def draw(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    plain = FuncFormatter(lambda x, _: f"{x:g}")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    r, blue, brown, grey = rs.FSDB, "#1F5F8B", "#A3761B", "#6B6B6B"

    ax, sizes = axes[0], [1, 2, 4, 8, 16, 32, 64, pd.smooth_g(r)]
    ax.plot(sizes, [100 * layer_share(r, g, False) for g in sizes], color=brown, marker="^",
            linestyle="--", label="each matrix has its own wires")
    ax.plot(sizes, [100 * layer_share(r, g) for g in sizes], color=blue, marker="s",
            label="matrices of a region share wires")
    ax.axhline(100, color=grey, linewidth=1.1, linestyle="-.", label="one layer is full")
    ax.set(title="Estimated: metal used by data, FSDB", ylim=(0.3, 300),
           xlabel="matrices mixed in one region", ylabel="usable tracks of one layer (%)")
    ticks = [((1, 4, 16, 64), (1, 10, 100))]

    ax, a = axes[1], pd.pulse_a_mm2(r)
    tiles = np.geomspace(tile_mm(r, SLICES), tile_mm(r), 12)
    for g, color, marker in ((16, brown, "^"), (pd.smooth_g(r), blue, "s")):
        ax.plot(tiles, [pad_pitch_mm(a, s, cell_mm(s, g)) for s in tiles], color=color,
                marker=marker, markersize=5, label=f"{g} matrices mixed")
    ax.set(title="Estimated: supply pads that small tiles allow, FSDB",
           xlabel="width of a tile (mm)", ylabel="farthest distance of pads (mm)",
           ylim=(0.5, 20))
    ticks.append(((0.1, 0.2, 0.5, 1), (0.5, 1, 2, 5, 10, 20)))

    for ax, (xs, ys) in zip(axes, ticks):
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis, at in ((ax.xaxis, xs), (ax.yaxis, ys)):
            axis.set_major_locator(FixedLocator(at))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(plain)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("build"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = tables()
    with open(a.out / "wiring.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in d.items()}
                    for d in rows)
    draw(a.out / "wiring.png")


if __name__ == "__main__":
    main()
