#!/usr/bin/env python3
"""Can a slab be supplied with the current that its ROM arrays take in pulses?

In rom_speed.py only a few matrices of a model compute at any moment, and each takes far
more than the average power while it does. This script looks at three things that could
go wrong: the current per area, the voltage lost in the wires of the slab, and the
voltage dip before the regulators react. It also tests a remedy: cut every matrix into
tiles and mix the tiles of g matrices, which follow each other in the model, over one
region. The region then takes 1/g of the pulse, and the values travel further. The current is taken
as even within a region, which holds for small tiles only: see wiring.py.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve

import cache_memory as cm
import rom_speed as rs
import slabmodel as m

VOLTS = m.VOLTS[rs.NODE]
DIP = 0.05 * VOLTS                  # assumption: allowed for each kind of voltage loss
MATRICES = m.LAYERS * rs.SERIAL_MATRICES        # taken as equally large

# --- Published parts. Sources are in README.md -----------------------------------
DEMONSTRATED_A_MM2 = (1.0, 2.0)     # accelerators today; vertical supply at over 80%
MIM_F_MM2 = 3.5e-6 / 200            # flat capacitor in an interposer, 2014
TRENCH_F_MM2 = 340e-9               # deep trench capacitor in an interposer, 2019
ON_CHIP_HZ = 80e6                   # bandwidth of Intel's on-chip regulators, 22 nm

# --- Assumptions -----------------------------------------------------------------
METAL_UM, METAL_SHARE = 3.0, 0.5    # top copper layer; half for supply, half for return
COPPER_OHM_UM = 0.0172
SHEET_OHM = 2 * COPPER_OHM_UM / (METAL_UM * METAL_SHARE)        # supply plus return
PAD_SHARE = 0.1                     # width of a supply pad over the distance of two pads
RAMP = 0.05                         # share of a read over which an array starts up
TILE_WEIGHTS = 37.75e6 / 4          # one FSDB macro
INPUT_BITS, SUM_BITS = 8, 24


# --- Current ---------------------------------------------------------------------
def pulse_a_mm2(rom, weight_j=rs.PAPER_J):
    """While an array computes, if all energy of a token is spent in the arrays."""
    return m.WEIGHTS * weight_j / (rs.rom_cm2(rom) * 100) / rom.read_s / VOLTS


def average_a_mm2():
    return m.COOLING_W_CM2 / 100 / VOLTS


def schedule(rom, memory=cm.MRAM):
    """(conversations, cache read per layer in units of a matrix read, matrices)"""
    n = max(1, round(rs.conversations(rom, memory)))
    return n, rs.READ_S[memory.name] / n / rom.read_s


def busy(rom, offsets, steps=40, memory=cm.MRAM):
    """Which matrix each conversation uses at each time; -1 while it reads its cache."""
    _, gap = schedule(rom, memory)
    layer = gap + rs.SERIAL_MATRICES
    t = np.arange(round(m.LAYERS * layer * steps)) / steps
    at = (t[:, None] + np.asarray(offsets) * m.LAYERS * layer) % (m.LAYERS * layer)
    inside = at % layer - gap
    return np.where(inside < 0, -1, (at // layer) * rs.SERIAL_MATRICES + np.floor(inside)
                    ).astype(int)


def region_peak(rom, g, offsets):
    """Largest current of any region of g matrices, as a share of one array's pulse."""
    use = busy(rom, offsets)
    most = 0
    for k in range(math.ceil(MATRICES / g)):
        most = max(most, ((use >= k * g) & (use < (k + 1) * g)).sum(axis=1).max())
    return most / g


def even(rom):
    n = schedule(rom)[0]
    return np.arange(n) / n


def scattered(rom, rng):
    """Random starting points at which no two conversations need the same matrix."""
    n = schedule(rom)[0]
    while True:
        offsets = rng.random(n)
        use = np.sort(busy(rom, offsets, steps=5), axis=1)
        if not ((use[:, 1:] == use[:, :-1]) & (use[:, 1:] >= 0)).any():
            return offsets


def smooth_g(rom):
    """Matrices per region at which, evenly spaced, each region has one at work."""
    return math.floor(MATRICES / schedule(rom)[0])


# --- Cost of mixing ----------------------------------------------------------------
def mixing_j_per_token(rom, g):
    """To carry the inputs and sums of every tile half the width of its region."""
    region_mm2 = g * rs.rom_cm2(rom) * 100 / MATRICES * m.AREA_FACTOR
    tiles = m.WEIGHTS / TILE_WEIGHTS
    bits = tiles * math.sqrt(TILE_WEIGHTS) * (INPUT_BITS + SUM_BITS)
    return bits * cm.WIRE_J_BIT_MM * math.sqrt(region_mm2) / 2


# --- Voltage lost in the metal -----------------------------------------------------
def grid_factor(n=100, pad_share=PAD_SHARE):
    """Largest loss under one pad's square, over (current/area x sheet ohms x pitch^2)."""
    d = diags([np.ones(n - 1)] * 2, [-1, 1]).tolil()
    lap = diags(np.asarray(d.sum(axis=1)).ravel()) - d      # mirror edges
    a = (kron(lap, eye(n)) + kron(eye(n), lap)).tocsr()
    x = np.abs((np.arange(n) + 0.5) / n - 0.5) < pad_share / 2
    free = np.flatnonzero(~np.outer(x, x).ravel())
    v = spsolve(a[free][:, free].tocsc(), np.full(len(free), 1 / n ** 2))
    return v.max()


def pad_pitch_mm(a_mm2, factor):
    return math.sqrt(DIP / (factor * a_mm2 * SHEET_OHM))


# --- Voltage dip before the regulator reacts ---------------------------------------
def dip_v(a_mm2, farad_mm2, hz, ramp_s=0.0):
    """Largest dip after a load that rises over ramp_s.

    Ideal critically damped regulator: dV/dt = -load/C - 2 w V - w^2 (integral of V).
    """
    w = 2 * math.pi * hz / math.sqrt(2 + math.sqrt(5))      # hz is where loop gain is 1
    if not ramp_s:
        return a_mm2 / farad_mm2 / (w * math.e)

    def rise(t):                    # integral of t exp(-w t)
        return (1 - (1 + w * t) * math.exp(-w * t)) / w ** 2 if t > 0 else 0.0
    top = ramp_s + 2 / w
    found = minimize_scalar(lambda t: -(rise(t) - rise(t - ramp_s)), method="bounded",
                            bounds=(ramp_s * 0.5, top), options={"xatol": top * 1e-6})
    return a_mm2 / farad_mm2 / ramp_s * -found.fun


def capacitance(a_mm2, hz, ramp_s=0.0):
    """F/mm2 that keeps the dip within DIP."""
    return dip_v(a_mm2, 1.0, hz, ramp_s) / DIP


def bandwidth(a_mm2, farad_mm2, ramp_s=0.0):
    """Slowest regulator, in Hz, that keeps the dip within DIP."""
    return 10 ** brentq(lambda x: math.log(dip_v(a_mm2, farad_mm2, 10 ** x, ramp_s) / DIP),
                        2, 12)


# --- Output ------------------------------------------------------------------------
def cases(rom):
    return (1, smooth_g(rom))


def tables(seeds=200):
    factor = grid_factor()
    print(f"Average {average_a_mm2():.2f} A/mm2 at {m.COOLING_W_CM2:g} W/cm2 and {VOLTS} V; "
          f"{DIP * 1e3:.0f} mV may be lost in the metal and {DIP * 1e3:.0f} mV in a dip.\n"
          "Current is taken as even within a region: see wiring.py for the size of tiles")
    for r in (rs.FSDB, rs.DSC_ROM):
        n, _ = schedule(r)
        print(f"\n{r.name}: {n} conversations, {MATRICES} matrices of "
              f"{rs.rom_cm2(r) * 100 / MATRICES:.0f} mm2, "
              f"{rs.rom_cm2(r) * m.COOLING_W_CM2:.0f} W in all")
        print("  pulse, A/mm2: " + ", ".join(
            f"{pulse_a_mm2(r, j):.2g} at {j * 1e12:.2f} pJ per weight"
            for j in (rs.IDEAL_J, rs.PAPER_J, rs.HC1_J)))
        whole = m.WEIGHTS * rs.PAPER_J
        rng = np.random.default_rng(1)
        for g in cases(r):
            a = pulse_a_mm2(r) * region_peak(r, g, even(r))
            ramp = RAMP * r.read_s
            print(f"  {g} per region: {a:.2g} A/mm2; supply pads every "
                  f"{pad_pitch_mm(a, factor):.1f} mm; mixing adds "
                  f"{mixing_j_per_token(r, g) / whole:.1%} energy")
            for name, c in (("flat", MIM_F_MM2), ("trench", TRENCH_F_MM2)):
                print(f"    with {name} capacitors ({c * 1e9:.3g} nF/mm2) regulators need "
                      f"{bandwidth(a, c) / 1e6:.2g} MHz, or {bandwidth(a, c, ramp) / 1e6:.2g} "
                      f"MHz if arrays start over {ramp * 1e9:.0f} ns")
            if g > 1:
                p = [pulse_a_mm2(r) * region_peak(r, g, scattered(r, rng))
                     for _ in range(seeds)]
                print(f"    conversations at random places instead of evenly spaced: median "
                      f"{np.median(p):.2g}, worst of {seeds} {max(p):.2g} A/mm2")
        q = pulse_a_mm2(r) * r.read_s
        print(f"  A whole pulse is {q * 1e6:.1f} uC/mm2; trench capacitors give "
              f"{TRENCH_F_MM2 * DIP * 1e6:.3f} within the allowed dip")


def draw(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    plain = FuncFormatter(lambda x, _: f"{x:g}")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    blue, green, grey = "#1F5F8B", "#3C7D4F", "#6B6B6B"

    ax = axes[0]
    for r, color, marker in ((rs.FSDB, blue, "s"), (rs.DSC_ROM, green, "D")):
        sizes = sorted({1, 2, 4, 8, 16, 32, 64, 160, MATRICES, smooth_g(r)})
        ax.plot(sizes, [pulse_a_mm2(r) * region_peak(r, g, even(r)) for g in sizes],
                color=color, marker=marker, markersize=5,
                label=f"{r.name}, {schedule(r)[0]} conversations")
    ax.axhspan(*DEMONSTRATED_A_MM2, color=grey, alpha=0.25, linewidth=0,
               label="chips today (1) to demonstrated supply (2)")
    ax.axhline(average_a_mm2(), color=grey, linestyle="--", linewidth=1.1,
               label="average at 10 W/cm²")
    ax.set(title="Largest current in any region", xlabel="matrices mixed in one region",
           ylabel="current (A/mm²)", ylim=(0.07, 20))
    ticks = [((1, 4, 16, 64, 320), (0.1, 1, 10))]

    ax = axes[1]
    hz = np.logspace(4.7, 8.5, 60)
    r, ramp = rs.FSDB, RAMP * rs.FSDB.read_s
    for g, color in zip(cases(r), ("#A3761B", blue)):
        a = pulse_a_mm2(r) * region_peak(r, g, even(r))
        name = "unmixed" if g == 1 else f"{g} matrices mixed"
        ax.plot(hz / 1e6, [capacitance(a, f) * 1e9 for f in hz], color=color,
                label=f"{name}, sudden start")
        ax.plot(hz / 1e6, [capacitance(a, f, ramp) * 1e9 for f in hz], color=color,
                linestyle="--", label=f"{name}, start over {ramp * 1e9:.0f} ns")
    ax.axhline(TRENCH_F_MM2 * 1e9, color=grey, linestyle="-.", linewidth=1.1,
               label="trench capacitor, 340 nF/mm²")
    ax.axhline(MIM_F_MM2 * 1e9, color=grey, linestyle=":", linewidth=1.3,
               label="flat capacitor, 17.5 nF/mm²")
    ax.axvline(ON_CHIP_HZ / 1e6, color="black", linewidth=0.9,
               label="Intel's on-chip regulators, 80 MHz")
    ax.set(title="Estimated: capacitance to limit the dip, FSDB",
           xlabel="regulator bandwidth (MHz)", ylabel="capacitance (nF/mm²)", ylim=(1, 1e5))
    ticks.append(((0.1, 1, 10, 100), (1, 10, 100, 1000, 10000, 100000)))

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
    tables()
    with open(a.out / "power_delivery.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rom", "matrices_per_region", "peak_a_mm2", "mixing_mj_per_token"])
        for r in (rs.FSDB, rs.DSC_ROM):
            for g in range(1, MATRICES + 1):
                w.writerow([r.name, g, f"{pulse_a_mm2(r) * region_peak(r, g, even(r)):.4g}",
                            f"{mixing_j_per_token(r, g) * 1e3:.4g}"])
    draw(a.out / "power_delivery.png")


if __name__ == "__main__":
    main()
