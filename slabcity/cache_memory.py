#!/usr/bin/env python3
"""How much memory a slab needs beside its ROM, and which kind.

Weights in ROM leave one large thing that changes: the attention cache (KV cache), the
stored context of every conversation in progress. This script works out, for the 70B
model of slabmodel.py at 28 nm, the area, energy and wear of holding it on the slab.
It also runs the smaller example of chip.py with and without a cache memory.

A model's layers work one after another. While one layer computes for a conversation,
the others are idle unless they have other conversations. To keep every layer busy, a
slab therefore needs one conversation per layer, whatever its speed. If a layer can
run faster than its cooling allows on average ("burst"), it needs fewer: it computes
quickly, then rests. That trades arithmetic for memory. The area of the extra
arithmetic, and leakage, are not counted here.
"""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import chip
import simulate
import slabmodel as m

NODE = 28
YEAR = 365 * m.DAY


@dataclass(frozen=True)
class Memory:
    name: str
    bits_mm2: float         # with its supporting circuits
    read_j: float           # per bit
    write_j: float
    retention_s: float = float("inf")       # must be rewritten this often
    writes: float = float("inf")            # each cell survives


# --- Published values, 28 nm. DOIs and links are in README.md --------------------
SRAM_CELL_MM2 = 0.127e-6            # VLSI 2009, 64 Mb test chip
SRAM_CELL_SHARE = 0.70              # ITRS 2012: share of an array that is cells
SRAM_J_045V = 52.5e-15              # measured at 0.45 V, 128 kb
SRAM = Memory("SRAM", SRAM_CELL_SHARE / SRAM_CELL_MM2,
              SRAM_J_045V * (m.VOLTS[NODE] / 0.45) ** 2,      # energy goes with V^2
              SRAM_J_045V * (m.VOLTS[NODE] / 0.45) ** 2)
# HyGain 2023: 50% denser than SRAM, half the energy, holds data for 350 us at 27 C
GAIN_CELL = Memory("gain cell", 1.5 * SRAM.bits_mm2, SRAM.read_j / 2, SRAM.write_j / 2,
                   retention_s=350e-6)
# Density: Everspin 1 Gb chip. Energy: Patrigeon 2019. Wear: Samsung 2019, at 105 C
# (1e10 at 85 C, 1e6 for the TSMC part of 2020)
MRAM = Memory("STT-MRAM", 9.75e6, 0.9e-12, 3e-12, writes=1e8)
HBM = Memory("HBM beside the slab", float("inf"), m.HBM_J_PER_BIT, m.HBM_J_PER_BIT)
ON_SLAB = (SRAM, GAIN_CELL, MRAM)
WIRE_J_BIT_MM = 15 * 20e-12 / 192 / 20      # 28 nm, 64-bit operands over a 20 mm chip

# --- Settings --------------------------------------------------------------------
CONTEXTS = (512, 1024, 2048, 4096, 8192, 16384, 32768)
BURSTS = (1, 4, 16)
VALUE_BITS = 16                     # as in the paper
REPLY = 500                         # tokens generated per conversation


def cache_bits(context, value_bits=VALUE_BITS):
    return m.kv_bits(context) * value_bits / 16


def rom_cm2():
    return m.rom_mm2(m.WEIGHTS * m.SLAB_WEIGHT_BITS, NODE) / 100


def conversations(burst=1):
    """In progress at once, to keep all layers busy or cooled to their limit."""
    return max(1, m.LAYERS / burst)


def cache_cm2(memory, context, burst=1, value_bits=VALUE_BITS):
    return conversations(burst) * cache_bits(context, value_bits) / memory.bits_mm2 / 100


def tokens_per_s():
    """Of the whole model, when the heat of the ROM area sets the pace."""
    return rom_cm2() * m.COOLING_W_CM2 / (m.KAPPA * m.WEIGHTS * m.weight_energy(NODE))


def token_energy(memory, context, burst=1, value_bits=VALUE_BITS, wire_mm=0.0):
    """Ideal J per token as (weights, cache reads, cache writes, refresh). The reply
    and an equal share of the prompt are written once."""
    bits = cache_bits(context, value_bits)
    read = bits * (memory.read_j + wire_mm * WIRE_J_BIT_MM)
    write = bits / REPLY * memory.write_j
    refresh = (conversations(burst) * bits * (memory.read_j + memory.write_j)
               / memory.retention_s / tokens_per_s())
    return m.WEIGHTS * m.weight_energy(NODE), read, write, refresh


def years_to_wear_out(memory, burst=1):
    """A cell is written once for each conversation that passes through it."""
    seconds = REPLY / (tokens_per_s() / conversations(burst))
    return memory.writes * seconds / YEAR


def layer_mm(memory, context, burst=1):
    """Side of the square that holds one layer's cache."""
    return (cache_cm2(memory, context, burst) * 100 / m.LAYERS) ** 0.5


def travel_energy(mm, value_bits=VALUE_BITS):
    """Ideal J per token to send each layer's query, key and value to its cache and the
    result back, when attention is computed in the cache memory."""
    values = 2 * m.HIDDEN + 2 * m.KV_HEADS * m.HEAD_DIM
    return m.LAYERS * values * value_bits * WIRE_J_BIT_MM * mm


def tables(value_bits):
    rate = tokens_per_s()
    print(f"70B model at {NODE} nm: ROM {rom_cm2():.0f} cm2, {rate:,.0f} tokens/s at "
          f"{m.COOLING_W_CM2:.0f} W/cm2")
    print("\nConversations in progress, and tokens/s for each")
    for b in BURSTS:
        print(f"  burst {b:>2}x {conversations(b):>6.0f} {rate / conversations(b):>8,.0f}")

    print(f"\nCache area over ROM area, {value_bits}-bit values")
    print(f"{'context':>9}  " + "".join(f"{x.name + f' {b}x':>15}" for x in (SRAM, MRAM)
                                       for b in BURSTS))
    for c in CONTEXTS:
        print(f"{c:>9}  " + "".join(f"{cache_cm2(x, c, b, value_bits) / rom_cm2():>15.2g}"
                                    for x in (SRAM, MRAM) for b in BURSTS))

    print(f"\nIdeal energy per token (mJ), burst {BURSTS[1]}x: weights, then cache by kind")
    print(f"{'context':>9}{'weights':>10}" + "".join(f"{x.name:>21}" for x in (*ON_SLAB, HBM)))
    for c in CONTEXTS:
        parts = [token_energy(x, c, BURSTS[1], value_bits) for x in (*ON_SLAB, HBM)]
        print(f"{c:>9}{parts[0][0] * 1e3:>10.3g}" + "".join(
            f"{sum(q[1:]) * 1e3:>21.3g}" for q in parts))
    c = 8192
    side = layer_mm(MRAM, c, BURSTS[1])
    far = token_energy(MRAM, c, BURSTS[1], value_bits, wire_mm=side)[1]
    near = token_energy(MRAM, c, BURSTS[1], value_bits)[1]
    print(f"\nAt {c} tokens one layer's MRAM is {side:.0f} mm across. Carrying the cache that "
          f"far to\nseparate arithmetic takes {far / near:.1f}x the energy of computing where "
          "it is stored.")
    print(f"\nYears until MRAM wears out, {REPLY}-token replies")
    for b in BURSTS:
        print(f"  burst {b:>2}x {years_to_wear_out(MRAM, b):>8.2g} at 1e8 writes (105 C), "
              f"{years_to_wear_out(replace(MRAM, writes=1e10), b):>8.2g} at 1e10 (85 C)")


# --- the same effect in the chip simulation --------------------------------------
FLIGHTS = (1, 2, 4, 8, 16)
CHIPS = {       # name: (place of the weights, cache memory per core in MB)
    "ROM, with cache memory": ("ROM", 80),
    "ROM, SRAM only": ("ROM", 0),
    "DRAM, with cache memory": ("DRAM", 80),
    "DRAM, SRAM only": ("DRAM", 0)}


def tokens_per_s_simulated(place, megabytes, flights, prompt=1024, output=3):
    w = chip.workload(prompt, output)
    c = replace(simulate.make_chip(place, w, simulate.HBM_TB_S),
                cache_bytes=megabytes << 20)
    passes = chip.run(w, c, flights=flights).passes
    return flights / simulate.settled(passes)["time_ns"] * 1e9


def simulate_chips():
    """Tokens/s against the number of conversations in the chip."""
    with ProcessPoolExecutor() as pool:
        jobs = {name: [pool.submit(tokens_per_s_simulated, *c, f) for f in FLIGHTS]
                for name, c in CHIPS.items()}
        return {name: [j.result() for j in js] for name, js in jobs.items()}


def draw(rates, value_bits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    plain = FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x >= 1000 else f"{x:g}")
    binary = FuncFormatter(lambda x, _: f"{x / 1024:g}k" if x >= 1024 else f"{x:g}")
    red, blue, green, gold = "#B5482A", "#1F5F8B", "#3C7D4F", "#A3761B"
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), layout="constrained")

    ax = axes[0]
    for (name, y), (color, marker, line) in zip(rates.items(), (
            (blue, "s", "-"), (blue, "D", ":"), (red, "o", "-"), (red, "v", ":"))):
        ax.plot(FLIGHTS, y, color=color, marker=marker, linestyle=line, label=name)
    ax.set(title="Simulated: 2.9B weights, 64 cores", xlabel="conversations in the chip",
           ylabel="tokens per second")
    ticks = [(FLIGHTS, (200, 500, 1000, 2000, 5000, 10000, 20000))]

    ax = axes[1]
    for memory, color, marker in ((SRAM, green, "^"), (MRAM, blue, "s")):
        for burst, line in ((1, "-"), (16, ":")):
            ax.plot(CONTEXTS, [cache_cm2(memory, c, burst, value_bits) for c in CONTEXTS],
                    color=color, marker=marker, linestyle=line,
                    label=f"{memory.name}, {burst}x burst")
    ax.axhline(rom_cm2(), color="#444444", linewidth=1.2, linestyle="--",
               label="ROM for the weights")
    ax.set(title="Estimated: 70B model, 28 nm", xlabel="tokens in each conversation",
           ylabel="area (cm²)")
    ticks.append((CONTEXTS, (10, 100, 1000, 10000)))

    ax = axes[2]
    for memory, color, marker in ((HBM, red, "o"), (MRAM, blue, "s"), (SRAM, green, "^"),
                                  (GAIN_CELL, gold, "D")):
        ax.plot(CONTEXTS, [sum(token_energy(memory, c, BURSTS[1], value_bits)[1:]) * 1e3
                           for c in CONTEXTS], color=color, marker=marker,
                label=memory.name)
    ax.axhline(m.WEIGHTS * m.weight_energy(NODE) * 1e3, color="#444444", linewidth=1.2,
               linestyle="--", label="weight arithmetic")
    ax.set(title="Estimated: 70B model, 28 nm, 4x burst",
           xlabel="tokens in each conversation", ylabel="ideal energy per token (mJ)")
    ticks.append((CONTEXTS, (0.1, 1, 10, 100)))

    for ax, (xs, ys) in zip(axes, ticks):
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis, at in ((ax.xaxis, xs), (ax.yaxis, ys)):
            axis.set_major_locator(FixedLocator(at))
            axis.set_minor_locator(NullLocator())
            axis.set_major_formatter(binary if axis is ax.xaxis else plain)
        ax.tick_params(axis="x", labelsize=9)
        ax.margins(0.06)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=1, frameon=False,
                  fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bits", type=int, default=VALUE_BITS, help="bits per cached value")
    p.add_argument("--out", type=Path, default=Path("build"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tables(a.bits)

    rates = simulate_chips()
    print("\nSimulated tokens/s, 2.9B weights, 64 cores, by conversations in the chip")
    print(f"{'':<26}" + "".join(f"{f:>9}" for f in FLIGHTS))
    for name, y in rates.items():
        print(f"{name:<26}" + "".join(f"{v:>9,.0f}" for v in y))
    (a.out / "cache_memory.json").write_text(json.dumps(
        {"conversations": FLIGHTS, "tokens_per_s": rates}, indent=2))
    with open(a.out / "cache_memory.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["memory", "context", "burst", "area_cm2", "weights_mJ", "read_mJ",
                    "write_mJ", "refresh_mJ"])
        for x in (*ON_SLAB, HBM):
            for c in CONTEXTS:
                for b in BURSTS:
                    w.writerow([x.name, c, b, f"{cache_cm2(x, c, b, a.bits):.4g}"]
                               + [f"{e * 1e3:.4g}" for e in token_energy(x, c, b, a.bits)])
    draw(rates, a.bits, a.out / "cache_memory.png")


if __name__ == "__main__":
    main()
