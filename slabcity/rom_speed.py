#!/usr/bin/env python3
"""Can ROM be read fast enough, and what does that mean for the size of a slab?

cache_memory.py left the speed of a layer ("burst") as a free choice. Here it follows
from published ROM and MRAM arrays. A ROM array shares each multiplier between many
weights, so using all of its weights once takes a fixed time, however large the model.

The number of conversations a slab needs is then
    tokens/s that cooling allows  x  time for one token to pass through all layers
and that sets the memory for the attention cache.
"""
import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cache_memory as cm
import chip
import simulate
import slabmodel as m

NODE = 28
SERIAL_MATRICES = 4         # in a layer: query/key/value, output, FFN up, FFN down


@dataclass(frozen=True)
class Rom:
    name: str
    node: int
    bits_mm2: float
    read_s: float           # to use every weight once, for one token
    evidence: str


def read_time(ops_mm2, bits_mm2, weight_bits):
    """Weights per area over operations per second and area."""
    return bits_mm2 / weight_bits / ops_mm2


# --- Published arrays. Sources are in README.md ----------------------------------
# Their throughput is given for 8b x 8b; a 4-bit weight takes half of that.
FSDB = Rom("FSDB", 28, 40.2e6, read_time(2 * 2979.8e9, 40.2e6, 4), "layout simulation")
DSC_ROM = Rom("DSC-ROM", 28, 27.9e6, read_time(2 * 792.2e9, 27.9e6, 4), "as cited by FSDB")
DCIROM = Rom("DCiROM", 65, 487e3, read_time(2.06e12, 487e3, 4), "measured chip")
DESIGNS = (FSDB, DSC_ROM, DCIROM)
FSDB_CYCLES = 256 * 8               # 256 weights share a multiplier; 8 input bits
FSDB_HZ = 1.25e9
BITROM_CYCLES = 2048 * 8 * 2 * 2    # rows, columns and weights per readout; 2 x 4 bits
HC1_LAYER_S = 1 / (m.HC1_TOKENS_S * 32)         # everything in a layer, 6 nm

# Time to read a whole array of the cache memory
MRAM_READ_S = 2 ** 20 / (42.6e9 * 8)            # 22 nm, 1 Mb macro, 42.6 GB/s
SRAM_READ_S = 1e-6                  # assumption: 256 rows x 4 columns at 1 GHz
READ_S = {"STT-MRAM": MRAM_READ_S, "SRAM": SRAM_READ_S}

# Energy per weight, at 28 nm, for everything a token needs. The paper's estimate lies
# between the arithmetic alone and the whole HC1 chip scaled up from 6 nm.
IDEAL_J = m.weight_energy(NODE)
PAPER_J = m.KAPPA * IDEAL_J
HC1_J = m.slab_from_silicon(NODE) / m.WEIGHTS
FSDB_ARRAY_W_CM2 = 2979.8e9 / 22.2e12 * 100     # its own figures: the ROM array alone

# Silicon near room temperature, textbook values
CONDUCTIVITY = 1.5                  # W/(cm K)
HEAT_CAPACITY = 1.66                # J/(cm3 K)


def rom_cm2(rom):
    return m.WEIGHTS * m.SLAB_WEIGHT_BITS / rom.bits_mm2 / 100


def tokens_per_s(rom, weight_j=PAPER_J):
    """Allowed by cooling the ROM area, prompt tokens included."""
    return rom_cm2(rom) * m.COOLING_W_CM2 / (m.WEIGHTS * weight_j)


def conversations(rom, memory, weight_j=PAPER_J):
    """Needed in progress to reach that rate.

    N = rate x layers x (ROM reads + cache read / N): the cache of each conversation is
    spread over all arrays of its layer, so N conversations leave 1/N of them to read.
    """
    a = tokens_per_s(rom, weight_j) * m.LAYERS
    fixed, shared = a * SERIAL_MATRICES * rom.read_s, a * READ_S[memory.name]
    return max(1.0, (fixed + math.sqrt(fixed ** 2 + 4 * shared)) / 2)


def token_s(rom, memory):
    """Time for one token of one conversation."""
    n = conversations(rom, memory)
    return m.LAYERS * (SERIAL_MATRICES * rom.read_s + READ_S[memory.name] / n)


def cache_cm2(rom, memory, context, value_bits=cm.VALUE_BITS):
    return (conversations(rom, memory) * cm.cache_bits(context, value_bits)
            / memory.bits_mm2 / 100)


def pulse(rom):
    """(W/cm2, warming in K) while a ROM array computes for one token, if all the
    energy of the paper's estimate is spent in the array.

    Heat from a surface into thick silicon: dT = 2 q sqrt(t / (pi k c)).
    """
    q = m.WEIGHTS * PAPER_J / rom_cm2(rom) / rom.read_s
    return q, 2 * q * math.sqrt(rom.read_s / (math.pi * CONDUCTIVITY * HEAT_CAPACITY))


def years_to_wear_out(rom, memory):
    return memory.writes * cm.REPLY * token_s(rom, memory) / cm.YEAR


def tables(value_bits):
    print("Time to use every weight once")
    for r in DESIGNS:
        print(f"  {r.name:<9}{r.node:>3} nm {r.bits_mm2 / 1e6:>6.1f} Mb/mm2 "
              f"{r.read_s * 1e6:>7.2f} us   {r.evidence}")
    print(f"  FSDB from its structure: {FSDB_CYCLES} cycles at {FSDB_HZ / 1e9:g} GHz = "
          f"{FSDB_CYCLES / FSDB_HZ * 1e6:.2f} us")
    print(f"  For comparison, Taalas HC1 (6 nm) spends {HC1_LAYER_S * 1e6:.2f} us on a whole "
          "layer")
    d = m.district(65)
    rate = d["rom_cm2"] * m.COOLING_W_CM2 / (m.KAPPA * m.WEIGHTS * m.weight_energy(65))
    print(f"  BitROM, the array in the paper, needs {BITROM_CYCLES:,} cycles: "
          f"{BITROM_CYCLES * rate / 1e9:.1f} GHz\n  to reach the {rate:,.0f} tokens/s that "
          "cooling allows at 65 nm")

    print(f"  The FSDB array alone takes {FSDB_ARRAY_W_CM2:.0f} W/cm2 at full speed")

    for r in (FSDB, DSC_ROM):
        q, warm = pulse(r)
        print(f"\n70B slab at {NODE} nm with {r.name}: ROM {rom_cm2(r):.0f} cm2, "
              f"{tokens_per_s(r):,.0f} tokens/s")
        for x in (cm.MRAM, cm.SRAM):
            print(f"  {x.name:<9} {conversations(r, x):>5.1f} conversations, "
                  f"{1 / token_s(r, x):>6,.0f} tokens/s each; cache area (cm2) "
                  + ", ".join(f"{c // 1024}k: {cache_cm2(r, x, c, value_bits):.0f}"
                              for c in (2048, 8192, 32768)))
        for name, j in (("arithmetic alone", IDEAL_J), ("HC1 scaled to 28 nm", HC1_J)):
            print(f"  At {j * 1e12:.2f} pJ per weight ({name}) instead of "
                  f"{PAPER_J * 1e12:.2f}: {tokens_per_s(r, j):,.0f} tokens/s, "
                  f"{conversations(r, cm.MRAM, j):.1f} conversations")
        print(f"  While a layer computes it takes up to {q:,.0f} W/cm2 and warms by "
              f"{warm:.1f} K")
        print(f"  MRAM wears out in {years_to_wear_out(r, cm.MRAM):.1f} years at 1e8 writes "
              f"(105 C), {100 * years_to_wear_out(r, cm.MRAM):.0f} at 1e10 (85 C)")


def simulated(rom, flights, prompt=1024, output=3):
    """Tokens/s of the 64-core example of chip.py with its weights in this ROM."""
    w = chip.workload(prompt, output)
    c = chip.Chip(weights_in_rom=True, rom_read_ns=rom.read_s * 1e9, cache_bytes=80 << 20)
    passes = chip.run(w, c, flights=flights).passes
    return flights / simulate.settled(passes)["time_ns"] * 1e9


def draw(value_bits, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    binary = FuncFormatter(lambda x, _: f"{x / 1024:g}k" if x >= 1024 else f"{x:g}")
    plain = FuncFormatter(lambda x, _: f"{x:g}")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")

    ax = axes[0]
    for burst, line in ((1, ":"), (16, "--")):
        need = 1e6 / (cm.tokens_per_s() * burst * SERIAL_MATRICES)
        ax.axhline(need, color="#6B6B6B", linestyle=line, linewidth=1.1,
                   label=f"needed for {burst}x burst")
    for r, color, marker in zip(DESIGNS, ("#1F5F8B", "#3C7D4F", "#A3761B"), "sD^"):
        ax.plot(r.bits_mm2 / 1e6, r.read_s * 1e6, color=color, marker=marker, markersize=9,
                linestyle="none", label=f"{r.name}, {r.node} nm, {r.evidence}")
    ax.set(title="Published ROM arrays", xlabel="weights stored (Mb/mm²)",
           ylabel="time to use every weight once (µs)", xlim=(0.3, 70), ylim=(0.03, 50))
    ticks = [((0.5, 1, 2, 5, 10, 20, 50), (0.1, 1, 10), plain)]

    ax = axes[1]
    contexts = cm.CONTEXTS
    for memory, color, marker in ((cm.SRAM, "#3C7D4F", "^"), (cm.MRAM, "#1F5F8B", "s")):
        ax.plot(contexts, [cache_cm2(FSDB, memory, c, value_bits) for c in contexts],
                color=color, marker=marker,
                label=f"{memory.name}, {conversations(FSDB, memory):.1f} conversations")
    ax.plot(contexts, [cm.cache_cm2(cm.MRAM, c, 1, value_bits) for c in contexts],
            color="#1F5F8B", marker="s", markerfacecolor="white", linestyle=":",
            label="STT-MRAM, 80 conversations (1x burst)")
    ax.axhline(rom_cm2(FSDB), color="#444444", linestyle="--", linewidth=1.2,
               label="ROM for the weights (FSDB)")
    ax.set(title="Estimated: 70B slab at 28 nm", xlabel="tokens in each conversation",
           ylabel="area (cm²)")
    ax.margins(0.06)
    ticks.append((contexts, (1, 10, 100, 1000, 10000), binary))

    for ax, (xs, ys, fmt) in zip(axes, ticks):
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis, at in ((ax.xaxis, xs), (ax.yaxis, ys)):
            axis.set_major_locator(FixedLocator(at))
            axis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(plain)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bits", type=int, default=cm.VALUE_BITS, help="bits per cached value")
    p.add_argument("--out", type=Path, default=Path("build"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tables(a.bits)
    print("\nSimulated: 2.9B weights on 64 cores (32 layers), tokens/s")
    for r in (FSDB, DSC_ROM):
        one = simulated(r, 1)
        reads = 32 * SERIAL_MATRICES * r.read_s * one
        print(f"  {r.name:<9}{one:>7,.0f} with 1 conversation ({reads:.0%} of the time in "
              f"ROM), {simulated(r, 16):,.0f} with 16")
    with open(a.out / "rom_speed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rom", "memory", "context", "rom_cm2", "cache_cm2", "conversations",
                    "tokens_per_s", "tokens_per_s_each"])
        for r in (FSDB, DSC_ROM):
            for x in (cm.MRAM, cm.SRAM):
                for c in cm.CONTEXTS:
                    w.writerow([r.name, x.name, c] + [f"{v:.4g}" for v in (
                        rom_cm2(r), cache_cm2(r, x, c, a.bits), conversations(r, x),
                        tokens_per_s(r), 1 / token_s(r, x))])
    draw(a.bits, a.out / "rom_speed.png")


if __name__ == "__main__":
    main()
