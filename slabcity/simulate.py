#!/usr/bin/env python3
"""Compare a chip that fetches its weights from DRAM with one that has them in ROM.

Uses the Python chip model (chip.py). --engine also runs the C++ simulator on the same
workload, to check the Python model against it; run `make engine` first.
"""
import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

import chip
import slabmodel as m

HERE = Path(__file__).resolve().parent
CONFIG = chip.ROOT / "llm/test"
HARDWARE = CONFIG / "hardware_config/default/8x8.json"
PLACES = ("DRAM", "ROM")
ROM_BITS = 16384                # per cycle and core: keeps the vector unit busy
HBM_TB_S = 3.35                 # the HBM3 of an NVIDIA H100 SXM
BANDWIDTHS = (1, 2, 3.35, 5, 10, 20, 33.6, 60)      # TB/s for the whole chip
BATCHES = (1, 2, 4, 8, 16, 32)
SWEEP_TOKENS = 6                # generated tokens, enough to settle


def cores(w):
    return len(w["chips"][0]["cores"])


def make_chip(place, w, total_tb_s=None):
    c = chip.Chip(weights_in_rom=place == "ROM", rom_bits=ROM_BITS)
    if total_tb_s:
        c = replace(c, dram_bytes_per_ns=total_tb_s * 1000 / cores(w))
    return c


def cache_per_core(prompt):
    """Bytes of attention cache that one request keeps on each core."""
    v = chip.workload(prompt, 2)["vars"]
    layers_per_core = v["L"] // v["pp"]
    return 2 * layers_per_core * prompt * v["C"] // v["k"]      # keys and values


def settled(passes):
    """Median of each quantity over the later half of the generated tokens."""
    late = passes[1 + (len(passes) - 1) // 2:]
    return {k: statistics.median(getattr(p, k) for p in late)
            for k in ("time_ns", "dram_read", "dram_write", "weight_read", "macs")}


def dram_joule(read, written):
    return 8 * (read + written) * m.HBM_J_PER_BIT


def table(results, w, node):
    batch, prompt = w["vars"]["B"], w["vars"]["T"]
    print(f"{chip.weights(w) / 1e9:.1f} billion weights, {cores(w)} cores, {batch} "
          f"request(s), {prompt} prompt tokens")
    print(f"\n{'':<36}" + "".join(f"{'weights in ' + p:>17}" for p in PLACES))
    for title, pick in (("Prompt", lambda r: vars(r.passes[0])),
                        ("Each generated token, settled", lambda r: settled(r.passes))):
        q = [pick(results[p]) for p in PLACES]
        print(title)
        for label, f in (
                ("time, ms", lambda x: x["time_ns"] / 1e6),
                ("weights read from DRAM, GB", lambda x: x["weight_read"] / 1e9),
                ("other DRAM traffic, GB", lambda x: (x["dram_read"] - x["weight_read"]
                                                      + x["dram_write"]) / 1e9),
                ("DRAM energy, mJ",
                 lambda x: dram_joule(x["dram_read"], x["dram_write"]) * 1e3),
                (f"weight arithmetic, mJ ({node} nm)",
                 lambda x: x["macs"] * m.weight_energy(node) * 1e3)):
            print(f"  {label:<34}" + "".join(f"{f(x):>17.3g}" for x in q))


def sweep(prompt):
    """Settled time and DRAM energy against DRAM speed and against batch size."""
    def point(place, w, total=None):
        s = settled(chip.run(w, make_chip(place, w, total)).passes)
        batch = w["vars"]["B"]
        return {"ms": s["time_ns"] / 1e6,
                "mj": dram_joule(s["dram_read"], s["dram_write"]) * 1e3 / batch}
    one = chip.workload(prompt, SWEEP_TOKENS)
    many = [chip.workload(prompt, SWEEP_TOKENS, batch=b) for b in BATCHES]
    return {place: {"bandwidth": [point(place, one, t) for t in BANDWIDTHS],
                    "batch": [point(place, w, HBM_TB_S) for w in many]}
            for place in PLACES}


def draw(data, prompt, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    style = {"DRAM": ("#B5482A", "o", "-"), "ROM": ("#1F5F8B", "s", "--")}
    plain = FuncFormatter(lambda x, _: f"{x:g}")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained")
    panels = ((axes[0], "bandwidth", BANDWIDTHS, "ms", (1, 2, 5, 10, 20, 50),
               "One request", "DRAM speed, all cores (TB/s)",
               "time per token (ms)", (0.5, 1, 2, 5, 10, 20)),
              (axes[1], "batch", BATCHES, "ms", BATCHES,
               f"DRAM at {HBM_TB_S:g} TB/s", "requests served together",
               "time per step (ms)", (0.5, 1, 2, 5, 10, 20, 50, 100, 200)),
              (axes[2], "batch", BATCHES, "mj", BATCHES,
               f"DRAM at {HBM_TB_S:g} TB/s", "requests served together",
               "DRAM energy per token (mJ)", None))
    for ax, sweep_name, xs, key, xticks, title, xlabel, ylabel, yticks in panels:
        for place in PLACES:
            color, marker, line = style[place]
            ax.plot(xs, [p[key] for p in data[place][sweep_name]], color=color,
                    marker=marker, linestyle=line, label=f"weights in {place}",
                    clip_on=False, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(xticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(plain)
        if yticks:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(yticks))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(plain)
        else:
            ax.set_ylim(bottom=0)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.margins(0.06)
        ax.grid(alpha=0.25)
    full = chip.Chip().sram_bytes / cache_per_core(prompt)
    for ax, x, y, text in ((axes[0], HBM_TB_S, 0.97, "as fast as the\nHBM of an H100"),
                           (axes[1], full, 0.12, "attention cache\nfills the SRAM"),
                           (axes[2], full, 0.97, "attention cache\nfills the SRAM")):
        ax.axvline(x, color="#6B6B6B", linewidth=1, linestyle=":", zorder=1)
        ax.annotate(text, (x, y), xytext=(6, 0), xycoords=("data", "axes fraction"),
                    textcoords="offset points", va="top", color="#5A5A5A", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    # below the axes; loc="outside ..." needs a newer matplotlib than Ubuntu 24.04 has
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0), ncols=2,
               frameon=False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def check_engine(w, results):
    """Both simulators under the C++ simulator's rules."""
    import engine
    hardware = json.loads(HARDWARE.read_text())
    hardware["memory"]["rom_bitwidth"] = ROM_BITS
    waits = {}
    for place in PLACES:
        simulation = json.loads((CONFIG / "simulation_config/default_spec.json").read_text())
        simulation["noc"]["one_token_decode"] = True
        simulation["memory"].update(weights_in_rom=place == "ROM", beha_dram_tail=True)
        waits[place] = engine.start(w, hardware, simulation)
    print("\nC++ simulator, and Python with the same rules")
    print(f"{'':<36}{'C++':>12}{'Python':>12}")
    for place in PLACES:
        e = waits[place]()
        p = chip.run(w, make_chip(place, w), chip.ENGINE).passes
        ends = engine_token_ends(e)
        half = (len(ends) - 1) // 2
        steps = [b - a for a, b in zip(ends, ends[1:])]
        for label, a, b in (("prompt, ms", ends[0], p[0].time_ns),
                            ("generated token, ms", statistics.median(steps[half:]),
                             settled(p)["time_ns"])):
            print(f"  weights in {place + ', ' + label:<23}{a / 1e6:>12.4g}{b / 1e6:>12.4g}")


def engine_token_ends(result):
    """Times at which the prompt and each generated token finished, from the first
    computation on. Core 0 starts each token when the one before has finished."""
    t = result.trace
    computing = t[(t["core"] == 0) & (t["compute_ns"] > 0)]
    starts = [computing["start_ns"][computing["token"] == k].min()
              for k in range(computing["token"].max() + 1)]
    return [x - starts[0] for x in starts[1:] + [result.time_ns]]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt", type=int, default=1024, help="prompt tokens")
    p.add_argument("--output", type=int, default=20, help="generated tokens")
    p.add_argument("--batch", type=int, default=1, help="requests served together")
    p.add_argument("--dram", type=float, default=HBM_TB_S,
                   help="DRAM speed in TB/s, divided evenly over the cores "
                        "(default: as much as an H100 GPU has)")
    p.add_argument("--node", type=int, default=28, choices=m.NODES,
                   help="process for the arithmetic energy, nm")
    p.add_argument("--engine", action="store_true", help="also run the C++ simulator")
    p.add_argument("--out", type=Path, default=HERE / "build")
    a = p.parse_args()
    if a.output < 2:
        p.error("--output must be at least 2")
    a.out.mkdir(parents=True, exist_ok=True)

    w = chip.workload(a.prompt, a.output, a.batch)
    results = {place: chip.run(w, make_chip(place, w, a.dram)) for place in PLACES}
    print(f"DRAM at {a.dram:g} TB/s, divided over the cores. ", end="")
    table(results, w, a.node)
    print("\nCompare the columns, not the times with those of a real GPU: with one batch, "
          "only one\nof the 16 groups of cores works at a time."
          "\nNot included: energy of attention, SRAM, the on-chip network and leakage, and "
          "any\ndifference in clock speed between processes.")
    if a.engine:
        check_engine(w, results)

    data = sweep(a.prompt)
    (a.out / "simulate.json").write_text(json.dumps(
        {"bandwidth_tb_s": BANDWIDTHS, "batch": BATCHES, "sweeps": data}, indent=2))
    draw(data, a.prompt, a.out / "simulate.png")
    print(f"\nSweeps: {a.out / 'simulate.png'} and simulate.json")


if __name__ == "__main__":
    main()
