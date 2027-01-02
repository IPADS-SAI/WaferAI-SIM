#!/usr/bin/env python3
"""Fail if a calculated number in slab_city.tex no longer matches the model.

Each expected piece of text is built from the model and must appear in the paper.
Usage: check_paper.py slab_city.tex latency.json
"""
import json
import re
import sys
from pathlib import Path

import slabmodel as m


def sci(x):
    mantissa, exp = f"{x:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exp)}}}$"


def thousands(x, step):
    return f"{round(x / step) * step:,.0f}".replace(",", "{,}")


def power_claims():
    for n in m.NODES:
        o, s = m.slab_overhead(n), m.slab_from_silicon(n)
        b = [m.breakeven_batch(x) for x in (o, s)]
        even = "none" if None in b else f"{min(b):.0f}--{max(b):.0f}"
        yield (f"Table 1, {n} nm", f"{n} nm & {m.slab_ideal(n):.2f} & {o:.2f} & {s:.2f} "
                                   f"& {m.district(n)['rom_cm2']:.0f} & {even}")
    o, s, hc1 = m.slab_overhead(28), m.slab_from_silicon(28), m.WEIGHTS * m.HC1_J_PER_WEIGHT
    full = m.GPU_J_FULL
    yield "GPU at batch 512 and 128", f"gives {full:.2f} and {m.GPU_J_128:.2f}~J for a 70B model"
    yield "kappa", rf"$\kappa = {m.KAPPA:.1f}$"
    yield "saving at full batch", rf"the saving is {100*(1-s/full):.0f}--{100*(1-o/full):.0f}\%"
    yield "saving at batch 1", f"roughly {round(33/s, -1):.0f} to {round(33/o, -1):.0f} times"
    yield "GPU curve in Figure 5", f"{{{full:.3f}+(33-{full:.3f})/x}}"
    for x in (m.slab_overhead(130), m.slab_from_silicon(130), o, s, hc1):
        yield "line in Figure 5", f"samples=2] {{{x:.3f}}};"
    for ctx in (8192, 32768):
        yield f"KV cache, {ctx} tokens", f"{1e3*m.kv_energy(ctx):.0f}~mJ"
    for label, e in (("28 nm, scaled from silicon", s), ("28 nm, with overhead", o),
                     ("6 nm, HC1-class", hc1)):
        save = 1 - e / full
        cells = " & ".join(f"{950*a*save:.0f}" for a in (.2, .4, .6))
        yield f"Table 3, {label}", rf"{label} ({e:.2f} J) & {100*save:.0f}\% & {cells}"


def printing_claims():
    o, s, full = m.slab_overhead(28), m.slab_from_silicon(28), m.GPU_J_FULL
    a, b = m.district(28), m.district(130)
    yield "district size", (f"takes {a['area_cm2']:.0f}~cm$^2$ and {a['print_j']/3.6e9:.1f}~MWh, "
                            f"and a 130~nm district takes {b['area_cm2']:.0f}~cm$^2$ "
                            f"and {b['print_j']/3.6e9:.1f}~MWh")
    speed = f"{thousands(a['tokens_s_silicon'], 1e3)} to {thousands(a['tokens_s'], 1e3)} tokens per second"
    yield "district power and speed", f"draws {a['power_w']/1e3:.1f}~kW and serves {speed}"
    month = 365 / 12
    for name, slab, gpu, f, unit, div in (
            ("GPU, one request at a time", o, 33.0, 1, "hours", 1 / 24),
            (f"GPU at full batch ({o:.2f}~J slab)", o, full, 1, "days", 1),
            (f"GPU at full batch ({s:.2f}~J slab)", s, full, 1, "months", month),
            (f"GPU at full batch ({o:.2f}~J slab), tenfold print energy", o, full, 10, "months", month)):
        t, sec = m.payback(28, slab, gpu, f)
        yield f"Table 2, {name}", f"{name} & {sci(t)} & {sec/m.DAY/div:.0f} {unit}"
    yield "write time", f"about {a['wafers']:.1f} hours of exposure per layer"
    yield "districts per square meter", f"about {1e4/a['area_cm2']:.0f} districts"
    yield "leak time", (f"need {m.leak_days(a['tokens_s']):.0f} to "
                        f"{m.leak_days(a['tokens_s_silicon']):.0f} days")
    lo, hi = (round(1e12 * m.weight_energy(2000, v), -1) for v in (3.3, 5))
    yield "energy at 2 um", f"{lo:.0f}--{hi:.0f}~pJ per weight"
    yield "70B area at 2 um", f"{m.WEIGHTS*4/m.rom_bits_mm2_scaled(2000)/1e6:.0f}~m$^2$"
    yield "kernel and base system in ROM", (
        f"about {m.rom_mm2(64e6*8, 28):.0f}~mm$^2$ and a 4~GB base system "
        f"about {m.rom_mm2(4e9*8, 28)/100:.0f}~cm$^2$")


def campus_claims(lat):
    yield "continuous load", (f"continuous load of {m.twh_to_gw(485):.0f}~GW, "
                              f"and 950~TWh is {m.twh_to_gw(950):.0f}~GW")
    yield "evaporative cooling", f"about {m.twh_to_gw(485)*1e9/2.45e6/1e3:.0f}~m$^3$ of water per second"
    yield "city data", (f"{lat['cities']:,}".replace(",", "{,}")
                        + rf" cities with at least 15{{,}}000 residents, {lat['people']/1e9:.1f} billion")
    s = lat["sites"]
    yield "Table 4, mean", "Mean RTT (ms) & " + " & ".join(f"{r['mean_ms']:.0f}" for r in s.values())
    yield "Table 4, 95th percentile", ("95th percentile RTT (ms) & "
                                       + " & ".join(f"{r['p95_ms']:.0f}" for r in s.values()))
    yield "RTT between neighbors", f"$R_x = {s['8']['neighbor_ms']:.0f}$~ms"


def main():
    tex = re.sub(r"\s+", " ", Path(sys.argv[1]).read_text(encoding="utf-8"))
    lat = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    claims = [*power_claims(), *printing_claims(), *campus_claims(lat)]
    missing = [(name, text) for name, text in claims if text not in tex]
    for name, text in missing:
        print(f"MISMATCH  {name}\n  the model gives: {text}")
    print(f"{len(claims) - len(missing)} of {len(claims)} checked statements match the paper")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
