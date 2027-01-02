#!/usr/bin/env python3
"""Print the paper's power, printing and containment estimates."""
import slabmodel as m


def rng(lo, hi):
    return f"{lo:.0f}-{hi:.0f}"


def main():
    print("GPU baseline, 70B model")
    print(f"  one request at a time {m.GPU_J_BATCH1:.0f} J/token (measured)")
    print(f"  full batch            {m.GPU_J_FULL:.2f} J/token (scaled from 32B)")
    print(f"  overhead factor kappa {m.KAPPA:.1f}\n")

    print("Table 1: slab energy per token (J)")
    print(f"  {'node':>6} {'ideal':>6} {'overhead':>9} {'silicon':>8} {'ROM cm2':>8}  GPU batch")
    for n in m.NODES:
        o, s = m.slab_overhead(n), m.slab_from_silicon(n)
        b = [m.breakeven_batch(x) for x in (o, s)]
        even = "none" if None in b else rng(min(b), max(b))
        print(f"  {n:>3} nm {m.slab_ideal(n):6.2f} {o:9.2f} {s:8.2f} "
              f"{m.district(n)['rom_cm2']:8.0f}  {even}")

    print("\nOne 70B district")
    for n in (130, 28):
        d = m.district(n)
        print(f"  {n:>3} nm: {d['area_cm2']:.0f} cm2, {d['print_j']/3.6e9:.1f} MWh to print, "
              f"{d['power_w']/1e3:.1f} kW, {d['tokens_s_silicon']:.0f}-{d['tokens_s']:.0f} tokens/s")

    print("\nTable 2: repaying the printing energy at 28 nm")
    o, s = m.slab_overhead(28), m.slab_from_silicon(28)
    for name, slab, gpu, f in (("GPU, one request", o, m.GPU_J_BATCH1, 1),
                               ("GPU full batch, overhead", o, m.GPU_J_FULL, 1),
                               ("GPU full batch, silicon", s, m.GPU_J_FULL, 1),
                               ("GPU full batch, 10x print", o, m.GPU_J_FULL, 10)):
        t, sec = m.payback(28, slab, gpu, f)
        print(f"  {name:<26} {t:.1e} tokens, {sec/m.DAY:.1f} days")

    print("\nTable 3: TWh saved in 2030 out of 950, at 20/40/60% adoption")
    hc1 = m.WEIGHTS * m.HC1_J_PER_WEIGHT
    for name, e in (("28 nm, silicon", s), ("28 nm, overhead", o), ("6 nm, HC1", hc1)):
        save = 1 - e / m.GPU_J_FULL
        print(f"  {name:<16} {save:4.0%} " + " ".join(f"{950*a*save:5.0f}" for a in (.2, .4, .6)))

    d = m.district(28)
    print("\nContainment: days to leak 35 GB of weights through one 28 nm district")
    print(f"  all output diverted {m.leak_days(d['tokens_s']):.0f}-{m.leak_days(d['tokens_s_silicon']):.0f} days")
    print(f"  1% diverted         {m.leak_days(d['tokens_s'], .01)/365:.1f} years")

    print("\nBenchtop limits at 2 um")
    print(f"  {m.weight_energy(2000, 3.3)*1e12:.0f}-{m.weight_energy(2000, 5)*1e12:.0f} pJ per weight, "
          f"against {16*m.HBM_J_PER_BIT*1e12:.0f} pJ to fetch 16 bits from HBM")


if __name__ == "__main__":
    main()
