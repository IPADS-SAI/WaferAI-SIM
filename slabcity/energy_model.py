#!/usr/bin/env python3
"""Energy per token including printing, by model lifetime, load and GPU batch size.

Uses the slab and GPU estimates in slabmodel.py. Printing energy is spread over the
tokens served before the model is replaced.
"""
import argparse
import csv
from pathlib import Path

import slabmodel as m

ESTIMATES = {"overhead": (m.slab_overhead, "tokens_s"),
             "silicon": (m.slab_from_silicon, "tokens_s_silicon")}
MONTH = 365 / 12 * m.DAY


def lifetime_tokens(node, months, load, estimate="overhead"):
    return m.district(node)[ESTIMATES[estimate][1]] * load * months * MONTH


def total_energy(node, months, load, estimate="overhead", print_factor=1.0):
    """J per token: running energy plus this token's share of printing."""
    run = ESTIMATES[estimate][0](node)
    return run + print_factor * m.district(node)["print_j"] / lifetime_tokens(node, months, load, estimate)


def shortest_lifetime(node, load, gpu_j, estimate="overhead", print_factor=1.0):
    """Months a model must stay in service to beat gpu_j per token; None if never."""
    run = ESTIMATES[estimate][0](node)
    if run >= gpu_j:
        return None
    one_month = lifetime_tokens(node, 1, load, estimate)
    return print_factor * m.district(node)["print_j"] / (gpu_j - run) / one_month


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--node", type=int, default=28, choices=(130, 28))
    p.add_argument("--print-factor", type=float, default=1.0,
                   help="printing energy relative to a conventional fab")
    p.add_argument("--out", type=Path, default=Path("build"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)

    loads, lives = (1.0, 0.5, 0.2, 0.05), (1, 3, 6, 12, 24, 36)
    with open(a.out / "energy_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["estimate", "load", "months", "J_per_token", "breakeven_gpu_batch"])
        for est in ESTIMATES:
            for load in loads:
                for life in lives:
                    e = total_energy(a.node, life, load, est, a.print_factor)
                    b = m.breakeven_batch(e)
                    w.writerow([est, load, life, f"{e:.4g}", "none" if b is None else f"{b:.0f}"])

    print(f"Months a {a.node} nm model must stay in service to beat a GPU")
    print(f"{'estimate':<10}{'load':>6}" + "".join(f"{'batch ' + str(b):>12}" for b in (1, 8, 64, "full")))
    for est in ESTIMATES:
        for load in loads:
            cells = []
            for b in (1, 8, 64, None):
                gpu = m.GPU_J_FULL if b is None else m.gpu_energy(b)
                t = shortest_lifetime(a.node, load, gpu, est, a.print_factor)
                cells.append("never" if t is None else f"{t:.2g}" if t < 100 else f"{t:.0f}")
            print(f"{est:<10}{load:>6.0%}" + "".join(f"{c:>12}" for c in cells))


if __name__ == "__main__":
    main()
