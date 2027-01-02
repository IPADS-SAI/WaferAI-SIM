#!/usr/bin/env python3
"""The gantry that carries the writer over the slab, moved by simulated motors.

The gantry only steps from field to field. It stands still, with its motors braked, while
a fine stage inside the writer does the scanning: the writing speed is far below what
these motors can hold. Each axis has a motor of robots/motor.py and a controller that
sets the inputs of its H-bridge 1,000 times per second.

No slab or writer exists. Sizes and motors are assumptions, chosen to look plausible.
"""
import argparse
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

import slabmodel as m
from robots.motor import DcMotor
from slab_map import CELL_MM, TILE_CELLS, District, SlabMap

TILE_M = TILE_CELLS * CELL_MM / 1000
PLACES = (14, 8)                    # tiles that the pedestal has room for
COLUMNS, LAST_COLUMN = 11, 3        # full columns of tiles, and tiles in the next one

# --- Assumptions -----------------------------------------------------------------
WRITE_CM2_S = m.WAFER_MM2 / 100 / 3600          # Mapper's stated rate, a wafer per hour
FIELD_M = (0.026, 0.033)            # written without moving the gantry
SPAN_M = 3.1                        # between the two rails
LIFT_M = 0.010                      # the writer rises this much before the gantry moves
TICK_S = 0.001
ENCODER_M = 5e-6
LOW_DRIVE = 0.10                    # slowest useful drive; the motor stalls below 0.08
SYNC_PER_S = 20.0                   # speed taken off for each metre of lead
PARKED = (-0.45, 0.84)


class Axis:
    """A motor that moves something along a rail, and the code that controls it."""

    def __init__(self, name, metres_per_turn, start=0.0, accel=0.25, **motor):
        self.name = name
        self.motor = DcMotor(name=name, **motor)
        self.scale, self.start, self.accel = metres_per_turn, start, accel
        self.goal = start
        self.partner = None             # the motor at the other end of the same bridge

    @property
    def position(self):
        return self.start + self.motor.position * self.scale

    @property
    def top_speed(self):
        return self.motor.free_speed * self.scale

    @property
    def done(self):
        return self.motor.bridge.braking and abs(self.motor.speed * self.scale) < 1e-6

    def tick(self, dt=TICK_S):
        seen = round(self.position / ENCODER_M) * ENCODER_M
        left = self.goal - seen
        speed = self.motor.speed * self.scale
        stop = abs(speed) * self.motor.spin_up / 4      # distance a braked motor still goes
        near = ENCODER_M * 4
        if abs(left) <= near or (abs(left) <= stop and speed * left > 0):
            self.motor.bridge.set_inputs(1, 1, 0)
        else:
            want = min(self.top_speed, math.sqrt(2 * self.accel * abs(left)))
            if self.partner:            # whichever end is ahead slows down
                ahead = (self.position - self.partner.position) * math.copysign(1, left)
                want -= SYNC_PER_S * max(0.0, ahead)
            drive = max(LOW_DRIVE, want / self.top_speed)
            # no faster than the acceleration allows
            drive = min(drive, max(LOW_DRIVE, (abs(speed) + 0.5 * self.accel * self.motor.spin_up)
                                   / self.top_speed))
            self.motor.bridge.set_inputs(left > 0, left < 0, drive)
        self.motor.advance(dt)


class Gantry:
    """Bridge on two rails (one motor each), trolley on the bridge, and a lift."""

    def __init__(self, start=PARKED, sync=True):
        rack = 2 * math.pi * 0.020
        # The bridge's motors differ by 4%, as two motors of one type may
        self.left = Axis("bridge, left", rack, start[0], free_speed=2.04, spin_up=0.15)
        self.right = Axis("bridge, right", rack, start[0], free_speed=1.96, spin_up=0.15)
        if sync:
            self.left.partner, self.right.partner = self.right, self.left
        self.trolley = Axis("trolley", rack, start[1], free_speed=2.0, spin_up=0.12)
        self.lift = Axis("lift", 0.005, LIFT_M, accel=0.1, free_speed=6.0, spin_up=0.05)
        self.axes = (self.left, self.right, self.trolley, self.lift)
        self.time, self.log, self.writes = 0.0, [], []

    def sample(self):
        self.log.append([self.time] + [a.position for a in self.axes]
                        + [a.motor.speed * a.scale for a in self.axes]
                        + [a.motor.bridge.drive for a in self.axes])

    def run(self, *axes, limit_s=120):
        """Until the given axes have stopped at their goals."""
        for k in range(int(limit_s / TICK_S)):
            for a in self.axes:
                a.tick()
            self.time += TICK_S
            if k % 10 == 0:
                self.sample()
            if all(a.done for a in axes):
                self.sample()
                return
        raise RuntimeError("an axis did not reach its goal")

    def move(self, x, y):
        self.lift.goal = LIFT_M
        self.run(self.lift)
        self.left.goal = self.right.goal = x
        self.trolley.goal = y
        self.run(self.left, self.right, self.trolley)
        self.lift.goal = 0.0
        self.run(self.lift)

    def write(self, x, y, seconds):
        """Stand still. Motors are braked, so there is nothing to step through."""
        middle = (self.left.position + self.right.position) / 2
        self.writes.append((self.time, seconds, x, y, middle - x,
                            self.trolley.position - y, self.left.position
                            - self.right.position))
        self.sample()
        self.time += seconds
        self.sample()


@lru_cache
def grown_slab(models=24, versions=3, databases=10, seed=7):
    """(slab, district being written): a slab in use for a few years, half full."""
    slab = SlabMap(PLACES[0] - 2, PLACES[1])
    hole = np.zeros(slab.shape, bool)
    hole[LAST_COLUMN * TILE_CELLS:, COLUMNS * TILE_CELLS:] = True   # no tile there yet
    rng = np.random.default_rng(seed)
    free = slab.kind == District.FREE
    slab.kind[free & (rng.random(slab.shape) < 0.004)] = District.DEAD
    slab.kind[hole] = District.DEAD
    rom = m.rom_mm2(m.WEIGHTS * m.SLAB_WEIGHT_BITS, 28) / 100
    live = {}
    for v in range(versions):
        for k in range(models):
            if k in live:
                slab.retire(live[k])
            else:
                slab.place_flexible(rom, District.SCRATCHPAD)
            live[k] = slab.place_flexible(rom)
            if v == 0 and k < databases:
                slab.place_flexible(rom * rng.uniform(0.5, 2), District.COLD_DB)
    new = slab.place_flexible(rom)
    slab.hole = hole
    return slab, new


def fields(slab, district):
    """Centers (m) of the fields that cover a district, in rows that alternate."""
    ys, xs = np.nonzero(slab.owner == district)
    col = np.floor((xs + 0.5) * CELL_MM / 1000 / FIELD_M[0]).astype(int)
    row = np.floor((ys + 0.5) * CELL_MM / 1000 / FIELD_M[1]).astype(int)
    out = []
    for r in np.unique(row):
        cs = np.unique(col[row == r])
        out += [((c + 0.5) * FIELD_M[0], (r + 0.5) * FIELD_M[1])
                for c in (cs if r % 2 else cs[::-1])]
    return out


@lru_cache
def write_district(sync=True):
    """Simulate the writing of one district, from the parking place and back."""
    slab, new = grown_slab()
    todo = fields(slab, new)
    area = float((slab.owner == new).sum()) * (CELL_MM / 10) ** 2
    g = Gantry(sync=sync)
    for x, y in todo:
        g.move(x, y)
        g.write(x, y, area / len(todo) / WRITE_CM2_S)
    g.move(*PARKED)
    return g, area


def skew_mm(sync):
    """How far one end of the bridge gets ahead of the other."""
    log = np.array(write_district(sync)[0].log)
    return np.abs(log[:, 1] - log[:, 2]).max() * 1e3


def summary():
    g, area = write_district()
    w = np.array(g.writes)
    writing = w[:, 1].sum()
    steps = np.diff(w[:, 0]) - w[:-1, 1]
    print(f"District of {area:.0f} cm2 in {len(w)} fields of "
          f"{FIELD_M[0] * 1e3:.0f} x {FIELD_M[1] * 1e3:.0f} mm")
    print(f"  {g.time / 60:.1f} minutes, of which {writing / 60:.1f} writing at "
          f"{WRITE_CM2_S * 3600:.0f} cm2 per hour")
    print(f"  Median step to the next field {np.median(steps):.1f} s; first approach "
          f"{w[0, 0]:.1f} s")
    print(f"  Gantry stops within {np.abs(w[:, 4:6]).max() * 1e6:.0f} um of its goal; its "
          f"two ends differ by {np.abs(w[:, 6]).max() * 1e6:.0f} um at rest")
    print(f"  While moving they differ by up to {skew_mm(True):.1f} mm over {SPAN_M} m; "
          f"without watching each other, {skew_mm(False):.0f} mm")
    print(f"  Scanning a field would need {WRITE_CM2_S / FIELD_M[0] / 1e4 * 1e3:.2f} mm/s; the "
          f"slowest drive gives {LOW_DRIVE * g.left.top_speed * 1e3:.0f} mm/s")


def draw(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titlelocation": "left"})
    g, _ = write_district()
    log, w = np.array(g.log), np.array(g.writes)
    blue, brown, green = "#1F5F8B", "#A3761B", "#3C7D4F"
    fig = plt.figure(figsize=(10.5, 5.4), layout="constrained")
    grid = fig.add_gridspec(3, 2)

    ax = fig.add_subplot(grid[:, 0])
    x, y = (log[:, 1] + log[:, 2]) / 2 * 1e3, log[:, 3] * 1e3
    ax.plot(x, y, color=blue, linewidth=1, label="path of the writer")
    ax.plot(w[:, 2] * 1e3, w[:, 3] * 1e3, "s", color=brown, markersize=5,
            label="stop to write a field")
    ax.set(title="Simulated: gantry over one district", xlabel="along the slab (mm)",
           ylabel="across the slab (mm)", aspect="equal",
           xlim=(w[:, 2].min() * 1e3 - 60, w[:, 2].max() * 1e3 + 60),
           ylim=(w[:, 3].min() * 1e3 - 60, w[:, 3].max() * 1e3 + 60))
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncols=2,
              fontsize=9)

    # one step along a row, a field, and the step to the next row
    k = int(np.flatnonzero(np.diff(w[:, 3]) > 1e-6)[1])
    start, pause, cut = w[k - 1, 0] + w[k - 1, 1], w[k, 1], 0.5
    write_at = w[k, 0] - start
    t = log[:, 0] - start
    keep = (t >= 0) & (t <= w[k + 1, 0] - start)
    shown = np.where(t > write_at + pause / 2, t - pause + cut, t)
    last = None
    for row, (title, columns) in enumerate((
            ("Speed (mm/s)", ((5, blue, "-", "bridge"), (7, brown, "--", "trolley"))),
            ("Motor drive (%)", ((9, blue, "-", None), (11, brown, "--", None))),
            ("Height of the writer (mm)", ((4, green, "-", "lift"),)))):
        ax = last = fig.add_subplot(grid[row, 1], sharex=last)
        factor = 100 if row == 1 else 1e3
        for c, color, style, label in columns:
            ax.plot(shown[keep], log[keep, c] * factor, color=color, linestyle=style,
                    linewidth=1.3, label=label)
        ax.axvspan(write_at, write_at + cut, color="#6B6B6B", alpha=0.25,
                   linewidth=0, label=f"writing, {pause:.0f} s (cut short)" if row == 0 else None)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        if row < 2:
            ax.tick_params(labelbottom=False)
    last.set_xlabel("time without most of the writing (s)")
    fig.legend(*[sum(z, []) for z in zip(*(a.get_legend_handles_labels()
                                           for a in fig.axes[1:]))],
               loc="upper center", bbox_to_anchor=(0.77, 0.0), frameon=False, ncols=4,
               fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("build"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    summary()
    draw(a.out / "gantry.png")


if __name__ == "__main__":
    main()
