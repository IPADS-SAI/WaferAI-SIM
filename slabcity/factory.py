#!/usr/bin/env python3
"""3D pictures of a slab, the writer that hangs over it, and the factory around it.

pytransform3d keeps track of what is mounted on what: the hall carries the rails, the
rails carry the bridge, the bridge carries the trolley, and so on down to the writer.
Moving one frame moves everything below it. gantry.py says where the gantry is at each
moment, and the chip's map comes from slab_map.py.

The factory is a concept. Nothing in it has been engineered or built.
"""
import argparse
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytransform3d.rotations as pr
import pytransform3d.transformations as pt
from pytransform3d.transform_manager import TransformManager

import gantry
from gantry import COLUMNS, LAST_COLUMN, PARKED, PLACES, SPAN_M, TILE_M
from robots.drive import DifferentialDrive, approach
from slab_map import CELL_MM, TILE_CELLS, District

# --- Sizes in metres, all assumed --------------------------------------------------
SLAB_TOP = 0.90
LENGTH, WIDTH = PLACES[0] * TILE_M, PLACES[1] * TILE_M
RAIL_Z = 2.45
RAIL_Y = (WIDTH / 2 - SPAN_M / 2, WIDTH / 2 + SPAN_M / 2)
HALL = (-2.3, 6.3, -1.75, 4.3, 3.3)             # x, y, height
ARM_BASE, UPPER_ARM, FOREARM = (3.75, 0.95, 0.72), 0.80, 0.80
WRIST = 0.20                                    # from the wrist down to the tile
RACK = (4.45, 1.95)                             # stack of new tiles
TILE_THICK = 0.012                              # drawn thicker than a wafer

COLORS = {
    District.ROM_WEIGHTS: "#3B7DB0", District.SCRATCHPAD: "#5BA36F",
    District.COLD_DB: "#8C6BB1", District.RETIRED: "#8F979E", District.FREE: "#D9DEE3",
    District.DEAD: "#3A3F44", District.STITCH_BOUNDARY: "#EEF1F3"}
NEW, FRAME, RAIL, MOTOR, WHITE = "#E8872B", "#4A5560", "#7C8894", "#C8452F", "#E4E8EB"
COOL, HOT, POWER, ARM = "#3E8FC4", "#C9654F", "#D9A521", "#E0A030"


def rgb(color):
    if not isinstance(color, str):
        return np.asarray(color, float)
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def at(x=0.0, y=0.0, z=0.0, turn=0.0, axis=2):
    """Transform: a rotation about one axis, then a shift."""
    return pt.transform_from(pr.active_matrix_from_angle(axis, turn), (x, y, z))


class Scene:
    """Flat pieces to draw, in metres. Large faces are cut up, so that sorting them by
    distance from the viewer hides what should be hidden."""

    def __init__(self, piece=0.25):
        self.piece = piece
        self.quads, self.colors, self.levels = [], [], []
        self.light = np.array([-0.35, -0.55, 0.76])

    def face(self, corner, u, v, color, alpha=1.0, piece=None, level=1, shade=True):
        """Parallelogram with one corner and two edges."""
        corner, u, v = (np.asarray(a, float) for a in (corner, u, v))
        piece = piece or self.piece
        nu, nv = (max(1, math.ceil(np.linalg.norm(e) / piece)) for e in (u, v))
        n = np.cross(u, v)
        size = np.linalg.norm(n)
        if size < 1e-12:
            return
        bright = 0.66 + 0.34 * max(0.0, n @ self.light / size) if shade else 1.0
        rgba = np.append(np.clip(rgb(color) * bright, 0, 1), alpha)
        for i in range(nu):
            for j in range(nv):
                a, b = corner + u * i / nu + v * j / nv, corner + u * (i + 1) / nu + v * j / nv
                self.quads.append([a, b, b + v / nv, a + v / nv])
                self.colors.append(rgba)
                self.levels.append(level)

    def box(self, frame, size, color, center=(0, 0, 0), top=True, **kw):
        """Box in a frame (4x4 transform). The center is given in that frame."""
        r, size = frame[:3, :3], np.asarray(size, float)
        c = (frame @ np.append(center, 1))[:3]
        e = [r[:, k] * size[k] for k in range(3)]
        for k in range(3):
            a, b = e[(k + 1) % 3], e[(k + 2) % 3]
            for s in (-1, 1):
                if k == 2 and s == 1 and not top:
                    continue
                u, v = (a, b) if s > 0 else (b, a)
                self.face(c + s * e[k] / 2 - a / 2 - b / 2, u, v, color, **kw)

    def tube(self, start, end, radius, color, n=10, caps=True, piece=None, **kw):
        """Cylinder between two points."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        d = end - start
        w = d / np.linalg.norm(d)
        u = np.cross(w, [0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        ring = [radius * (math.cos(t) * u + math.sin(t) * v)
                for t in np.linspace(0, 2 * math.pi, n + 1)]
        for a, b in zip(ring, ring[1:]):
            self.face(start + a, b - a, d, color, piece=piece, **kw)
        if caps:
            for p, sign in ((start, -1), (end, 1)):
                n_ = w * sign
                bright = 0.66 + 0.34 * max(0.0, n_ @ self.light)
                self.quads.append([p + a for a in ring[:-1]])
                self.colors.append(np.append(np.clip(rgb(color) * bright, 0, 1),
                                             kw.get("alpha", 1.0)))
                self.levels.append(kw.get("level", 1))

    def ball(self, center, radius, color, n=8):
        t, p = np.linspace(0, math.pi, n // 2 + 1), np.linspace(0, 2 * math.pi, n + 1)
        q = lambda a, b: np.asarray(center) + radius * np.array(
            [math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)])
        for a0, a1 in zip(t, t[1:]):
            for b0, b1 in zip(p, p[1:]):
                c = [q(a0, b0), q(a1, b0), q(a1, b1), q(a0, b1)]
                out = sum(c) / 4 - np.asarray(center)
                bright = 0.66 + 0.34 * max(0.0, out @ self.light / np.linalg.norm(out))
                self.quads.append(c)
                self.colors.append(np.append(np.clip(rgb(color) * bright, 0, 1), 1.0))
                self.levels.append(1)


# --- Where everything is -----------------------------------------------------------
def frames(x=PARKED[0], y=PARKED[1], lift=gantry.LIFT_M, skew=0.0, arm=None):
    """Transform manager of the whole factory for one moment."""
    tm = TransformManager()
    add = lambda child, parent, t: tm.add_transform(child, parent, t)
    add("slab", "hall", at(z=SLAB_TOP))
    add("rails", "hall", at(y=WIDTH / 2, z=RAIL_Z))
    add("bridge", "rails", at(x=x, z=-0.16, turn=-skew / SPAN_M))
    add("trolley", "bridge", at(y=y - WIDTH / 2, z=-0.17))
    # the column slides through the trolley, so that the writer meets the slab
    add("column", "trolley", at(z=SLAB_TOP + 0.55 - (RAIL_Z - 0.33) + lift))
    add("enclosure", "column", at(z=-0.36))
    add("writer", "enclosure", at(z=-0.02))
    turn, shoulder, elbow = arm or arm_angles((RACK[0], RACK[1], 1.25))
    add("arm base", "hall", at(*ARM_BASE))
    add("arm turn", "arm base", at(z=0.18, turn=turn))
    # arms point along x; a positive angle lifts them
    add("upper arm", "arm turn", at(z=0.12, turn=-shoulder, axis=1))
    add("forearm", "upper arm", at(x=UPPER_ARM, turn=elbow, axis=1))
    add("hand", "forearm", at(x=FOREARM, turn=shoulder - elbow, axis=1))
    return tm


def arm_angles(tip):
    """(turn, shoulder, elbow) that put the underside of the hand at a point.

    The hand always points down. Two links and the law of cosines, elbow up.
    """
    dx, dy = tip[0] - ARM_BASE[0], tip[1] - ARM_BASE[1]
    reach, height = math.hypot(dx, dy), tip[2] + WRIST - ARM_BASE[2] - 0.30
    far = math.hypot(reach, height)
    if not abs(UPPER_ARM - FOREARM) < far < UPPER_ARM + FOREARM:
        raise ValueError(f"the arm cannot reach {tip}")
    inner = math.acos((UPPER_ARM ** 2 + far ** 2 - FOREARM ** 2) / (2 * UPPER_ARM * far))
    bend = math.pi - math.acos((UPPER_ARM ** 2 + FOREARM ** 2 - far ** 2)
                               / (2 * UPPER_ARM * FOREARM))
    return math.atan2(dy, dx), math.atan2(height, reach) + inner, bend


def next_tile():
    """Center of the place where the arm puts its tile, on top of the pedestal."""
    return ((COLUMNS + 0.5) * TILE_M, (LAST_COLUMN + 0.5) * TILE_M, SLAB_TOP)


# --- Parts ---------------------------------------------------------------------------
@lru_cache
def chip_surface(step, written=None):
    """Rectangles of one color on the slab: (x, y, width, depth, color), in metres.

    `written` is how many fields of the new district are done; None means all.
    """
    slab, new = gantry.grown_slab()
    code = np.where(slab.hole, -1, slab.kind).astype(int)
    for x, y in gantry.fields(slab, new)[:written]:
        a, b = (slice(max(0, round((c - f / 2) * 1000 / CELL_MM)),
                      round((c + f / 2) * 1000 / CELL_MM))
                for c, f in ((y, gantry.FIELD_M[1]), (x, gantry.FIELD_M[0])))
        code[a, b] = np.where(slab.owner[a, b] == new, 99, code[a, b])
    code[(slab.owner == new) & (code != 99)] = 98
    code = code[step // 2::step, step // 2::step]
    size, out = step * CELL_MM / 1000, []
    for j, row in enumerate(code):
        edges = np.flatnonzero(np.diff(row)) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(row)]):
            if row[a] >= 0:
                color = {99: NEW, 98: "#F7DCC0"}.get(row[a]) or COLORS[District(row[a])]
                out.append((a * size, j * size, (b - a) * size, size, color))
    return out


def add_slab(s, step=3, piece=0.2, written=None, joints=True):
    top = SLAB_TOP
    full, part = COLUMNS * TILE_M, LAST_COLUMN * TILE_M
    s.face((0, 0, top), (LENGTH, 0, 0), (0, WIDTH, 0), "#B9CBD8", piece=piece, level=1.5)
    for x, y, w, d, color in chip_surface(step, written):
        s.face((x, y, top), (w, 0, 0), (0, d, 0), color, piece=9, shade=False, level=2)
    for k in range((COLUMNS + 2) * joints):         # joints between tiles
        s.face((k * TILE_M - 0.003, 0, top), (0.006, 0, 0),
               (0, WIDTH if k <= COLUMNS else part, 0), "#FFFFFF", piece=9, shade=False,
               level=3)
    for k in range((PLACES[1] + 1) * joints):
        s.face((0, k * TILE_M - 0.003, top), ((COLUMNS + (k <= LAST_COLUMN)) * TILE_M, 0, 0),
               (0, 0.006, 0), "#FFFFFF", piece=9, shade=False, level=3)
    # silicon, a cold plate with room for more tiles, and the plate that brings power
    s.box(at(full / 2, WIDTH / 2, top - 0.012), (full, WIDTH, 0.022), "#4E5963", top=False)
    s.box(at(full + TILE_M / 2, part / 2, top - 0.012), (TILE_M, part, 0.022), "#4E5963",
          top=False)
    s.box(at(LENGTH / 2, WIDTH / 2, top - 0.065), (LENGTH, WIDTH, 0.08), COOL, top=False)
    s.box(at(LENGTH / 2, WIDTH / 2, top - 0.155), (LENGTH, WIDTH, 0.10), POWER, top=False)


def add_pedestal(s):
    """Power from below, coolant in and out, on legs that stand on dampers."""
    for x in np.linspace(0.12, LENGTH - 0.12, 5):
        for y in (0.12, WIDTH - 0.12):
            s.box(at(x, y, 0.38), (0.10, 0.10, 0.64), FRAME)
            s.box(at(x, y, 0.03), (0.18, 0.18, 0.06), "#2F363C")
    for x in np.linspace(0.45, LENGTH - 0.45, 4):
        s.box(at(x, WIDTH / 2, 0.42), (0.34, 1.1, 0.5), "#8A949D")
        s.box(at(x, WIDTH / 2 - 0.556, 0.55), (0.26, 0.01, 0.06), POWER)
    for y, z, color in ((-0.10, 0.66, COOL), (-0.10, 0.50, HOT)):
        s.tube((-0.25, y, z), (LENGTH, y, z), 0.045, color)
        for x in np.linspace(0.35, LENGTH - 0.35, 6):
            s.tube((x + (0.06 if color == HOT else 0), y, z),
                   (x + (0.06 if color == HOT else 0), y, 0.84), 0.016, color, n=6)
            s.tube((x + (0.06 if color == HOT else 0), y, 0.84),
                   (x + (0.06 if color == HOT else 0), 0.02, 0.84), 0.016, color, n=6)


def add_motor(s, frame, center, axis, size=0.07):
    """Motor body and a gearbox, in a frame of something that it moves."""
    d = np.eye(3)[axis]
    p = lambda k: (frame @ np.append(np.asarray(center) + d * k, 1))[:3]
    s.tube(p(-size), p(size), size * 0.62, MOTOR, n=12)
    s.tube(p(size), p(size * 1.7), size * 0.45, "#2F363C", n=10)


def add_gantry(s, tm, see_through=True):
    rails, bridge, trolley, column, enclosure, writer = (
        tm.get_transform(f, "hall") for f in
        ("rails", "bridge", "trolley", "column", "enclosure", "writer"))
    x0, x1 = -1.15, LENGTH + 0.25
    for side in (-1, 1):
        y = side * SPAN_M / 2
        s.box(rails, (x1 - x0, 0.10, 0.14), RAIL, ((x0 + x1) / 2, y, 0.02))
        s.box(rails, (x1 - x0, 0.03, 0.03), "#2F363C", ((x0 + x1) / 2, y - side * 0.065, -0.03))
        for x in (x0 + 0.08, (x0 + x1) / 2, x1 - 0.08):
            s.box(at(x, WIDTH / 2 + y, (RAIL_Z - 0.05) / 2), (0.12, 0.12, RAIL_Z - 0.05), FRAME)
            s.box(at(x, WIDTH / 2 + y, 0.02), (0.26, 0.26, 0.04), "#2F363C")
        # carriage at this end of the bridge
        s.box(bridge, (0.34, 0.13, 0.08), FRAME, (0, y, 0.05))
        add_motor(s, bridge, (0.0, y - side * 0.13, 0.20), 2)
    s.box(bridge, (0.16, SPAN_M - 0.1, 0.17), "#5D6B78", (0, 0, -0.06))
    s.box(bridge, (0.02, SPAN_M - 0.3, 0.03), "#C9D1D8", (-0.09, 0, -0.02))
    s.box(trolley, (0.30, 0.26, 0.20), FRAME, (0, 0, 0.03))
    add_motor(s, trolley, (0.20, 0.0, 0.05), 1)
    add_motor(s, trolley, (0.0, 0.0, 0.20 + 0.10), 2)
    length = RAIL_Z - 0.25 - (SLAB_TOP + 0.35)
    s.box(column, (0.11, 0.11, length), "#C9D1D8", (0, 0, length / 2 - 0.20))
    # the sealed enclosure, with the writer inside
    s.box(writer, (0.15, 0.17, 0.13), "#2F363C", (0, 0, -0.02))
    s.box(writer, (0.20, 0.22, 0.03), "#9AA5AE", (0, 0, 0.07))
    for dx in np.linspace(-0.05, 0.05, 4):
        b = (writer @ np.array([dx, 0, -0.09, 1]))[:3]
        s.tube(b, b - [0, 0, 0.075], 0.004, NEW, n=5)
    s.box(enclosure, (0.40, 0.42, 0.30), "#BFD9EA", alpha=0.28 if see_through else 1.0)
    for dx in (-0.2, 0.2):
        for dy in (-0.21, 0.21):
            s.box(enclosure, (0.016, 0.016, 0.31), FRAME, (dx, dy, 0))
    s.box(enclosure, (0.42, 0.44, 0.02), FRAME, (0, 0, 0.155))
    # cables and gas lines to the writer
    p0, p1 = (bridge @ np.array([0.12, SPAN_M / 2 - 0.2, 0.08, 1]))[:3], (
        trolley @ np.array([0.12, 0.1, 0.12, 1]))[:3]
    chain = [p0 + (p1 - p0) * t + [0, 0, 0.25 * math.sin(math.pi * t)]
             for t in np.linspace(0, 1, 9)]
    for a, b in zip(chain, chain[1:]):
        s.tube(a, b, 0.02, "#22272B", n=6, caps=False)


def add_tile(s, center, turn=0.0):
    t = at(*center, turn=turn)
    s.box(t, (TILE_M * 0.97, TILE_M * 0.97, TILE_THICK), COLORS[District.FREE],
          (0, 0, TILE_THICK / 2), piece=0.11)


def add_arm(s, tm, holds=True):
    base = tm.get_transform("arm base", "hall")
    s.box(at(ARM_BASE[0], ARM_BASE[1], ARM_BASE[2] / 2), (0.36, 0.36, ARM_BASE[2]), FRAME)
    p = lambda f, v=(0, 0, 0): (tm.get_transform(f, "hall") @ np.append(v, 1))[:3]
    s.tube(base[:3, 3], base[:3, 3] + [0, 0, 0.20], 0.13, ARM, n=12)
    for f in ("upper arm", "forearm"):
        s.tube(p(f, (0, -0.10, 0)), p(f, (0, 0.10, 0)), 0.085, MOTOR, n=12)
    s.tube(p("upper arm"), p("forearm"), 0.065, ARM)
    s.tube(p("forearm"), p("hand"), 0.05, ARM)
    s.tube(p("hand", (0, -0.07, 0)), p("hand", (0, 0.07, 0)), 0.06, MOTOR, n=12)
    s.tube(p("hand"), p("hand", (0, 0, -WRIST + 0.05)), 0.03, "#2F363C")
    turn = tm.get_transform("arm turn", "hall")
    angle = math.atan2(turn[1, 0], turn[0, 0])
    tip = p("hand", (0, 0, -WRIST))
    s.box(at(*tip, turn=0), (0.15, 0.15, 0.03), "#2F363C", (0, 0, 0.035))
    if holds:
        add_tile(s, tip)
    return tip, angle


def add_cart(s, pose, tiles=3):
    x, y, yaw = pose
    f = at(x, y, 0, turn=yaw)
    s.box(f, (0.46, 0.66, 0.18), "#3E6E8E", (0, 0, 0.17))
    s.box(f, (0.40, 0.08, 0.05), "#BFE3F5", (0, 0.315, 0.20))
    for dx in (-0.22, 0.22):
        for dy in (-0.22, 0.22):
            a, b = ((f @ np.array([dx + e, dy, 0.07, 1]))[:3] for e in (-0.03, 0.03))
            s.tube(a, b, 0.07, "#22272B", n=10)
    for k in range(tiles):
        s.box(f, (0.21, 0.21, 0.012), COLORS[District.FREE], (0, -0.05, 0.29 + 0.03 * k))


def add_person(s, x, y, color="#F4F6F7"):
    """1.75 m tall, in a clean-room suit."""
    for dy in (-0.09, 0.09):
        s.tube((x, y + dy, 0.0), (x, y + dy, 0.85), 0.075, color, n=8)
    s.tube((x, y, 0.82), (x, y, 1.42), 0.17, color, n=10)
    for dy in (-0.22, 0.22):
        s.tube((x, y + dy, 1.36), (x - 0.06, y + dy, 0.84), 0.05, color, n=6)
    s.ball((x, y, 1.60), 0.13, color, n=10)
    s.box(at(x - 0.115, y, 1.61), (0.05, 0.15, 0.06), "#35424C")


def add_hall(s):
    """Floor, two walls, and what stands along them."""
    x0, x1, y0, y1, h = HALL
    nx, ny = round((x1 - x0) / 0.6), round((y1 - y0) / 0.6)
    for i in range(nx):
        for j in range(ny):
            s.face((x0 + i * (x1 - x0) / nx, y0 + j * (y1 - y0) / ny, 0),
                   ((x1 - x0) / nx, 0, 0), (0, (y1 - y0) / ny, 0),
                   "#DDE2E6" if (i + j) % 2 else "#D3D9DE", piece=1, shade=False, level=-2)
    s.face((x0, y1, 0), (x1 - x0, 0, 0), (0, 0, h), "#EEF1F3", piece=1, shade=False, level=-1)
    s.face((x0, y0, 0), (0, y1 - y0, 0), (0, 0, h), "#E3E8EC", piece=1, shade=False, level=-1)
    # control room behind glass, for people only
    a, b = 2.9, 5.9
    s.face((a, y1 - 0.01, 0.9), (b - a, 0, 0), (0, 0, 1.5), "#9CC4DC", piece=5, shade=False,
           level=-0.9)
    for x in np.linspace(a, b, 5):
        s.face((x - 0.02, y1 - 0.02, 0.9), (0.04, 0, 0), (0, 0, 1.5), FRAME, piece=5,
               shade=False, level=-0.8)
    for z in (0.88, 2.38):
        s.face((a - 0.02, y1 - 0.02, z), (b - a + 0.04, 0, 0), (0, 0, 0.05), FRAME, piece=5,
               shade=False, level=-0.8)
    for x in (3.5, 5.0):                # desks seen through the glass
        s.face((x, y1 - 0.015, 1.05), (0.55, 0, 0), (0, 0, 0.33), "#2F4858", piece=5,
               shade=False, level=-0.85)
    # door with an air lock
    s.face((1.2, y1 - 0.01, 0), (1.1, 0, 0), (0, 0, 2.1), "#C4CDD4", piece=5, shade=False,
           level=-0.9)
    s.face((1.73, y1 - 0.02, 0), (0.04, 0, 0), (0, 0, 2.1), FRAME, piece=5, shade=False,
           level=-0.8)
    for dx in (1.35, 1.9):
        s.face((dx, y1 - 0.02, 1.2), (0.25, 0, 0), (0, 0, 0.6), "#9CC4DC", piece=5,
               shade=False, level=-0.8)
    # power cabinets along the back wall
    for k in range(4):
        c = at(-1.75 + 0.62 * k, y1 - 0.32, 0.95)
        s.box(c, (0.58, 0.5, 1.9), WHITE)
        s.box(c, (0.44, 0.01, 0.12), POWER, (0, -0.256, 0.65))
        s.box(c, (0.03, 0.02, 0.25), FRAME, (0.2, -0.26, 0.1))
    s.box(at(-0.82, y1 - 0.32, 2.02), (2.4, 0.18, 0.10), POWER)
    # coolant tanks, pumps and pipes along the left wall
    for y, color in ((2.3, COOL), (1.5, HOT)):
        s.tube((x0 + 0.45, y, 0.1), (x0 + 0.45, y, 1.75), 0.30, WHITE, n=16)
        s.tube((x0 + 0.45, y, 1.3), (x0 + 0.45, y, 1.42), 0.33, color, n=16, caps=False)
    for y, z, color in ((0.55, 0.66, COOL), (0.15, 0.50, HOT)):
        s.box(at(x0 + 0.5, y, 0.14), (0.5, 0.26, 0.28), FRAME)
        s.tube((x0 + 0.32, y, 0.38), (x0 + 0.66, y, 0.38), 0.11, MOTOR, n=12)
        s.tube((x0 + 0.72, y, 0.38), (x0 + 0.72, y, z), 0.045, color)
        s.tube((x0 + 0.72, y, z), (-0.25, y, z), 0.045, color)
        s.tube((-0.25, y, z), (-0.25, -0.10, z), 0.045, color)
        tank = 2.3 if color == COOL else 1.5
        s.tube((x0 + 0.45, y, 0.38), (x0 + 0.45, tank, 0.38), 0.045, color)
    # stack of new tiles for the arm
    s.box(at(*RACK, 0.45), (0.5, 0.5, 0.9), FRAME)
    for k in range(6):
        add_tile(s, (*RACK, 0.92 + 0.03 * k))
    # filters in the ceiling, only their outline
    for x in np.linspace(x0 + 0.9, x1 - 0.9, 5):
        s.face((x - 0.5, y1 - 0.02, h - 0.28), (1.0, 0, 0), (0, 0, 0.2), "#CFE3EF", piece=5,
               shade=False, level=-0.8)


def factory(state, hall=True, step=3, joints=True):
    """Scene and frames for one moment. state: see standing() and film()."""
    tm = frames(state.x, state.y, state.lift, state.skew, state.arm)
    s = Scene()
    if hall:
        add_hall(s)
        add_cart(s, state.cart, state.cart_tiles)
        add_person(s, 0.9, 3.2)
        add_person(s, 5.75, 0.9)
    add_pedestal(s)
    add_slab(s, step, written=state.written, joints=joints)
    if state.placed:
        x, y, z = next_tile()
        add_tile(s, (x, y, z - 0.02))
    add_gantry(s, tm)
    add_arm(s, tm, state.holds)
    return s, tm


def standing():
    """The moment for still pictures: writing a field while the arm brings a tile."""
    g, _ = gantry.write_district()
    _, _, x, y, *_ = g.writes[12]
    tx, ty, tz = next_tile()
    return SimpleNamespace(x=x, y=y, lift=0.0, skew=0.0, arm=arm_angles((tx, ty, tz + 0.22)),
                           holds=True, placed=False, cart=(4.75, 0.75, math.radians(25)),
                           cart_tiles=3, written=13)


# --- Drawing ---------------------------------------------------------------------------
def axes3d(fig, rect, view, box, focal=0.9, zoom=1.0):
    """3D axes without frame, with equal scales. box: x, y and z limits."""
    ax = fig.add_axes(rect, projection="3d")
    ax.set(xlim=box[0], ylim=box[1], zlim=box[2])
    ax.set_box_aspect([b[1] - b[0] for b in box], zoom=zoom)
    ax.set_proj_type("persp", focal_length=focal)
    ax.view_init(*view)
    ax.set_axis_off()
    ax.computed_zorder = False
    return ax


def show(ax, scene, strict=False):
    """Draw from back to front.

    Sorting by distance fails where pieces lie on each other, so those have a fixed order
    (level): first floor and walls, last the slab's surface. Everything beyond one of the
    planes that bound the slab, seen from the viewer's side, is drawn before the surface,
    and everything else after it.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    levels = np.array(scene.levels, float)
    mid = np.array([np.mean(q, axis=0) for q in scene.quads])
    before = (mid[:, 1] > WIDTH) | (mid[:, 0] < 0) | (mid[:, 2] < SLAB_TOP - 1e-6)
    order = np.where(levels == 1, np.where(before, 0, 9), levels)
    for z, level in enumerate(np.unique(levels if strict else order)):
        k = np.flatnonzero((levels if strict else order) == level)
        colors = np.array([scene.colors[i] for i in k])
        edges = colors.copy()
        edges[colors[:, 3] < 1, 3] = 0
        ax.add_collection3d(Poly3DCollection(
            [scene.quads[i] for i in k], facecolors=colors, edgecolors=edges,
            linewidths=0.25, zorder=z, zsort="average", clip_on=False))


def label(ax, point, text, place, size=9.5):
    """Text at a place on the picture (0 to 1), with a line to a point in the scene."""
    from mpl_toolkits.mplot3d import proj3d
    x, y, _ = proj3d.proj_transform(*point, ax.get_proj())
    if place[1] is None:            # at the height of the point
        pixel = ax.transData.transform((x, y))
        place = (place[0], ax.figure.transFigure.inverted().transform(pixel)[1])
    ax.annotate(text, (x, y), place, xycoords="data", textcoords="figure fraction",
                fontsize=size, ha="center", va="center", zorder=50,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#9AA5AE",
                          linewidth=0.6),
                arrowprops=dict(arrowstyle="-", color="#22272B", linewidth=0.8, shrinkA=0,
                                shrinkB=0))


def legend(fig, where, ncols=3, leave_out=(), **kw):
    from matplotlib.patches import Patch
    names = ((COLORS[District.ROM_WEIGHTS], "model weights (ROM)"),
             (COLORS[District.SCRATCHPAD], "memory"), (COLORS[District.COLD_DB], "database (ROM)"),
             (NEW, "being written"), (COLORS[District.RETIRED], "retired"),
             (COLORS[District.FREE], "free"))
    fig.legend(handles=[Patch(facecolor=c, edgecolor="#7C8894", linewidth=0.5, label=n)
                        for c, n in names if n not in leave_out], loc="lower center", bbox_to_anchor=where,
               ncols=ncols, frameon=False, fontsize=9.5, **kw)


HALL_BOX = ((-2.3, 6.3), (-1.75, 4.3), (0, 3.3))
HALL_VIEW = (30, -55)


def draw_factory(path):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 7.4))
    ax = axes3d(fig, (-0.06, -0.02, 1.12, 1.06), HALL_VIEW, HALL_BOX, zoom=1.25)
    st = standing()
    scene, tm = factory(st)
    show(ax, scene)
    fig.canvas.draw()
    p = lambda f, v=(0, 0, 0): (tm.get_transform(f, "hall") @ np.append(v, 1))[:3]
    y1 = HALL[3]
    for point, text, place in labels(p, y1):
        label(ax, point, text, place)
    fig.text(0.02, 0.965, "Slab City: concept of the slab, its writer and the factory",
             fontsize=13)
    legend(fig, (0.5, 0.0), ncols=6)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def labels(p, y1):
    return (
        (p("bridge", (0, 0.5, 0)), "Bridge", (0.50, 0.885)),
        (p("enclosure", (0.2, -0.21, 0)), "Writer in a\nsealed enclosure", (0.30, 0.115)),
        ((0.3, 0.0, SLAB_TOP - 0.02), "Slab", (0.17, 0.22)),
        ((ARM_BASE[0], ARM_BASE[1], 1.0), "Arm adds\nthe next tile", (0.66, 0.10)),
        ((4.75, 0.75, 0.2), "Cart brings tiles", (0.84, 0.13)),
        ((4.4, y1, 2.3), "Control room:\npeople only", (0.90, 0.80)),
        ((1.75, y1, 2.0), "Air lock", (0.66, 0.90)),
        ((-1.3, y1 - 0.32, 2.07), "Power", (0.29, 0.90)),
        ((-1.85, 1.5, 1.7), "Coolant", (0.08, 0.60)),
    )


def draw_writer(path):
    """Close view of the gantry over the district that is being written."""
    import matplotlib.pyplot as plt
    st = standing()
    full, tm = factory(st, hall=False, step=1)
    box = ((st.x - 0.62, st.x + 0.62), (-0.85, 0.95), (0.72, 2.75))
    s = Scene()
    for q, c, l in zip(full.quads, full.colors, full.levels):
        q = np.asarray(q)
        mid = q.mean(0)
        if l > 1:               # trim the surface exactly
            q = np.column_stack([np.clip(q[:, 0], *box[0]), np.clip(q[:, 1], *box[1]), q[:, 2]])
            if np.ptp(q[:, 0]) < 1e-9 or np.ptp(q[:, 1]) < 1e-9:
                continue
        elif mid[2] < SLAB_TOP or not all(b[0] <= v <= b[1] for v, b in zip(mid, box)):
            continue
        s.quads.append(q)
        s.colors.append(c)
        s.levels.append(l)
    x0, x1, y1 = *box[0], box[1][1]
    for z, t, color in ((0.012, 0.022, "#4E5963"), (0.065, 0.08, COOL), (0.155, 0.10, POWER)):
        s.box(at((x0 + x1) / 2, y1 / 2, SLAB_TOP - z), (x1 - x0, y1, t), color, top=False)
    fig = plt.figure(figsize=(8.6, 8.2))
    ax = axes3d(fig, (-0.05, -0.02, 1.1, 1.04), (22, -52), box, zoom=1.28)
    show(ax, s)
    fig.canvas.draw()
    p = lambda f, v=(0, 0, 0): (tm.get_transform(f, "hall") @ np.append(v, 1))[:3]
    for point, text, place in (
            (p("rails", (st.x - 0.45, -SPAN_M / 2, 0.05)), "Rail", (0.10, 0.90)),
            (p("bridge", (0, -SPAN_M / 2 + 0.13, 0.25)), "Bridge motor, one\nat each end", (0.34, 0.90)),
            (p("trolley", (0.22, 0, 0.05)), "Trolley motor", (0.87, 0.70)),
            (p("trolley", (0, 0, 0.32)), "Lift motor", (0.56, 0.93)),
            (p("column", (0, 0, 0.25)), "Column", (0.84, 0.56)),
            (p("enclosure", (0.2, 0.1, 0.05)), "Sealed enclosure", (0.86, 0.42)),
            (p("writer", (0.05, -0.085, 0)), "Writer on a\nfine stage", (0.32, 0.45)),
            ((st.x + 0.03, 0.34, SLAB_TOP), "District being\nwritten", (0.84, 0.24))):
        label(ax, point, text, place, 10)
    fig.text(0.03, 0.965, "Concept: the writer hangs from a gantry", fontsize=13)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def draw_layers(path):
    """The slab pulled apart, seen on a piece of 3 x 3 tiles."""
    import matplotlib.pyplot as plt
    s, n, gap = Scene(piece=9), 3, 0.22
    side = n * TILE_M
    slab, new = gantry.grown_slab()
    ys, xs = np.nonzero(slab.owner == new)
    c0 = min(int(xs.mean()) // TILE_CELLS, COLUMNS - n) * TILE_CELLS
    c0, r0 = max(0, c0 - TILE_CELLS), max(0, int(ys.mean()) // TILE_CELLS - 1) * TILE_CELLS
    plate = lambda k, color, t=0.02: (
        s.box(at(side / 2, side / 2, k * gap - t / 2), (side, side, t), color, level=k * 10))
    # 0: power
    plate(0, POWER, 0.03)
    for x in np.linspace(0.05, side - 0.05, 7):
        for y in np.linspace(0.05, side - 0.05, 7):
            s.tube((x, y, 0), (x, y, 0.05), 0.010, "#B5861A", n=8, level=1)
    # 1: cold plate with channels
    plate(1, COOL, 0.03)
    for y in np.linspace(0.04, side - 0.04, 9):
        s.face((0.02, y - 0.010, gap), (side - 0.04, 0, 0), (0, 0.020, 0), "#A9D3EC",
               shade=False, level=11)
    # 2: silicon tiles
    for i in range(n):
        for j in range(n):
            s.box(at((i + 0.5) * TILE_M, (j + 0.5) * TILE_M, 2 * gap - 0.006),
                  (TILE_M * 0.97, TILE_M * 0.97, 0.012), "#7C8894", level=20)
    # 3: transistors and multipliers, the same everywhere
    plate(3, "#C7D0D7", 0.006)
    cells = 30
    for i in range(cells):
        for j in range(cells):
            s.face(((i + 0.15) * side / cells, (j + 0.15) * side / cells, 3 * gap),
                   (0.7 * side / cells, 0, 0), (0, 0.7 * side / cells, 0),
                   "#5D6B78" if (i + j) % 2 else "#8496A5", shade=False, level=31)
    # 4: lower metal
    for k, (level, color) in enumerate(((40, "#B87333"), (41, "#D9935A"))):
        for q in np.linspace(0.01, side - 0.01, 34):
            u, v = ((0.006, 0, 0), (0, side, 0)) if k else ((side, 0, 0), (0, 0.006, 0))
            at_ = (q - 0.003, 0, 4 * gap + 0.004) if k else (0, q - 0.003, 4 * gap)
            s.face(at_, u, v, color, shade=False, level=level)
    # 5: top metal, which holds the weights
    size = CELL_MM / 1000
    code = np.where(slab.owner == new, 99, slab.kind)[r0:r0 + n * TILE_CELLS,
                                                       c0:c0 + n * TILE_CELLS]
    for j, row in enumerate(code):
        edges = np.flatnonzero(np.diff(row)) + 1
        for a, b in zip(np.r_[0, edges], np.r_[edges, len(row)]):
            color = NEW if row[a] == 99 else COLORS[District(row[a])]
            s.face((a * size, j * size, 5 * gap), ((b - a) * size, 0, 0), (0, size, 0), color,
                   shade=False, level=50)
    fig = plt.figure(figsize=(8.6, 7.6))
    ax = axes3d(fig, (-0.17, 0.04, 1.06, 0.94), (26, -58),
                ((0, side), (0, side), (-0.03, 5.1 * gap)), zoom=0.98)
    show(ax, s, strict=True)
    fig.canvas.draw()
    for k, text in enumerate(("Power feed, from below", "Cold plate with channels",
                              "Silicon tiles, butted together",
                              "Transistors and multipliers,\nthe same on every tile",
                              "Lower metal wiring",
                              "Top metal: weights, written\nafter the tile is in place")):
        label(ax, (side, side * 0.5, k * gap), text, (0.80, None), 10)
    fig.text(0.03, 0.965, "Concept: layers of the slab (thickness not to scale)", fontsize=13)
    legend(fig, (0.42, 0.0), ncols=4, leave_out=("memory", "database (ROM)"))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --- Film --------------------------------------------------------------------------------
def film(frames_=72):
    """States for a time-lapse: real movements, without the time spent writing."""
    g, _ = gantry.write_district()
    log, writes = np.array(g.log), np.array(g.writes)
    moving = log[:, 0].copy()
    for t, seconds, *_ in writes:
        moving[log[:, 0] >= t + seconds - 1e-6] -= seconds
    times = np.linspace(0, moving[-1], frames_)
    dt = times[1]

    # the arm takes a tile from the stack and places it
    tx, ty, tz = next_tile()
    stack = (*RACK, 0.92 + 0.03 * 5)
    def above(p, h):                    # turning behind the arm, not over the person
        turn, *rest = arm_angles((p[0], p[1], p[2] + h))
        return (turn % (2 * math.pi), *rest)

    plan = [(above(stack, 0.25), False), (above(stack, 0.0), False), (above(stack, 0.25), True),
            (above((tx, ty, tz), 0.25), True), (above((tx, ty, tz), 0.0), True),
            (above((tx, ty, tz), 0.25), False), (above(stack, 0.25), False)]
    arm, step, holds, placed = list(plan[0][0]), 1, False, False

    # the cart drives in from the air lock
    axis = lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0)
    root = SimpleNamespace(location=axis(), rotation_euler=axis())
    root.location.x, root.location.y, root.rotation_euler.z = 1.75, 3.35, -math.pi / 2
    cart = DifferentialDrive(root, track=0.44, wheel_radius=0.07, max_accel=0.25)
    states = []
    for t in times:
        k = min(np.searchsorted(moving, t), len(log) - 1)
        for _ in range(20):
            h = dt / 20
            # cart: along the wall, a right turn, then towards the arm
            yaw = root.rotation_euler.z
            if root.location.x < 3.55 and yaw > -math.pi / 2 - 0.01:
                cart.drive(0.12)
            elif abs(yaw) < math.pi - 0.02 and yaw < 0:
                cart.drive(0.03, -0.12)
            elif root.location.y > 2.35:
                cart.drive(0.06)
            else:
                cart.stop()
            cart.step(h)
            if step < len(plan):
                goal, _ = plan[step]
                arm = [approach(a, b, 0.10 * h) for a, b in zip(arm, goal)]
                if arm == list(goal):
                    if step == 1:
                        holds = True
                    if step == 4:
                        holds, placed = False, True
                    step += 1
        states.append(SimpleNamespace(
            x=(log[k, 1] + log[k, 2]) / 2, y=log[k, 3], lift=log[k, 4],
            skew=log[k, 2] - log[k, 1], arm=tuple(arm), holds=holds, placed=placed,
            cart=(root.location.x, root.location.y, root.rotation_euler.z), cart_tiles=3,
            written=int((writes[:, 0] + writes[:, 1] <= log[k, 0] + 1e-6).sum())))
    return states, times


def draw_film(path, frames_=72, width=880):
    import io
    import matplotlib.pyplot as plt
    from PIL import Image
    states, times = film(frames_)
    pictures = []
    for st, t in zip(states, times):
        fig = plt.figure(figsize=(7.6, 5.0))
        ax = axes3d(fig, (-0.06, -0.06, 1.12, 1.12), HALL_VIEW, HALL_BOX, zoom=1.28)
        show(ax, factory(st, step=4, joints=False)[0])
        fig.text(0.02, 0.02, f"{t:.0f} s of movement, {st.written} of 24 fields written",
                 fontsize=10)
        buffer = io.BytesIO()
        fig.savefig(buffer, dpi=width / 7.6, facecolor="white")
        plt.close(fig)
        pictures.append(Image.open(buffer).convert("RGB"))
    # one palette for all, with the colors of the small districts in it
    sample = pictures[frames_ // 2].copy()
    for k, color in enumerate((*COLORS.values(), NEW, "#FFFFFF")):
        sample.paste(color, (40 * k, 0, 40 * k + 40, 40))
    palette = sample.quantize(160, method=Image.Quantize.MEDIANCUT)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(path, save_all=True, append_images=pictures[1:], loop=0,
                     duration=[120] * (frames_ - 1) + [1500], optimize=True)


def draw_all(out, film_too=True):
    import matplotlib
    matplotlib.use("Agg")
    draw_factory(out / "factory.png")
    draw_writer(out / "writer.png")
    draw_layers(out / "layers.png")
    if film_too:
        draw_film(out / "factory.gif")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, default=Path("build"))
    p.add_argument("--no-film", action="store_true", help="skip factory.gif")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    draw_all(a.out, not a.no_film)


if __name__ == "__main__":
    main()
