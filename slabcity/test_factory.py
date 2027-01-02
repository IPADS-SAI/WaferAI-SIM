"""Checks of the gantry, and of the 3D scene where pytransform3d is installed."""
import math
import unittest

import numpy as np

import gantry as g

try:
    import factory as f
except ImportError as error:
    if "pytransform3d" not in str(error):
        raise
    f = None


class Gantry(unittest.TestCase):
    def test_every_field_is_reached(self):
        """Within 50 um, which the fine stage has to make up for."""
        run, area = g.write_district()
        slab, new = g.grown_slab()
        self.assertEqual(len(run.writes), len(g.fields(slab, new)))
        self.assertLess(np.abs(np.array(run.writes)[:, 4:6]).max(), 50e-6)

    def test_writing_time(self):
        run, area = g.write_district()
        self.assertAlmostEqual(sum(w[1] for w in run.writes) / 3600,
                               area / (g.m.WAFER_MM2 / 100))

    def test_fields_cover_the_district(self):
        slab, new = g.grown_slab()
        centers = np.array(g.fields(slab, new))
        ys, xs = np.nonzero(slab.owner == new)
        p = np.column_stack([xs + 0.5, ys + 0.5]) * g.CELL_MM / 1000
        d = np.abs(p[:, None] - centers[None])
        inside = (d[..., 0] <= g.FIELD_M[0] / 2 + 1e-9) & (d[..., 1] <= g.FIELD_M[1] / 2 + 1e-9)
        self.assertTrue(inside.any(axis=1).all())

    def test_bridge_motors_must_watch_each_other(self):
        self.assertLess(g.skew_mm(True), 1)
        self.assertGreater(g.skew_mm(False), 20)


@unittest.skipIf(f is None, "needs pytransform3d: make factory")
class Factory(unittest.TestCase):
    def test_arm_reaches_its_goal(self):
        """The chain of frames against the formulas for the angles."""
        x, y, z = f.next_tile()
        for tip in ((x, y, z), (x, y, z + 0.2), (*f.RACK, 1.1)):
            tm = f.frames(arm=f.arm_angles(tip))
            hand = tm.get_transform("hand", "hall") @ np.array([0, 0, -f.WRIST, 1])
            np.testing.assert_allclose(hand[:3], tip, atol=1e-9)

    def test_writer_hangs_over_its_field(self):
        tm = f.frames(1.5, 0.3, lift=0.0)
        place = tm.get_transform("enclosure", "hall")[:3, 3]
        np.testing.assert_allclose(place[:2], (1.5, 0.3), atol=1e-9)
        gap = place[2] - 0.15 - f.SLAB_TOP          # the enclosure is 0.30 m high
        self.assertTrue(0 < gap < 0.06, gap)
        up = f.frames(1.5, 0.3, lift=0.01).get_transform("enclosure", "hall")[2, 3]
        self.assertAlmostEqual(up - place[2], 0.01)

    def test_film_places_the_tile_and_writes_everything(self):
        states, _ = f.film(40)
        self.assertTrue(states[-1].placed and not states[-1].holds)
        self.assertEqual(states[-1].written, len(g.write_district()[0].writes))
        for s in states:                            # the cart keeps clear of the stack
            self.assertGreater(math.hypot(s.cart[0] - f.RACK[0], s.cart[1] - f.RACK[1]), 0.5)


if __name__ == "__main__":
    unittest.main()
