"""Checks against known answers. Run with: python3 -m unittest"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import defect_harvest as dh
import energy_model as em
import simulate
import slabmodel as m
import topography as t
from slab_map import CELL_CM2, District, SlabMap, history


class Optics(unittest.TestCase):
    def coherent(self, half_pitch):
        """On-axis point source: the image has an exact formula."""
        return t.Writer("", 400, 0.5, 0, 1e-9, half_pitch)

    def test_three_beam_image_in_focus(self):
        w = self.coherent(600)      # orders 0 and +-1 pass; pitch 1200, cutoff 800
        x = np.arange(64) / 64
        exact = (0.5 + 2 / np.pi * np.cos(2 * np.pi * x)) ** 2
        np.testing.assert_allclose(t.image(w), exact, atol=1e-6)

    def test_three_beam_image_out_of_focus(self):
        w = self.coherent(600)
        # defocus that puts the side beams a quarter wave behind the center beam
        z = 0.25 * 400 / (1 - np.sqrt(1 - (400 / 1200) ** 2))
        x = np.arange(64) / 64
        exact = 0.25 + (2 / np.pi * np.cos(2 * np.pi * x)) ** 2
        np.testing.assert_allclose(t.image(w, z), exact, atol=1e-6)

    def test_no_image_below_resolution_limit(self):
        limit = 400 / (0.5 * 1.5)   # smallest pitch for source radius 0.5
        self.assertLess(t.contrast(t.Writer("", 400, 0.5, 0, 0.5, 0.98 * limit / 2)), 1e-9)
        self.assertGreater(t.contrast(t.Writer("", 400, 0.5, 0, 0.5, 1.1 * limit / 2)), 1e-3)

    def test_leveling_removes_a_tilt(self):
        y, x = np.mgrid[:64, :64]
        self.assertLess(t.leftover_nm(3.0 * x + 5.0 * y, 4).max(), 1e-6)


class Defects(unittest.TestCase):
    def test_density_is_reproduced(self):
        s = dh.scan((168, 168), 3.0)
        cm2 = 168 * 168 * CELL_CM2
        self.assertAlmostEqual((s.hard.sum() + s.mild.sum()) / cm2, 3.0, delta=0.1)

    def test_route_goes_around_a_wall(self):
        wall = np.zeros((5, 5), dtype=bool)
        wall[:4, 2] = True
        self.assertFalse(dh.xy_route_ok(wall, (0, 0), (0, 4)))
        self.assertEqual(dh.hops_from(wall, (0, 0))[0, 4], 12)

    def test_sealed_cell_is_unreachable(self):
        wall = np.zeros((5, 5), dtype=bool)
        wall[1, 0] = wall[0, 1] = True
        self.assertEqual(dh.hops_from(wall, (4, 4))[0, 0], -1)


class Map(unittest.TestCase):
    def test_area_is_conserved_and_districts_do_not_overlap(self):
        s = SlabMap(2, 2)
        before = s.area_cm2(District.FREE)
        a, b = s.place_flexible(285), s.place_rigid(285)
        self.assertNotEqual(a, b)
        self.assertGreaterEqual(s.area_cm2(District.ROM_WEIGHTS), 570)
        self.assertAlmostEqual(before, s.area_cm2(District.FREE) + s.area_cm2(District.ROM_WEIGHTS))

    def test_retired_area_is_never_reused(self):
        s = SlabMap(1, 1)
        ident = s.place_flexible(285)
        s.retire(ident)
        self.assertIsNone(s.place_flexible(285))
        self.assertGreater(s.area_cm2(District.RETIRED), 284)

    def test_dead_cells_are_avoided(self):
        h = dh.Harvest(dh.scan((42, 42), 10))
        self.assertTrue(h.dead.any())
        s = SlabMap(1, 1)
        s.apply_defects(h)
        s.place_flexible(200)
        self.assertTrue((s.kind[h.dead] == District.DEAD).all())

    def test_history_fills_the_slab(self):
        rows = history(SlabMap(2, 2), 285)
        self.assertEqual(rows[-1]["print"], 6)      # about 1720 cm2 usable


class Energy(unittest.TestCase):
    def test_agrees_with_the_paper_payback_time(self):
        _, seconds = m.payback(28, m.slab_overhead(28), m.GPU_J_FULL)
        self.assertAlmostEqual(em.shortest_lifetime(28, 1.0, m.GPU_J_FULL), seconds / em.MONTH, places=9)

    def test_breakeven_is_consistent(self):
        t_months = em.shortest_lifetime(28, 0.2, m.gpu_energy(64))
        self.assertAlmostEqual(em.total_energy(28, t_months, 0.2), m.gpu_energy(64), places=9)


class Simulate(unittest.TestCase):
    """The parts of simulate.py that do not need the simulator."""

    def counters(self, time_ns, dram_gb):
        return {"time_ns": time_ns, "dram_read_bytes": dram_gb * 1e9,
                "dram_write_bytes": 0, "matmul_macs": 0}

    def test_phases_skip_the_slow_first_tokens(self):
        starts = [self.counters(100, 5), self.counters(190, 9),
                  self.counters(200, 10), self.counters(203, 12)]
        prompt, token = simulate.phases(
            {"token_starts": starts, "total": self.counters(206, 14)})
        self.assertEqual(prompt["time_ns"], 100)
        self.assertEqual(token["time_ns"], 3)
        self.assertEqual(token["dram_read_bytes"], 2e9)

    def test_energy(self):
        dram, arithmetic = simulate.energy(self.counters(0, 1) | {"matmul_macs": 1e9}, 28)
        self.assertAlmostEqual(dram, 8e9 * m.HBM_J_PER_BIT)
        self.assertAlmostEqual(arithmetic, 1e9 * m.weight_energy(28))

    def test_model_matches_the_workload_generator(self):
        with tempfile.TemporaryDirectory() as d:
            folder = simulate.write_configs(Path(d), 1024, 20, 0)
            v = json.loads((folder / "workload.json").read_text())["vars"]
        self.assertEqual((v["P"], v["NH"], v["DH"], v["J"], v["L"]),
                         (simulate.HIDDEN, simulate.HEADS, simulate.HEAD,
                          simulate.FFN, simulate.LAYERS))


if __name__ == "__main__":
    unittest.main()
