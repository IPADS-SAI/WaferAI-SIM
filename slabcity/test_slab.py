"""Checks against known answers. Run with: python3 -m unittest"""
import unittest

import numpy as np

import defect_harvest as dh
import energy_model as em
import cache_memory as cm
import power_delivery as pd
import rom_speed as rs
import slabmodel as m
import topography as t
import wiring as wi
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


class CacheMemory(unittest.TestCase):
    def test_matches_the_paper(self):
        """2.6 Mbit per token of context, and 85 mJ to read 8192 tokens from HBM."""
        self.assertAlmostEqual(cm.cache_bits(1) / 1e6, 2.62, places=2)
        self.assertAlmostEqual(cm.token_energy(cm.HBM, 8192)[1], 0.085, places=3)

    def test_burst_trades_conversations_for_speed(self):
        self.assertEqual(cm.conversations(1), m.LAYERS)
        self.assertAlmostEqual(cm.cache_cm2(cm.MRAM, 4096, 4) * 4, cm.cache_cm2(cm.MRAM, 4096))
        self.assertEqual(cm.conversations(1000), 1)

    def test_only_the_gain_cell_needs_refresh(self):
        refresh = {x.name: cm.token_energy(x, 1024)[3] for x in cm.ON_SLAB}
        self.assertEqual([k for k, v in refresh.items() if v], ["gain cell"])

    def test_refresh_power(self):
        """Bits held, times a read and a write, for every retention period."""
        x, bits = cm.GAIN_CELL, cm.conversations(1) * cm.cache_bits(1024)
        watts = bits * (x.read_j + x.write_j) / x.retention_s
        self.assertAlmostEqual(cm.token_energy(x, 1024)[3] * cm.tokens_per_s(), watts)

    def test_travel_energy(self):
        """80 layers, 18432 values of 16 bits, over 100 mm."""
        self.assertAlmostEqual(cm.travel_energy(100),
                               80 * 18432 * 16 * 100 * cm.WIRE_J_BIT_MM)

    def test_kept_memory_makes_a_slab_last_longer(self):
        def versions(area, memory):
            return len(history(SlabMap(2, 2), area, memory_cm2=memory))
        self.assertGreater(versions(50, 50), 1.5 * versions(100, 0))


class RomSpeed(unittest.TestCase):
    def test_throughput_agrees_with_structure(self):
        """Two independent routes to the time FSDB needs to use all its weights."""
        self.assertAlmostEqual(rs.FSDB.read_s / (rs.FSDB_CYCLES / rs.FSDB_HZ), 1, delta=0.04)

    def test_conversations_solve_the_balance(self):
        """N = tokens/s x time per token."""
        for r in (rs.FSDB, rs.DSC_ROM):
            for x in (cm.MRAM, cm.SRAM):
                self.assertAlmostEqual(rs.conversations(r, x),
                                       rs.tokens_per_s(r) * rs.token_s(r, x))

    def test_less_energy_needs_more_conversations(self):
        self.assertGreater(rs.conversations(rs.FSDB, cm.MRAM, rs.IDEAL_J),
                           5 * rs.conversations(rs.FSDB, cm.MRAM))

    def test_warming_during_a_read_is_small(self):
        self.assertLess(rs.pulse(rs.FSDB)[1], 2)


class PowerDelivery(unittest.TestCase):
    def test_average_matches_the_cooling_limit(self):
        """Busy arrays times their pulse give back the power that sets their number."""
        for r in (rs.FSDB, rs.DSC_ROM):
            n = rs.conversations(r, cm.MRAM)
            reads = rs.SERIAL_MATRICES * r.read_s
            share = reads / (reads + rs.READ_S["STT-MRAM"] / n)
            self.assertAlmostEqual(pd.pulse_a_mm2(r) * n * share / pd.MATRICES,
                                   pd.average_a_mm2())

    def test_even_spacing_leaves_one_array_at_work(self):
        for r in (rs.FSDB, rs.DSC_ROM):
            g = pd.smooth_g(r)
            self.assertAlmostEqual(pd.region_peak(r, g, pd.even(r)), 1 / g)
            self.assertEqual(pd.region_peak(r, 1, pd.even(r)), 1)

    def test_grid_loss_of_strip_pads(self):
        """A pad as wide as the cell leaves nothing to cross; a small one costs more, near
        (ln(1/share) - 0.46) / 2 pi for a round pad of the same area (Poisson cell)."""
        self.assertGreater(pd.grid_factor(60, 0.1), pd.grid_factor(60, 0.5))
        radius = 0.1 / np.pi ** 0.5
        cell = np.pi ** -0.5            # round cell of the same area
        exact = (np.log(cell / radius) - (1 - (radius / cell) ** 2) / 2) / (2 * np.pi)
        self.assertAlmostEqual(pd.grid_factor(200) / exact, 1, delta=0.08)

    def test_dip_against_integration(self):
        """The formulas against stepping through the circuit in time."""
        from scipy.integrate import solve_ivp
        a, c, hz = 2.0, 1e-7, 5e6
        w = 2 * np.pi * hz / np.sqrt(2 + np.sqrt(5))
        for ramp in (0.0, 1e-7):
            def rhs(t, y):
                load = a * (min(t / ramp, 1) if ramp else 1)
                return [-load / c - 2 * w * y[0] - w ** 2 * y[1], y[0]]
            y = solve_ivp(rhs, (0, 5e-7), [0, 0], max_step=5e-10, rtol=1e-8).y[0]
            self.assertAlmostEqual(-y.min() / pd.dip_v(a, c, hz, ramp), 1, delta=2e-3)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.a = pd.pulse_a_mm2(rs.FSDB)

    def test_small_tiles_act_like_even_current(self):
        """Both voltage losses approach those of power_delivery.py."""
        tile, mean = 0.02, self.a / (106 * m.AREA_FACTOR)
        cell = wi.cell_mm(tile, 106)
        self.assertAlmostEqual(wi.pad_pitch_mm(self.a, tile, cell)
                               / pd.pad_pitch_mm(mean, pd.grid_factor()), 1, delta=0.06)
        self.assertAlmostEqual(wi.dip_v(self.a, tile, cell, 340e-9, 1e6)
                               / pd.dip_v(mean, 340e-9, 1e6), 1, delta=0.01)

    def test_large_tiles_need_closer_pads_and_faster_regulators(self):
        large, small = (wi.row(rs.FSDB, 106, parts) for parts in (1, 16))
        self.assertLess(large["pad_pitch_mm"], small["pad_pitch_mm"] / 5)
        self.assertGreater(large["trench_mhz"], small["trench_mhz"] * 20)

    def test_pad_loss_hardly_depends_on_the_mesh(self):
        for n in (90, 210):
            self.assertAlmostEqual(wi.pad_loss_v(self.a, 0.97, 14.1, 1.5, 3, n)
                                   / wi.pad_loss_v(self.a, 0.97, 14.1, 1.5), 1, delta=0.05)

    def test_mixing_eases_shared_wires_only(self):
        self.assertLess(wi.layer_share(rs.FSDB, 64), wi.layer_share(rs.FSDB, 4))
        self.assertGreater(wi.layer_share(rs.FSDB, 64, False),
                           wi.layer_share(rs.FSDB, 4, False))


if __name__ == "__main__":
    unittest.main()
