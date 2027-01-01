"""Tests of the Python chip model, and of the C++ engine where it has been built.
Run with: python3 -m unittest"""
import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import chip
import engine
import simulate

CONFIG = chip.ROOT / "llm/test"
SMALL = dict(prompt=256, output=6, layers=2, stages=2)


class Memory(unittest.TestCase):
    def test_c_rules_throw_out_the_oldest_block(self):
        s = chip.Sram(100, managed=False)
        self.assertEqual(s.put("a", 60, 60), 0)
        self.assertEqual(s.put("b", 30, 30), 0)
        self.assertEqual(s.put("c", 30, 30), 60)        # a goes, all of it
        self.assertEqual(s.read("a"), (60, 30))         # b makes room for its return
        self.assertEqual(s.filled, 90)

    def test_managed_sram_streams_what_does_not_fit(self):
        s = chip.Sram(100, managed=True)
        for name in "xyz":
            s.set(chip.WEIGHT + name, chip.Block(60, 60))
        reads = [[s.read(chip.WEIGHT + n)[0] for n in "xyz"] for _ in range(3)]
        self.assertEqual([sum(r) for r in reads], [180, 80, 80])     # 100 bytes stay

    def test_weights_make_room_before_the_cache(self):
        s = chip.Sram(100, managed=True)
        s.set(chip.WEIGHT + "x", chip.Block(60))
        s.put(chip.CACHE + "0", 40, 40)
        self.assertEqual(s.put("result", 50, 50), 0)    # nothing to write back
        self.assertEqual(s.blocks[chip.CACHE + "0"].absent, 0)

    def test_cache_is_written_once(self):
        s = chip.Sram(100, managed=True)
        s.put(chip.CACHE + "0", 80, 80)
        self.assertEqual(s.put("result", 60, 60), 40)
        s.drop_dead()
        self.assertEqual(s.read(chip.CACHE + "0"), (40, 0))
        self.assertEqual(s.put("result", 60, 60), 0)
        self.assertEqual(s.filled, sum(b.here for b in s.blocks.values()))


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = chip.workload(**SMALL)
        cls.rom = chip.run(cls.work, chip.Chip(weights_in_rom=True)).passes
        cls.dram = chip.run(cls.work, chip.Chip()).passes

    def test_every_weight_is_used_for_every_token(self):
        for p in self.rom:
            tokens = SMALL["prompt"] if p.token == 0 else 1
            self.assertEqual(p.macs, chip.weights(self.work) * tokens)

    def test_prompt_reads_every_weight_once(self):
        biases_and_norms = self.dram[0].weight_read - chip.weights(self.work)
        self.assertGreaterEqual(biases_and_norms, 0)
        self.assertLess(biases_and_norms, 0.01 * chip.weights(self.work))
        self.assertEqual(sum(p.weight_read for p in self.rom), 0)

    def test_nothing_is_read_twice_when_all_fits(self):
        self.assertEqual(sum(p.dram_read for p in self.dram[1:]), 0)

    def test_rom_that_multiplies_sets_the_pace(self):
        """Four matrices in each of two layers, each read once for each token."""
        slow = chip.Chip(weights_in_rom=True, rom_read_ns=1e5)
        p = chip.run(self.work, slow).passes
        self.assertAlmostEqual(p[-1].time_ns / (2 * 4 * 1e5), 1, delta=0.03)
        self.assertGreater(p[0].time_ns, SMALL["prompt"] * 2 * 4 * 1e5)

    def test_attention_slows_down_as_the_context_grows(self):
        long = chip.run(chip.workload(**{**SMALL, "prompt": 1024}),
                        chip.Chip(weights_in_rom=True)).passes
        self.assertGreater(long[-1].time_ns, self.rom[-1].time_ns)

    def test_slow_dram_sets_the_pace(self):
        """Four cores share each layer; each reads its part of what does not fit."""
        c = replace(chip.Chip(), sram_bytes=8 << 20, dram_bytes_per_ns=1.0)
        p = chip.run(self.work, c).passes[-1]
        self.assertAlmostEqual(p.time_ns, p.dram_read / 4, delta=0.02 * p.time_ns)


class Pipeline(unittest.TestCase):
    """Several batches in the chip, one behind the other."""
    @classmethod
    def setUpClass(cls):
        cls.work = chip.workload(**{**SMALL, "layers": 4, "stages": 4, "output": 3})
        cls.rom = chip.Chip(weights_in_rom=True)

    def round_ns(self, c, flights):
        return simulate.settled(chip.run(self.work, c, flights=flights).passes)["time_ns"]

    def test_full_pipeline_gives_each_batch_its_full_speed(self):
        self.assertAlmostEqual(self.round_ns(self.rom, 4) / self.round_ns(self.rom, 1), 1,
                               delta=0.02)

    def test_every_batch_does_all_the_work(self):
        one, four = (chip.run(self.work, self.rom, flights=f).passes for f in (1, 4))
        self.assertEqual([4 * p.macs for p in one], [p.macs for p in four])

    def test_no_more_batches_than_stages(self):
        with self.assertRaises(ValueError):
            chip.run(self.work, self.rom, flights=5)

    def test_cache_memory_keeps_the_cache_out_of_dram(self):
        tiny = replace(self.rom, sram_bytes=2 << 20)
        traffic = [sum(p.dram_read for p in chip.run(self.work, c, flights=4).passes[1:])
                   for c in (tiny, replace(tiny, cache_bytes=8 << 20))]
        self.assertGreater(traffic[0], 0)
        self.assertEqual(traffic[1], 0)


@unittest.skipUnless(Path(engine.LIBRARY).exists(), "run 'make engine' to test the C++ side")
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = chip.workload(**SMALL)
        cls.hardware = json.loads(simulate.HARDWARE.read_text())
        cls.simulation = json.loads(
            (CONFIG / "simulation_config/default_spec.json").read_text())
        cls.simulation["noc"]["one_token_decode"] = True
        cls.simulation["memory"].update(beha_dram_tail=True, weights_in_rom=True)
        cls.result = engine.simulate(cls.work, cls.hardware, cls.simulation)

    def test_every_weight_is_used_for_every_token(self):
        self.assertEqual(self.result.stats["matmul_macs"],
                         chip.weights(self.work) * (SMALL["prompt"] + SMALL["output"]))

    def test_python_model_agrees(self):
        model = chip.run(self.work, chip.Chip(weights_in_rom=True), chip.ENGINE)
        ends = simulate.engine_token_ends(self.result)
        np.testing.assert_allclose([p.end_ns for p in model.passes], ends, rtol=0.02)
        # and for each operation, not only in total
        for name in ("Layernorm_f", "matmul_forward_pd", "Attention_f_pd", "Matmul_f",
                     "Gelu_f", "Residual_f"):
            ours = [r.compute_ns for r in model.records if r.name == name and r.core == 5]
            theirs = self.result.named(name)
            theirs = theirs["compute_ns"][theirs["core"] == 5]
            np.testing.assert_allclose(ours, theirs, atol=2, err_msg=name)

    def test_runs_repeat_exactly(self):
        again = engine.simulate(self.work, self.hardware, self.simulation)
        self.assertEqual(again.time_ns, self.result.time_ns)
        np.testing.assert_array_equal(again.trace, self.result.trace)

    def test_python_can_set_the_cost(self):
        same = engine.simulate(self.work, self.hardware, self.simulation,
                               cost=lambda op: op.default_ns)
        self.assertEqual(same.time_ns, self.result.time_ns)
        slower = engine.simulate(self.work, self.hardware, self.simulation,
                                 cost=lambda op: 2 * op.default_ns)
        self.assertGreater(slower.time_ns, 1.8 * self.result.time_ns)

    def test_errors_reach_python(self):
        def broken(op):
            raise KeyError("from the cost function")
        with self.assertRaisesRegex(KeyError, "from the cost function"):
            engine.simulate(self.work, self.hardware, self.simulation, cost=broken)
        with self.assertRaises(engine.EngineError):
            engine.simulate("no-such-file.json", self.hardware, self.simulation)
        too_small = {**self.hardware, "memory": {**self.hardware["memory"],
                                                 "sram_size": 1 << 16}}
        with self.assertRaisesRegex(engine.EngineError, "SRAM"):
            engine.simulate(self.work, too_small, self.simulation)


if __name__ == "__main__":
    unittest.main()
