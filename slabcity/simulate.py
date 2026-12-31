#!/usr/bin/env python3
"""Simulate one request with weights in DRAM and with weights in ROM.

Runs WaferAI-SIM twice on the same model, chip and prompt. The only difference is
where the weights are: fetched from DRAM into SRAM, or read in place from ROM beside
the multipliers, as in a slab. Build the simulator first with `make sim`.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import slabmodel as m

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = ROOT / "llm/test"
HARDWARE = CONFIG / "hardware_config/default/8x8.json"
LAYERS, STAGES, CORES_PER_STAGE = 32, 16, 4     # fills the 64 cores of 8x8.json
HIDDEN, HEADS, HEAD, FFN = 2560, 32, 128, 9728  # the generator's defaults
STALL_S, TRIES = 60, 3
SETTLED = 0.5       # part of the tokens, from the end, used for the steady rate


def model_weights():
    """Weights used per token, from the layer sizes: attention in and out, two FFN."""
    attention = HIDDEN * 3 * HEADS * HEAD + HEADS * HEAD * HIDDEN
    return LAYERS * (attention + 2 * HIDDEN * FFN)


def write_configs(build, prompt, output, rom_bits):
    """Workload, hardware and the two simulation configs. Returns their folder."""
    folder = build / "sim-config"
    folder.mkdir(parents=True, exist_ok=True)
    # The simulator opens ../DRAMSys and ../font, so it runs one level inside build/.
    for link in ("DRAMSys", "font"):
        if not (build / link).exists():
            (build / link).symlink_to(ROOT / link)
    subprocess.run([sys.executable, str(CONFIG / "tool_script/workload_autogen.py"),
                    "--T", str(prompt), "--avg_output", str(output), "--L", str(LAYERS),
                    "--pp", str(STAGES), "--tp", f"1_{CORES_PER_STAGE}",
                    "--output_dir", str(folder), "--output_name", "slab"], check=True)
    (folder / f"gpt_slab_1_{CORES_PER_STAGE}.json").rename(folder / "workload.json")

    hardware = json.loads(HARDWARE.read_text())
    hardware["memory"]["rom_bitwidth"] = rom_bits
    (folder / "hardware.json").write_text(json.dumps(hardware, indent=4))

    sim = json.loads((CONFIG / "simulation_config/default_spec.json").read_text())
    sim["noc"]["one_token_decode"] = True
    for name, in_rom in (("dram", False), ("rom", True)):
        sim["memory"]["weights_in_rom"] = in_rom
        (folder / f"{name}.json").write_text(json.dumps(sim, indent=4))
    return folder


def run(build, configs, name):
    """One simulation. The log grows steadily, so a log that stops means a stall."""
    folder = build / f"sim-{name}"
    folder.mkdir(exist_ok=True)
    log, stats = folder / "run.log", folder / "stats.json"
    command = [str(build / "sim/npusim"), "--seed", "1", "--stats-file", str(stats),
               "--workload-config", str(configs / "workload.json"),
               "--hardware-config", str(configs / "hardware.json"),
               "--simulation-config", str(configs / f"{name}.json"),
               "--mapping-config", str(CONFIG / "mapping_config/default_mapping.spec")]
    for _ in range(TRIES):
        stats.unlink(missing_ok=True)
        with open(log, "wb") as f:
            process = subprocess.Popen(command, cwd=folder, stdout=f, stderr=f)
            size, changed = 0, time.monotonic()
            while process.poll() is None:
                time.sleep(0.5)
                if log.stat().st_size != size:
                    size, changed = log.stat().st_size, time.monotonic()
                elif time.monotonic() - changed > STALL_S:
                    process.kill()
                    process.wait()
                    print(f"{name}: no progress for {STALL_S} s, starting again")
                    break
            else:
                break
    # The simulator returns 0 even when it gives up, so look for its last message.
    if not stats.exists() or b"All requests finished" not in log.read_bytes():
        raise SystemExit(f"{name}: the simulation did not finish; see {log}")
    log.unlink()                                    # hundreds of megabytes
    (folder / "events.json").unlink(missing_ok=True)
    return json.loads(stats.read_text())


def subtract(a, b):
    return {k: a[k] - b[k] for k in a}


def phases(stats):
    """(prompt, one generated token once settled) from one run's counters.

    The first tokens are slow with weights in DRAM, because the simulator writes
    leftovers of the prompt back to DRAM. The median of the later tokens avoids that.
    """
    marks = stats["token_starts"] + [stats["total"]]
    tokens = [subtract(b, a) for a, b in zip(marks, marks[1:])]
    late = tokens[int(len(tokens) * (1 - SETTLED)):]
    return marks[0], {k: statistics.median(t[k] for t in late) for k in late[0]}


def energy(phase, node):
    """(DRAM J, arithmetic J). Both designs pay the same for each multiplication."""
    dram = 8 * (phase["dram_read_bytes"] + phase["dram_write_bytes"]) * m.HBM_J_PER_BIT
    return dram, phase["matmul_macs"] * m.weight_energy(node)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--prompt", type=int, default=1024, help="prompt tokens (up to 1024 fits)")
    p.add_argument("--output", type=int, default=20, help="generated tokens")
    p.add_argument("--rom-bits", type=int, default=16384,
                   help="ROM bits read per cycle per core; 0 means no limit. The "
                        "default keeps the vector unit busy")
    p.add_argument("--node", type=int, default=28, choices=m.NODES,
                   help="process used for the arithmetic energy, nm")
    p.add_argument("--build", type=Path, default=HERE / "build")
    a = p.parse_args()
    if a.output < 2:
        p.error("--output must be at least 2")
    build = a.build.resolve()
    if not (build / "sim/npusim").exists():
        raise SystemExit("The simulator is not built: run 'make deps-sim' and 'make sim'")

    configs = write_configs(build, a.prompt, a.output, a.rom_bits)
    names = ("dram", "rom")
    with ThreadPoolExecutor(len(names)) as pool:
        stats = dict(zip(names, pool.map(lambda n: run(build, configs, n), names)))

    expected = model_weights() * (a.prompt + a.output)
    for name in names:
        if stats[name]["total"]["matmul_macs"] != expected:
            raise SystemExit(f"{name}: {stats[name]['total']['matmul_macs']} "
                             f"multiplications, expected {expected}")

    result = {n: dict(zip(("prompt", "token"), phases(stats[n]))) for n in names}
    print(f"{model_weights() / 1e9:.1f} billion weights, 64 cores, "
          f"{a.prompt} prompt tokens, {a.output} generated, one request")
    print(f"\n{'':<34}{'weights in DRAM':>16}{'weights in ROM':>16}")
    for phase, title in (("prompt", "Prompt"), ("token", "Each generated token, settled")):
        d, r = result["dram"][phase], result["rom"][phase]
        ed, er = energy(d, a.node), energy(r, a.node)
        print(title)
        for label, x, y in (
                ("time, ms", d["time_ns"] / 1e6, r["time_ns"] / 1e6),
                ("weights read from DRAM, GB", d["weight_dram_read_bytes"] / 1e9,
                 r["weight_dram_read_bytes"] / 1e9),
                ("other DRAM traffic, GB",
                 *((q["dram_read_bytes"] - q["weight_dram_read_bytes"]
                    + q["dram_write_bytes"]) / 1e9 for q in (d, r))),
                ("DRAM energy, mJ", ed[0] * 1e3, er[0] * 1e3),
                (f"arithmetic energy, mJ ({a.node} nm)", ed[1] * 1e3, er[1] * 1e3)):
            print(f"  {label:<32}{x:>16.3g}{y:>16.3g}")
    print("\nOne request at a time is the best case for ROM: a chip that serves many "
          "requests\ntogether reads its weights from DRAM once for all of them.\n"
          "Not included: energy of SRAM, the on-chip network and leakage, and any "
          "difference\nin clock speed between processes.")
    out = build / "simulate.json"
    out.write_text(json.dumps({"prompt_tokens": a.prompt, "output_tokens": a.output,
                               "rom_bits": a.rom_bits, "runs": stats}, indent=2))
    print(f"Raw counters: {out}")


if __name__ == "__main__":
    main()
