## Slab City: A Topography-Aware, Monolithic Substrate for Weight-Stationary AI and Immutable Data

- https://doi.org/10.21203/rs.3.rs-12243725/v1
- https://ai.vixra.org/abs/2612.0075


## Build

Runs directly on Ubuntu or Debian. No Docker.

```bash
cd slabcity
make deps    # installs apt packages (asks for sudo)
make         # runs the scripts and tests, checks the paper's numbers, builds build/slab_city.pdf
```

| File | Purpose |
| --- | --- |
| `slabmodel.py` | Inputs and formulas for energy, area, printing, and containment |
| `estimates.py` | Prints the paper's estimates (Tables 1 to 3 and others) |
| `latency.py` | Computes round-trip times for 1 to 16 sites (Table 4); needs numpy |
| `slab_map.py` | Grid of districts: places models around defects, reprints them until the slab is full, measures fragmentation |
| `defect_harvest.py` | Turns a defect scan into dead cells, routes around them, and an entropy budget |
| `energy_model.py` | Energy per token including printing, by model lifetime, load, and GPU batch size |
| `topography.py` | Images a pattern out of focus to see whether a writer can cope with an uneven slab |
| `chip.py` | A many-core chip in Python: cores, SRAM, DRAM, ROM, and messages; runs WaferAI-SIM's workload files |
| `engine.py` | Loads the C++ simulator with `ctypes` |
| `simulate.py` | Compares weights in DRAM and in ROM: time, traffic, and energy |
| `test_chip.py` | Tests of `chip.py`, and of the C++ engine where it has been built |
| `test_slab.py` | Tests against known answers |
| `check_paper.py` | Fails if a checked number in `slab_city.tex` differs from the model |

After changing an input in `slabmodel.py`, run `make check` to list the statements in the paper that need updating.

Run any script with `--help` for its options. Defect scans and surface heights are random draws with assumed settings, not measurements. The settings are named constants or options, ready to be replaced by real scans.

## Chip simulation

```bash
make compare          # Python model only: a table, and build/simulate.png
make deps-sim         # installs apt packages for the C++ simulator (asks for sudo)
make engine           # builds /tmp/engine.so, about 5 minutes on 2 cores
make compare-engine   # the same, and checks the Python model against the C++ simulator
```

Set `ENGINE` to use another path than `/tmp/engine.so`. CMake 3.24 or later is required, so use Ubuntu 24.04 or Debian 12 or later. Only Ubuntu 24.04 has been tested.

### Results

![Time and DRAM energy with weights in DRAM and in ROM](simulate.png)

One request, 2.9 billion 8-bit weights, 64 cores, 1,024 prompt tokens, DRAM at 3.35 TB/s (as much as an H100 GPU has) divided over the cores:

| | Weights in DRAM | Weights in ROM |
| --- | ---: | ---: |
| Prompt, time | 194 ms | 194 ms |
| Prompt, DRAM energy | 93 mJ | 0 |
| Each generated token, time | 5.7 ms | 0.89 ms |
| Each generated token, DRAM energy | 34 mJ | 0 |
| Each generated token, weight arithmetic at 28 nm | 0.73 mJ | 0.73 mJ |

How to read this:

- Compare the columns with each other, not with a real GPU. For one request, only one of the 16 groups of cores works at a time, with its own share of the DRAM.
- The gap depends on DRAM speed. The configuration that comes with WaferAI-SIM has 33.6 TB/s, ten times an H100. There, ROM makes a token only 1.2 times faster.
- The gap also depends on how many requests are served together. Each request keeps 4.2 MB of attention cache on every core, so 8 requests fill its 32 MB of SRAM. Beyond that, both designs wait for the cache to come from DRAM. This model stores keys and values for every head; sharing them between heads, as many newer models do, would make the cache smaller.
- The energy of attention, SRAM, the on-chip network, and leakage is not counted, so these are not totals.
- Both designs have the same clock and multipliers. A slab printed at 28 nm would run slower than a chip on a newer process.
- A generated token's figures are the median of the later half, after the first few have settled.
- ROM is assumed to deliver 16,384 bits per cycle to each core, enough to keep its vector unit busy (`ROM_BITS` in `simulate.py`).

An earlier version of this page gave 3.16 ms per token with weights in DRAM. That was too slow: it included a fault in the C++ simulator, the first one listed below.

### Python and C++

`chip.py` is the place to try ideas. `Chip` holds the hardware and `Rules` the behavior:

```python
import chip
from dataclasses import replace

w = chip.workload(prompt=1024, output=20, batch=4)
r = chip.run(w, replace(chip.Chip(weights_in_rom=True), sram_bytes=64 << 20))
r.passes[-1].time_ns      # the last token; r.records has every operation
```

`engine.py` runs the C++ simulator, which also models congestion between cores. Python can set the time of each computation, while C++ keeps track of the cores, memory, and network:

```python
import engine

r = engine.simulate(workload, hardware, simulation, cost=lambda op: 2 * op.default_ns)
r.time_ns, r.stats, r.trace     # the trace is a numpy record array
```

SystemC keeps its state in global variables, so a process can run one simulation. `engine.simulate()` therefore forks a copy of the Python process for each, and several can run at once with `engine.start()`. To step through a simulation or use a debugger, create an `engine.Engine` and call `run(ns)`.

On the workload above, the C++ simulator takes about 10 seconds with a full trace, and `chip.py` about 2.

### What the C++ simulator does differently

`chip.ENGINE` selects its rules, to compare the two. The default, `chip.BETTER`, corrects these:

- **Write-back time.** With simple DRAM timing switched on, the last piece of each write-back still uses the detailed DDR4 model, about 10 µs each time. `beha_dram_tail` corrects this in C++.
- **Lost prompt.** The prompt's attention cache is stored under one request number and looked up under another, so generated tokens attend only to each other. Not corrected in C++.
- **Loading and computing.** A core waits for its weights to arrive from DRAM before it starts to compute.
- **SRAM.** Whole blocks are thrown out, often just before they are needed, and dead data is written back.

### Changes to WaferAI-SIM

New settings are off by default, and the 4B example then gives the same simulated time as before, to the picosecond.

| Setting | File | Effect |
| --- | --- | --- |
| `memory.weights_in_rom` | simulation config | Weights are read in place and never use DRAM or SRAM |
| `memory.rom_bitwidth` | hardware config | ROM bits per cycle per core; 0 means no limit |
| `memory.beha_dram_tail` | simulation config | Simple DRAM timing for all of a write-back |
| `noc.one_token_decode` | simulation config | While generating, cores exchange data for one token. By default they resend data for the whole prompt |
| `--stats-file FILE` | command line | Writes time, DRAM and ROM traffic, and multiplications as JSON |
| `--seed N` | command line | Repeats a run exactly |

The library (`llm/engine/`) writes no files and reports errors to its caller. It also leaves out a clock that nothing was connected to. Messages between routers are packed with machine words instead of bit ranges, which gives the same bits in much less time.

Some variables in the message code had no starting value and now have one. The original program occasionally hangs at startup. This may have been the cause, but that is not proven.

`make sim` and `make sim-test` build and run the original command-line program.

## Data

`data/cities15000.csv.gz` comes from [GeoNames](https://www.geonames.org) (CC BY 4.0) through the `geonamescache` Python package, version 3.0.2.

## Code origins

The scripts in this folder are original. The imaging in `topography.py` follows Abbe's method from textbooks. Two related projects suggested what to model, but no code was taken from them: [PALM](https://github.com/fangjh21/PALM), which has no license, and [LithographySimulator](https://github.com/quarterwave0/LithographySimulator), which is LGPL-2.1.
