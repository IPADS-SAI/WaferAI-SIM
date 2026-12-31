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
| `simulate.py` | Runs WaferAI-SIM with weights in DRAM and in ROM, and compares time, traffic, and energy |
| `test_slab.py` | Tests against known answers |
| `check_paper.py` | Fails if a checked number in `slab_city.tex` differs from the model |

After changing an input in `slabmodel.py`, run `make check` to list the statements in the paper that need updating.

Run any script with `--help` for its options. Defect scans and surface heights are random draws with assumed settings, not measurements. The settings are named constants or options, ready to be replaced by real scans.

## Simulator

```bash
make deps-sim   # installs apt packages (asks for sudo)
make sim        # builds WaferAI-SIM, about 4 minutes on 2 cores
make compare    # weights in DRAM against weights in ROM, about a minute
```

CMake 3.24 or later is required, so use Ubuntu 24.04 or Debian 12 or later. Only Ubuntu 24.04 has been tested. `make sim-test` runs the simulator's own 4B example with its default settings.

`make compare` runs the same model, prompt, and chip twice. Only the place of the weights changes:

| 2.9 billion weights, 64 cores, 1,024 prompt tokens | Weights in DRAM | Weights in ROM |
| --- | ---: | ---: |
| Prompt, time | 197 ms | 194 ms |
| Prompt, DRAM energy | 169 mJ | 0 |
| Each generated token, time | 3.16 ms | 0.87 ms |
| Each generated token, DRAM energy | 69 mJ | 0 |
| Each generated token, arithmetic energy at 28 nm | 0.73 mJ | 0.73 mJ |

How to read this:

- One request at a time is the best case for ROM. A chip that serves many requests together reads its weights once for all of them. The prompt rows show the effect: 1,024 tokens share one read, and ROM saves almost no time.
- The energy of SRAM, the on-chip network, and leakage is not counted, so these are not totals. The paper's estimates add an overhead for them.
- Both runs use the same clock and the same multipliers. A slab printed at 28 nm would run slower than a chip on a newer process.
- The rate for generated tokens is the median of the second half. With weights in DRAM the first few are much slower, because the simulator writes leftovers of the prompt back to DRAM.
- ROM is assumed to deliver 16,384 bits per cycle to each core, enough to keep its vector unit busy. Change this with `python3 simulate.py --rom-bits N`.

### Changes to WaferAI-SIM

New settings are off by default, and the 4B example then gives the same simulated time as before.

| Setting | File | Effect |
| --- | --- | --- |
| `memory.weights_in_rom` | simulation config | Weights are read in place and never use DRAM or SRAM |
| `memory.rom_bitwidth` | hardware config | ROM bits per cycle per core; 0 means no limit |
| `noc.one_token_decode` | simulation config | While generating, cores exchange data for one token. By default they resend data for the whole prompt |
| `--stats-file FILE` | command line | Writes time, DRAM and ROM traffic, and multiplications as JSON |
| `--seed N` | command line | Repeats a run exactly |

Some variables in the message code had no starting value and now have one. The original program occasionally hangs at startup. This may have been the cause, but that is not proven, so `simulate.py` restarts a run that stops making progress.

## Data

`data/cities15000.csv.gz` comes from [GeoNames](https://www.geonames.org) (CC BY 4.0) through the `geonamescache` Python package, version 3.0.2.

## Code origins

The scripts in this folder are original. The imaging in `topography.py` follows Abbe's method from textbooks. Two related projects suggested what to model, but no code was taken from them: [PALM](https://github.com/fangjh21/PALM), which has no license, and [LithographySimulator](https://github.com/quarterwave0/LithographySimulator), which is LGPL-2.1.
