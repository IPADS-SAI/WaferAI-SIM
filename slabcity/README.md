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
| `cache_memory.py` | How much memory a slab needs beside its ROM, which kind, and what it costs |
| `rom_speed.py` | Whether published ROM arrays are fast enough, and how many conversations a slab then needs |
| `power_delivery.py` | Whether a slab can be supplied with the current that its ROM takes in pulses; needs scipy |
| `wiring.py` | Whether the metal has room for the data of mixed matrices, and how small their tiles must be; needs scipy |
| `gantry.py` | The gantry that carries the writer, moved by simulated motors |
| `factory.py` | 3D pictures of the slab, its writer and the factory; needs pytransform3d |
| `robots/` | Motor and cart models from armulator and robotsim |
| `test_factory.py` | Tests of the gantry and the 3D scene |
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

### Memory beside the ROM

`make cache-memory` asks how much memory a slab needs for the attention cache, the stored context of each conversation in progress.

![Speed, area and energy with memory for the attention cache](cache_memory.png)

**A chip needs one conversation for each stage of its pipeline.** The left panel uses the 64-core example with 1,024-token prompts. With one conversation, only one of the 16 stages works at a time. With 16 conversations and 80 MB of cache memory per core, the ROM chip reaches 18,060 tokens/s, 16 times as many as with one. With only its 32 MB of SRAM it falls to about 7,400. A chip that fetches weights from DRAM gets 3,590 with the same cache memory. The two DRAM lines fetch the weights again for each conversation; this is faster here than batching them.

**On a 70B slab at 28 nm, that memory can take more area than the ROM.** The model has 80 layers, so keeping all of them busy takes at least 80 conversations. The ROM covers 142 cm². With 8,192 tokens each, 80 conversations need 12 times that area in MRAM and 22 times in SRAM.

**Faster layers need less memory.** If a layer computes in short bursts and then cools, fewer conversations keep the slab at its power limit. At 16 times the average speed, 5 conversations are enough, and 8,192 tokens of MRAM cache fit in 0.8 of the ROM's area. Each user also gets answers 16 times faster. [ROM speed](#rom-speed) below looks at whether ROM can be read that fast.

| 28 nm | Mb/mm² | Read, pJ/bit | Cache energy per token at 8,192 tokens, 4x burst | Main drawback |
| --- | ---: | ---: | ---: | --- |
| SRAM | 5.5 | 0.21 | 4.5 mJ | Area; leakage, not counted |
| Gain cell | 8.3 | 0.11 | 26 mJ | Rewritten every 350 µs, which takes most of its energy |
| STT-MRAM | 9.8 | 0.9 | 19.5 mJ | Wears out |
| HBM beside the slab | – | 4.0 | 85 mJ | Energy |

Weight arithmetic takes 17 mJ on the same scale. These are ideal energies, without the overhead that the paper applies (7.4 times).

- **Wear.** With 500-token replies, MRAM rated for 10⁸ writes lasts 11 years at 1x burst, 2.9 years at 4x, and 0.7 years at 16x. At 85 °C, where 10¹⁰ writes are reported, it lasts 100 times longer. A part rated for 10⁶ would last weeks. Cooling therefore decides whether MRAM works.
- **Compute where the cache is stored.** One layer's MRAM cache is about 23 mm across at 8,192 tokens and 4x burst. Moving it that far to separate arithmetic would triple its energy.
- **Memory can be reused, ROM cannot.** If each model keeps its memory and only the ROM is retired, a 0.7 m² slab with four models updated yearly lasts 9.2 years instead of 4.8 (`make map`, 4,096 tokens, 4x burst). The 4.8 years retire an equal area of memory and supporting circuits with every version, as in the paper. The live ROM drifts away from the memory as the slab fills, but the extra energy stays small; `make map` prints it.

Sources: SRAM cell, 0.127 µm² ([VLSI 2009](https://archive.vlsisymposium.org/09web/technology/tec_abstract/11A-2.htm)), of which cells fill 70% (ITRS 2012, through [Hanlon](https://arxiv.org/abs/1210.1158)); SRAM energy, 52.5 fJ/bit at 0.45 V ([Biswas 2016](https://doi.org/10.1109/esscirc.2016.7598334)), scaled here to 0.9 V; gain cell, [HyGain 2023](https://doi.org/10.1145/3572839); MRAM density of a separate 28 nm memory chip ([TechInsights](https://techinsights.com/ja/node/33993)), energy ([Patrigeon 2019](https://doi.org/10.1109/access.2019.2906942)), and wear ([Lee 2019](https://doi.org/10.1109/iedm19573.2019.8993551), as reported by [PC Watch](https://pc.watch.impress.co.jp/docs/news/event/1225313.html); [Chih 2020](https://doi.org/10.1109/isscc19947.2020.9062955) for 10⁶); wires ([Gudaparthi 2019](https://doi.org/10.1145/3352460.3358316), taking the chip length as 20 mm). Most were read as abstracts or reports, not full papers, so check them before citing.

### ROM speed

`make rom-speed` replaces the free choice of burst above with the speed of published arrays.

![Speed of published ROM arrays, and the area of cache memory that follows](rom_speed.png)

**Published designs are fast enough.** In these arrays the ROM also multiplies, and many weights share one multiplier. What matters is the time to use every weight once:

| Array | Process | Mb/mm² | Time | Evidence |
| --- | --- | ---: | ---: | --- |
| [FSDB](https://past.date-conference.com/proceedings-archive/2026/DATA/145.pdf) | 28 nm | 40.2 | 1.7 µs | Simulated from its layout, not built |
| DSC-ROM | 28 nm | 27.9 | 4.4 µs | As cited in the FSDB paper |
| [DCiROM](https://www.aspdac.com/aspdac2025/archive/pdf/1D-4.pdf) | 65 nm | 0.49 | 0.06 µs | Measured chip |

Cooling needs each matrix only every 23 µs at 1x burst, or 1.4 µs at 16x. The densities include the multipliers, so the extra arithmetic needs no further area. Both 28 nm arrays are denser than the 19.7 Mb/mm² that the paper assumes. Taalas says that its HC1 chip (6 nm) gives each user about 17,000 tokens/s, which is 1.8 µs for a whole layer.

**A 70B slab then needs a few conversations, not 80.** Estimates for 28 nm and 10 W/cm²:

| | FSDB | DSC-ROM |
| --- | ---: | ---: |
| ROM area | 70 cm² | 100 cm² |
| Tokens/s that cooling allows | 5,400 | 7,800 |
| Conversations needed | 3.3 | 11 |
| Tokens/s for each | 1,600 | 700 |
| MRAM for 8,192 tokens each | 73 cm² | 245 cm² |
| MRAM for 32,768 tokens each | 292 cm² | 980 cm² |

Denser ROM gives less area to cool, so the slab makes fewer tokens in total.

- **Energy matters most.** The table uses the paper's 1.84 pJ per weight for everything a token needs. At 4.35 pJ (HC1 scaled to 28 nm), FSDB needs 1.6 conversations for 2,300 tokens/s. At 0.25 pJ (arithmetic alone), it needs 22 for 40,000 tokens/s.
- **Power comes in pulses.** If all that energy is spent inside the layer that is computing, it takes about 1,100 W/cm² for 1.7 µs. Thick silicon warms by only 1 K, but supplying the current needs care; see [Power delivery](#power-delivery). The FSDB array alone takes 13 W/cm².
- **Four steps per layer.** Matrices that can run at the same time do. Fewer steps would need fewer conversations.
- **Cache reads.** MRAM is taken to read a whole array in 3.1 µs, from a 1 Mb, 22 nm macro with 42.6 GB/s ([ISSCC 2020](https://ieeexplore.ieee.org/document/9063072/)). The cache of each conversation is spread over all arrays of its layer. SRAM is assumed to take 1 µs.
- **Wear.** With fewer conversations, each one writes more often: MRAM lasts 1 year at 10⁸ writes and 97 years at 10¹⁰.
- **The array in the paper.** BitROM reads one row at a time. By its published layout, using all weights takes about 65,536 cycles, so it would need a 1 GHz clock to reach the cooling limit at 65 nm. That clock is not given in its paper.

`Chip(rom_read_ns=...)` puts such an array into `chip.py`. With FSDB, the 64-core example makes 2,600 tokens/s for one conversation and 42,000 for 16, without a cooling limit.

### Power delivery

`make power-delivery` asks whether the slab can be supplied with these pulses.

![Largest current in a region, and the capacitance that limits the voltage dip](power_delivery.png)

**If each matrix is a block of its own, no.** At 0.9 V an FSDB array takes up to 12 A/mm² while it computes, 110 times the average. Chips today take about 1 A/mm², and vertical supply has been designed for 2. Capacitors cannot carry a pulse either: the array uses 20.6 µC/mm², and a trench capacitor gives 0.015 µC/mm² before the voltage falls by 5%.

**Mixing matrices solves it.** Cut every matrix into tiles and mix the tiles of matrices that follow each other in the model. If a region holds as many matrices as lie between two conversations, exactly one is at work there at a time, and the region draws little more than the average:

| | FSDB, unmixed | FSDB, 106 mixed | DSC-ROM, unmixed | DSC-ROM, 29 mixed |
| --- | ---: | ---: | ---: | ---: |
| Largest current, A/mm² | 12 | 0.12 | 3.2 | 0.11 |
| Farthest distance between supply pads | 0.7 mm | 7.4 mm | 1.4 mm | 7.5 mm |
| Regulator bandwidth with trench capacitors | 96 MHz | 0.9 MHz | 26 MHz | 0.9 MHz |
| Regulator bandwidth with flat capacitors | 1,900 MHz | 18 MHz | 500 MHz | 17 MHz |
| Energy to carry values further | 0.1% | 1.5% | 0.2% | 0.9% |

- **Much less mixing is enough for the current.** With 16 matrices per region, FSDB stays below 1 A/mm².
- **Conversations should be evenly spaced.** At random places, FSDB with 106 mixed typically reaches 0.23 A/mm², and 0.35 in the worst of 200 draws. For DSC-ROM with 29 mixed it is 0.34 and 0.67.
- **Starting gently helps.** If an array starts up over 5% of its read (84 ns), unmixed FSDB needs 32 MHz with trench capacitors instead of 96.
- **The size of the pulse is uncertain.** It assumes that all energy of a token is spent in the arrays. By energy per weight it ranges from 1.6 A/mm² (arithmetic alone) to 29 (HC1 scaled to 28 nm). Mixing divides each by the same number.
- **Assumptions.** 5% of the voltage may be lost in the metal and another 5% in a dip; supply and return share a 3 µm copper layer; pads are a tenth as wide as their distance; regulators are ideal; all matrices are equally large. Attention, the loss in the regulators, and the wiring space that mixing takes are not modeled here. The energy to carry values is 11% of the arithmetic alone.
- **The mixed columns hold only for small tiles.** They take the current as even within a region. Each tile still draws the full pulse, so with tiles as large as a whole FSDB macro, pads must be 1.1 mm apart and regulators reach 26 MHz with trench capacitors, however many matrices are mixed. See [Wiring](#wiring).

Sources: current of today's chips ([arXiv 2309.10141](https://arxiv.org/abs/2309.10141)); 2 A/mm² at more than 80% efficiency ([arXiv 2606.28837](https://arxiv.org/abs/2606.28837)); flat capacitor, 3.5 µF over 200 mm² ([WikiChip](https://fuse.wikichip.org/?p=3144)); trench capacitor, up to 340 nF/mm² (TSMC, IEDM 2019, [abstract](https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi...........f498cd00ce238d270fb2ab2ae01e14f0)); on-chip regulators with up to 80 MHz bandwidth ([Burton 2014](https://xdevs.com/doc/_Metrology/burton2014.pdf)). Read as abstracts or excerpts.

### Wiring

`make wiring` asks whether the metal layers have room for the data of mixed matrices, and how small the tiles must be.

![Metal used by data, and the distance of supply pads that small tiles allow](wiring.png)

**There is room.** A region is a grid of cells, each with one tile of every matrix in it. Inputs run down the columns and sums along the rows, each tile adding its part. Only one matrix is at work at a time, so all can share the same wires. With 16 or more matrices mixed, these take 1 to 3% of the usable tracks of one metal layer. More mixing makes this easier, because the same wires lie in a larger region. If every matrix had wires of its own, one layer would be full at about 64 matrices. The wires add less than 1% to the energy of a token.

**Tile size is the real limit.** FSDB, 12 A/mm² in a tile:

| Matrices mixed | Tile | Farthest pads | Regulators, trench capacitors | Regulators, flat capacitors | Area of adders and registers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.97 mm (whole macro) | 1.1 mm | 26 MHz | 500 MHz | 0.5% |
| 16 | 0.24 mm | 3.7 mm | 3.3 MHz | 64 MHz | 2% |
| 106 | 0.97 mm (whole macro) | 1.1 mm | 26 MHz | 500 MHz | 0.5% |
| 106 | 0.24 mm | 9.4 mm | 0.5 MHz | 10 MHz | 2% |
| 106 | 0.08 mm (one slice) | 9.8 mm | 0.5 MHz | 9 MHz | 6% |

With whole macros, mixing more matrices changes nothing. At a quarter of the width, nearly all of the benefit is there, and smaller tiles mostly add area. DSC-ROM has weaker pulses: with 29 mixed, tiles of 0.58 mm allow pads every 8.9 mm.

- **Cutting a macro may cost density.** An FSDB macro has 144 slices, so a tile of 0.24 mm would hold 9. Peripheral circuits and buffers take 27% of the macro. What they cost when divided is not known.
- **Time.** Inputs, and again sums, are given 10% of a read. If neither can overlap with the read, FSDB needs 3.8 conversations instead of 3.3, and 16% more cache memory. Crossing a region takes less than 60 ns.
- **Shape.** Matrices are taken as square. The longest side in a 70B model is about 1.8 times as long, which needs up to 1.8 times the wires.
- **Assumptions.** Wires at twice the closest pitch (0.18 µm), half of the tracks usable, 1.25 Gb/s for each, 24-bit sums, 10 µm² for the adder and register of each wire at a tile, and as much memory as ROM between the tiles. Repeaters, blocked tracks, and attention are not modeled.

Sources: 90 nm closest pitch ([WikiChip](https://en.wikichip.org/wiki/28_nm)); wire delay, 155 ps/mm ([Hanlon 2012](https://arxiv.org/abs/1210.1158)); macro layout ([FSDB](https://past.date-conference.com/proceedings-archive/2026/DATA/145.pdf)).

### Python and C++

`chip.py` is the place to try ideas. `Chip` holds the hardware and `Rules` the behavior:

```python
import chip
from dataclasses import replace

w = chip.workload(prompt=1024, output=20, batch=4)
r = chip.run(w, replace(chip.Chip(weights_in_rom=True), sram_bytes=64 << 20))
r.passes[-1].time_ns      # the last token; r.records has every operation

r = chip.run(w, chip.Chip(weights_in_rom=True, cache_bytes=80 << 20), flights=16)
```

`flights` is the number of batches in the pipeline at once. The C++ simulator has not been used to check it.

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

## Gantry and factory

```bash
make gantry      # simulates the gantry: build/gantry.png
make factory     # 3D pictures and a time-lapse, about a minute
```

![Time-lapse: the gantry writes a district while an arm adds a tile](factory.gif)

`make factory` downloads [pytransform3d](https://github.com/dfki-ric/pytransform3d) from PyPI into `build/venv`, because Ubuntu and Debian have no package of it. It is not part of `make`, which needs no network after `make deps`. The other pictures are [factory.png](factory.png), [writer.png](writer.png), and [layers.png](layers.png).

![Path of the gantry, and the work of its motors](gantry.png)

**How it moves.** Each axis has a DC motor behind an H-bridge (`robots/motor.py`, from armulator). A controller sets the inputs of the bridge 1,000 times per second. The bridge has a motor at each end.

- **The gantry steps and the writer scans.** At one wafer per hour, a field 26 mm wide is written at 0.76 mm/s. The slowest useful drive of these motors gives 26 mm/s. So the gantry stops at each field with its motors braked, and a fine stage inside the writer does the scanning.
- **Moving takes little time.** The ROM of a 70B model covers 142 cm², or 24 fields. Writing takes 12.1 minutes and moving 1.4. Deposition, etching, and polishing are not included and would take longer.
- **The stop is coarse.** In the simulation the gantry stops within 15 µm of its goal, about 500 times the size of a 28 nm feature. The fine stage has to find marks on the tile and correct the rest. Friction, vibration, and heat are not modeled, so a real gantry would be worse.
- **The two ends must watch each other.** If the motors of the bridge differ by 4%, one end gets 67 mm ahead on a long move, which would jam it. If the end that is ahead slows down, the difference stays at 0.5 mm.

**How it is drawn.** pytransform3d holds the chain of frames from the hall to the writer, and from the floor to the hand of the arm. The districts come from `slab_map.py`: 24 models in three versions, and ten databases, on a slab that has grown to 91 tiles (4.0 m²). The cart uses `robots/drive.py`, from robotsim. All sizes are assumptions.

## Data

`data/cities15000.csv.gz` comes from [GeoNames](https://www.geonames.org) (CC BY 4.0) through the `geonamescache` Python package, version 3.0.2.

## Code origins

The scripts in this folder are original, except for the two in `robots/`: `motor.py` from [armulator](https://github.com/crustos/armulator) (MIT) and `drive.py` from [robotsim](https://github.com/crustos/robotsim) (Apache 2.0). Both are unchanged copies, with their licenses beside them. The imaging in `topography.py` follows Abbe's method from textbooks. Two related projects suggested what to model, but no code was taken from them: [PALM](https://github.com/fangjh21/PALM), which has no license, and [LithographySimulator](https://github.com/quarterwave0/LithographySimulator), which is LGPL-2.1.
