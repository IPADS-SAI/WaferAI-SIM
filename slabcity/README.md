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
| `test_slab.py` | Tests against known answers |
| `check_paper.py` | Fails if a checked number in `slab_city.tex` differs from the model |

After changing an input in `slabmodel.py`, run `make check` to list the statements in the paper that need updating.

Run any script with `--help` for its options. Defect scans and surface heights are random draws with assumed settings, not measurements. The settings are named constants or options, ready to be replaced by real scans.

## Simulator

`make deps-sim`, then `make sim`, builds WaferAI-SIM from distribution packages. `make sim-test` runs one short simulation. CMake 3.24 or later is required, so use Ubuntu 24.04 or Debian 12 or later. Only Ubuntu 24.04 has been tested.

## Data

`data/cities15000.csv.gz` comes from [GeoNames](https://www.geonames.org) (CC BY 4.0) through the `geonamescache` Python package, version 3.0.2.

## Code origins

The scripts in this folder are original. The imaging in `topography.py` follows Abbe's method from textbooks. Two related projects suggested what to model, but no code was taken from them: [PALM](https://github.com/fangjh21/PALM), which has no license, and [LithographySimulator](https://github.com/quarterwave0/LithographySimulator), which is LGPL-2.1.
