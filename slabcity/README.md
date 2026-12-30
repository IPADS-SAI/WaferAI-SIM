## Slab City: A Topography-Aware, Monolithic Substrate for Weight-Stationary AI and Immutable Data

- https://doi.org/10.21203/rs.3.rs-12243725/v1
- https://ai.vixra.org/abs/2612.0075


## Build

Runs directly on Ubuntu or Debian. No Docker.

```bash
cd slabcity
make deps    # installs apt packages (asks for sudo)
make         # runs the scripts, checks the paper's numbers, builds build/slab_city.pdf
```

| File | Purpose |
| --- | --- |
| `slabmodel.py` | Inputs and formulas for energy, area, printing, and containment |
| `estimates.py` | Prints the paper's estimates (Tables 1 to 3 and others) |
| `latency.py` | Computes round-trip times for 1 to 16 sites (Table 4); needs numpy |
| `check_paper.py` | Fails if a checked number in `slab_city.tex` differs from the model |

After changing an input in `slabmodel.py`, run `make check` to list the statements in the paper that need updating.

## Simulator

`make deps-sim`, then `make sim`, builds WaferAI-SIM from distribution packages. `make sim-test` runs one short simulation. CMake 3.24 or later is required, so use Ubuntu 24.04 or Debian 12 or later. Only Ubuntu 24.04 has been tested.

## Data

`data/cities15000.csv.gz` comes from [GeoNames](https://www.geonames.org) (CC BY 4.0) through the `geonamescache` Python package, version 3.0.2.
