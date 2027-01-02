# Slab City: builds the paper and runs its scripts on Ubuntu or Debian. No Docker.
#
#   make deps      install what the paper and scripts need (apt, uses sudo)
#   make           run the scripts, check the paper's numbers, build the PDF
#   make help      list every target

PYTHON ?= python3
SUDO   ?= $(shell [ "$$(id -u)" = 0 ] || echo sudo)
JOBS   ?= $(shell nproc)
B      := build
ENGINE ?= /tmp/engine.so
export ENGINE
ROOT   := $(abspath ..)

APT_PAPER := python3 python3-numpy python3-matplotlib python3-scipy python3-venv latexmk lmodern texlive-latex-base \
             texlive-latex-recommended texlive-latex-extra texlive-pictures \
             texlive-fonts-recommended
APT_SIM   := g++ cmake libsystemc-dev libsfml-dev libcairo2-dev libsqlite3-dev

.PHONY: all help deps deps-sim paper run estimates latency map defects energy \
        topography check test sim sim-test engine compare \
        compare-engine cache-memory rom-speed \
        power-delivery wiring gantry factory clean
.DELETE_ON_ERROR:

all: run test check paper

help:
	@echo "make            run everything below except the simulator"
	@echo "make deps       install packages for the paper and scripts"
	@echo "make paper      build $(B)/slab_city.pdf"
	@echo "make run        run every script: estimates, latency, map, defects,"
	@echo "                energy, topography, compare, cache-memory,"
	@echo "                rom-speed, power-delivery, wiring, gantry (each is also a target)"
	@echo "make factory    draw the slab, its writer and the factory in 3D"
	@echo "                (downloads pytransform3d from PyPI the first time)"
	@echo "make test       run the tests"
	@echo "make check      compare the paper's numbers with the model"
	@echo "make deps-sim   install packages for the WaferAI-SIM simulator"
	@echo "make compare    weights in DRAM against weights in ROM, in the Python model"
	@echo "make engine     build the C++ simulator as a library for Python, $(ENGINE)"
	@echo "make compare-engine"
	@echo "                the same, and check the Python model against the C++ simulator"
	@echo "make sim        build the original command-line program, $(B)/sim/npusim"
	@echo "make sim-test   run its 4B example (about 90 seconds)"
	@echo "make clean      delete $(B)/"

deps:
	$(SUDO) apt-get update
	$(SUDO) apt-get install -y --no-install-recommends $(APT_PAPER)

deps-sim:
	$(SUDO) apt-get update
	$(SUDO) apt-get install -y --no-install-recommends $(APT_SIM)

# Git ignores everything in here, this file included.
$(B):
	mkdir -p $@
	echo '*' > $@/.gitignore

# --- paper ----------------------------------------------------------------------
paper: $(B)/slab_city.pdf

$(B)/slab_city.pdf: slab_city.tex | $(B)
	latexmk -pdf -no-shell-escape -interaction=nonstopmode -halt-on-error \
	        -outdir=$(B) slab_city.tex > $(B)/latexmk.out 2>&1 \
	  || { tail -40 $(B)/latexmk.out; exit 1; }
	@echo "built $@"

# --- scripts --------------------------------------------------------------------
run: estimates latency map defects energy topography compare cache-memory rom-speed \
     power-delivery wiring gantry

estimates:
	$(PYTHON) estimates.py

latency: $(B)/latency.json
	@cat $(B)/latency.txt

# Takes about half a minute, so it reruns only when its inputs change.
$(B)/latency.json: latency.py data/cities15000.csv.gz | $(B)
	$(PYTHON) latency.py $@ > $(B)/latency.txt

# Slab maps and print histories: build/slab_*.png, build/history_*.csv
map: | $(B)
	$(PYTHON) slab_map.py

defects:
	$(PYTHON) defect_harvest.py

# Full sweep: build/energy_sweep.csv
energy: | $(B)
	$(PYTHON) energy_model.py

topography:
	$(PYTHON) topography.py

test:
	$(PYTHON) -m unittest

check: $(B)/latency.json
	$(PYTHON) check_paper.py slab_city.tex $(B)/latency.json

# --- simulator, built from Ubuntu or Debian packages ------------------------------
# The top-level CMakeLists.txt expects SYSTEMC_HOME, and DRAMSys normally downloads
# SQLite. Both are pointed at the installed packages through links in build/shim.
SHIM := $(abspath $(B))/shim

$(SHIM)/ready: Makefile | $(B)
	@[ -e /usr/include/systemc.h ] && [ -e /usr/include/sqlite3.h ] \
	  || { echo "Simulator packages are missing: run 'make deps-sim'"; exit 1; }
	rm -rf $(SHIM)
	mkdir -p $(SHIM)/include $(SHIM)/lib-linux64 $(SHIM)/sqlite3
	ln -s $(wildcard /usr/include/systemc* /usr/include/sysc /usr/include/tlm*) $(SHIM)/include/
	ln -s /usr/lib/$$(g++ -print-multiarch)/libsystemc.so $(SHIM)/lib-linux64/
	ln -s /usr/include/sqlite3.h /usr/include/sqlite3ext.h $(SHIM)/sqlite3/
	echo 'typedef int uses_system_sqlite3;' > $(SHIM)/sqlite3/sqlite3.c
	touch $@

CONFIGURE = SYSTEMC_HOME=$(SHIM) cmake -S $(ROOT) -B $(B)/sim -DCMAKE_BUILD_TYPE=Release \
	    -DFETCHCONTENT_SOURCE_DIR_SQLITE3=$(SHIM)/sqlite3 \
	    -DCMAKE_CXX_STANDARD_LIBRARIES=-lsqlite3

# Copied under a temporary name and then moved, so that a running Python keeps the
# library it has loaded.
engine: $(SHIM)/ready
	$(CONFIGURE)
	cmake --build $(B)/sim --target engine -- -j$(JOBS)
	cp $(B)/sim/libengine.so $(ENGINE).new
	mv $(ENGINE).new $(ENGINE)

sim: $(SHIM)/ready
	$(CONFIGURE)
	cmake --build $(B)/sim --target npusim -- -j$(JOBS)

# The simulator opens ../DRAMSys and ../font, so it runs one level inside build/.
sim-test: sim
	mkdir -p $(B)/sim-run
	ln -sfn $(ROOT)/DRAMSys $(B)/DRAMSys
	ln -sfn $(ROOT)/font $(B)/font
	ln -sfn $(ROOT)/llm $(B)/llm
	cd $(B)/sim-run && ../sim/npusim \
	    --workload-config ../llm/test/workload_config/paper/fig8/4B.json \
	    --simulation-config ../llm/test/simulation_config/default_spec.json \
	    --hardware-config ../llm/test/hardware_config/default/8x8.json \
	    --mapping-config ../llm/test/mapping_config/default_mapping.spec > run.log 2>&1
	@grep -a -q "All requests finished" $(B)/sim-run/run.log \
	  && echo "simulation finished; log in $(B)/sim-run/run.log" \
	  || { tail -20 $(B)/sim-run/run.log; exit 1; }

compare: | $(B)
	$(PYTHON) simulate.py

cache-memory: | $(B)
	$(PYTHON) cache_memory.py

rom-speed: | $(B)
	$(PYTHON) rom_speed.py

power-delivery: | $(B)
	$(PYTHON) power_delivery.py

wiring: | $(B)
	$(PYTHON) wiring.py

gantry: | $(B)
	$(PYTHON) gantry.py

# Ubuntu and Debian have no package of pytransform3d, so it gets its own environment.
$(B)/venv/ready: | $(B)
	$(PYTHON) -m venv --system-site-packages $(B)/venv
	$(B)/venv/bin/python -m pip install --quiet pytransform3d==4.0.0
	touch $@

factory: $(B)/venv/ready
	$(B)/venv/bin/python -m unittest test_factory
	$(B)/venv/bin/python factory.py

compare-engine: engine
	$(PYTHON) simulate.py --engine

clean:
	rm -rf $(B) __pycache__
