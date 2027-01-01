<div align="center">
<picture>
<img alt="WaferAI-SIM" src="doc/images/logo.png" width=50%>
</picture>
</div>

<h3 align="center">
🚀 WaferAI-SIM: A Lightweight and Multi-Level Simulation Framework for Multi-Core NPUs
</h3>

<p align="center">
| <a href="https://npu-sim.readthedocs.io/zh-cn/latest/"><b>📖 Documentation</b></a> | <a href="https://github.com/user-attachments/assets/d94b7e84-baa7-4c73-a5d7-03b88ec4670e"><b>🎬 Demo Video</b></a> |
</p>

<p align="center">
| <a href="https://arxiv.org/abs/2510.05632"><b>WaferAI-SIM Paper</b></a> |
</p> 

<p align="center">
<strong>English</strong> | <a href="README_CN.md">中文</a>
</p>

---

## 🏙️ Slab City

**This fork adds [Slab City](slabcity/)**: a study of a stationary slab of silicon that keeps growing, with AI model weights printed into read-only memory (ROM) beside the multipliers. The weights never move, so the energy normally spent fetching them from memory is saved.

Paper: *Slab City: A Topography-Aware, Monolithic Substrate for Weight-Stationary AI and Immutable Data* ([Research Square](https://doi.org/10.21203/rs.3.rs-12243725/v1), [ai.viXra](https://ai.vixra.org/abs/2612.0075))

Everything runs directly on Ubuntu or Debian, without Docker:

```bash
cd slabcity
make deps && make                 # models, chip simulation, tests, and the paper (PDF)
make deps-sim && make engine      # optional: the C++ simulator as a library for Python
```

The chip is modeled in Python ([chip.py](slabcity/chip.py)). WaferAI-SIM, the C++ simulator in this repository, is loaded through `ctypes` ([engine.py](slabcity/engine.py)) where its detail is needed, and to check the Python model. With the same rules, the two agree within 1% on the example below.

![Time and DRAM energy with weights in DRAM and in ROM](slabcity/simulate.png)

This is a 2.9-billion-weight model on 64 cores, with 1,024-token prompts. With one request and DRAM as fast as that of an H100 GPU, weights in ROM make each generated token 6.4 times faster and need no DRAM traffic. The advantage in time is almost gone at 32 requests: beyond 8, the attention cache no longer fits in SRAM and has to be fetched from DRAM in both designs. **A slab needs enough memory for the attention cache as well as ROM for the weights.** With that memory, the same chip serves 16 conversations at 18,000 tokens per second, five times as many as with weights in DRAM. [slabcity/README.md](slabcity/README.md) explains the assumptions.

The rest of this page describes WaferAI-SIM, the simulator by IPADS-SAI that this fork builds on.

---

## 💡 About

**WaferAI-SIM** is a lightweight, large-scale, and multi-level simulation framework designed for multi-core Neural Processing Units (NPUs). It provides powerful system-level analysis capabilities for large-scale models, such as Large Language Models (LLMs). 🛠️

* **🧩 Flexible Parallelism:** Exploration of various tensor parallelism strategies.
* **📍 Customizable Core Placement:** Support for user-defined core placement policies.
* **💾 Advanced Memory Management:** Simulation of diverse memory management methods.
* **🔄 Configurable Dataflow:** Selection between PD-disaggregation and PD-fusion.

**System Architecture:**

<div align="center">
<p align="center">
<img src="doc/images/arch.png" width="80%"/>
</p>
</div>

---

## ✨ Key Features

* **🔬 Multi-Level Simulation:** Supports both transaction-level and performance-model-based simulation.
* **🏗️ Wafer-Scale Modeling:** Enables analysis of next-generation hardware using hybrid bonding and distributed memory architectures.
* **📊 Real-time Visualization:** Features an interactive GUI for monitoring the simulation process.

## 🎬 Demo

**GUI Visualization** (LLM serving under PD-fusion mode, with TP = 4 and PP = 7):

[https://github.com/user-attachments/assets/d94b7e84-baa7-4c73-a5d7-03b88ec4670e](https://github.com/user-attachments/assets/d94b7e84-baa7-4c73-a5d7-03b88ec4670e)

---

## 🛠️ Installation

### Ubuntu or Debian, without Docker

```bash
cd slabcity
make deps-sim   # installs apt packages (asks for sudo)
make sim        # builds slabcity/build/sim/npusim
make sim-test   # runs one short simulation
make engine     # the same simulator as a library for Python, /tmp/engine.so
```

This needs CMake 3.24 or later: Ubuntu 24.04 (tested) or Debian 12 and later (not tested).

### Docker

The original project provides a Docker-based environment. 🐳

#### 1. Build Image

The building process takes approximately **3 minutes**.

```bash
docker build -t waferai-sim:latest .
```

#### 2. Run Container

Launch the interactive container:

```bash
docker run -it waferai-sim:latest
```

#### 3. Execution

After entering the container, you can find the executable file `npusim` in the current directory.

---

## 🤖 Model Support & Configuration

**WaferAI-SIM** is designed with a comprehensive automation toolchain to simplify the configuration process for large-scale model simulations. ⚡

### 📝 Supported Model Architectures

The framework natively supports various mainstream LLM architectures, enabling precise simulation of operator behavior and dataflows for:

* **LLAMA Series** (Llama-2/3, 7B to 70B)
* **GPT Series** architectures
* **Qwen Series** architectures
* **Mixture of Experts** architectures

### ⚙️ Automated Workload Configuration

A Python script is provided to enable rapid parameterized generation of workloads. The script is located at:
`${WAFERAI_SIM_ROOT}/llm/test/tool_script/workload_autogen.py`

**Usage:**
You can run the script directly and refer to the parameters defined within. The currently supported configuration parameters are as follows:

| Parameter | Description | Default Value |
| --- | --- | --- |
| `output_dir` | Output directory | `./test` |
| `output_name` | Output file name | `config.json` |
| `B` | Batch size | `1` |
| `T` | Average input length | `256` |
| `DH` | Head dimension | `128` |
| `NH` | Head number | `32` |
| `KVH` | KV head number | `8` |
| `HS` | Hidden size | `2560` |
| `L` | Model layers | `32` |
| `pp` | PP (Pipeline Parallelism) size | `32` |
| `dp` | DP (Data Parallelism) size | `1` |
| `tp` | TP (Tensor Parallelism) size | `1_1` (mn_dim_k_dim) |
| `IS` | Intermediate size | `9728` |
| `avg_output` | Average output length | `50` |
| `model` | Model architecture | `gpt` (Options: `gpt` or `qwen`) |

---

## 🚀 Quick Start

Run a simulation using the pre-defined LLM test configs, from a folder directly inside the repository such as `build/`:

```bash
./npusim \
    --workload-config ../llm/test/workload_config/paper/fig8/4B.json \
    --simulation-config ../llm/test/simulation_config/default_spec.json \
    --hardware-config ../llm/test/hardware_config/default/8x8.json \
    --mapping-config ../llm/test/mapping_config/default_mapping.spec
```

---

## 📜 Citation

If you find WaferAI-SIM useful in your research, please cite our work:

```bibtex
@misc{waferai-sim,
      title={From Principles to Practice: A Systematic Study of LLM Serving on Multi-core NPUs}, 
      author={Tianhao Zhu and Dahu Feng and Erhu Feng and Yubin Xia},
      year={2025},
      eprint={2510.05632},
      archivePrefix={arXiv},
      primaryClass={cs.AR},
      url={https://arxiv.org/abs/2510.05632}, 
}
```