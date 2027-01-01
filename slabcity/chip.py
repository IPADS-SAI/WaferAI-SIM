"""A many-core chip in plain Python.

It runs the same workload files as the C++ simulator: a list of steps for each core,
where a step receives data, computes, and sends data on. Use it to try ideas quickly;
use engine.py for the C++ simulator, which also models congestion in the network.

    import chip
    r = chip.run(chip.workload(prompt=1024, output=20), chip.Chip())
    r.passes        # one Pass for the prompt, then one for each generated token

With one batch, only one stage (group of cores) works at a time. `flights` sends more
batches through the chip one behind the other, up to one for each stage.

`Rules` selects how the chip behaves. ENGINE copies the C++ simulator, so that the two
can be compared (test_chip.py). BETTER, the default, corrects three things in it:

  - generated tokens attend to the prompt; the C++ simulator loses the prompt's
    attention cache (KV), because it stores and looks it up under different numbers;
  - data moves from DRAM while the core computes, not before it;
  - SRAM drops dead data, keeps as much of the weights and caches as fits, and streams
    the rest from DRAM; the C++ simulator throws out data just before it is needed.
"""
import importlib.util
import json
import math
import sys
import tempfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
GENERATOR = ROOT / "llm/test/tool_script/workload_autogen.py"
DMA_BANKS = 16          # SRAM banks read together
WEIGHT = "weight:"      # label prefixes of data that stays between tokens
CACHE = "kv:"


@dataclass(frozen=True)
class Rules:
    prompt_in_cache: bool = True    # generated tokens attend to the whole context
    overlap_dram: bool = True       # DRAM reads run while the core computes
    managed_sram: bool = True       # drop dead data, evict what is needed last


BETTER = Rules()
ENGINE = Rules(False, False, False)


@dataclass(frozen=True)
class Chip:
    """Defaults: llm/test/hardware_config/default/8x8.json."""
    mac_side: int = 32              # each array has mac_side x mac_side multipliers
    arrays: int = 10
    array_use: float = 0.7          # useful share of array cycles
    vector_ops: int = 128 * 32      # per cycle
    special_ops: int = 1024         # per cycle
    cycle_ns: float = 2
    sram_bytes: int = 32 << 20      # per core
    sram_bits: int = 4096           # width of one SRAM bank
    dram_bytes_per_ns: float = 15 * 400 / 8 * 0.7   # per core
    link_bytes: int = 320           # between cores, per cycle
    cache_bytes: int = 0            # memory per core for the attention cache only
    cache_bytes_per_ns: float = 4096        # its speed; the default is that of the SRAM
    weights_in_rom: bool = False
    rom_bits: int = 0               # per cycle and core; 0 keeps pace with any use
    rom_read_ns: float = 0          # if set, the ROM multiplies too, and this is its time
                                    # to use all weights of a matrix for one token
    step_ns: float = 12             # control time around each operation
    message_ns: float = 43          # request, acknowledgement and hops of a message

    def sram_ns(self, size):
        """Time to read `size` bytes: whole rows of banks, then single banks."""
        row = self.sram_bits * DMA_BANKS // 8
        return self.cycle_ns * (size // row + -(-(size % row) * 8 // self.sram_bits))

    def compute_ns(self, op):
        array = op.array_ops / (2 * self.mac_side ** 2 * self.arrays * self.array_use)
        return self.cycle_ns * math.floor(max(array, op.vector_ops / self.vector_ops,
                                              op.special_ops / self.special_ops))


@dataclass
class Op:
    """What one operation needs."""
    inputs: list                    # sizes in bytes, one for each input label
    output: int = 0
    weights: int = 0                # bytes, including biases
    array_ops: float = 0
    vector_ops: float = 0
    special_ops: float = 0
    macs: int = 0                   # multiplications by a weight
    cache_write: int = 0            # bytes added to the KV cache
    cache_read: bool = False
    scratch: int = 0                # bytes written and read back while computing


def matmul(chip, p, output):
    b, t, c, oc = p["B"], p["T"], p["C"], p["OC"]
    side = chip.mac_side
    tiles = -(-c // side) * -(-oc // side)
    array = 2 * tiles * (2 * side + max(b * t, side)) * side ** 2 * chip.array_use
    macs = b * t * c * oc
    op = Op([b * t * c], output, c * oc + oc, macs=macs)
    # one-by-one inputs suit the vector unit better than the arrays
    if 2 * macs / chip.vector_ops < chip.compute_ns(Op([], array_ops=array)) / chip.cycle_ns:
        op.vector_ops = 2 * macs
    else:
        op.array_ops = array
    return op


def operation(chip, rules, name, p, context):
    """The Op for a primitive of the workload file. `context`: tokens in the cache,
    this step's included. All data is 8 bit."""
    if name == "Matmul_f":
        return matmul(chip, p, p["B"] * p["T"] * p["OC"])
    if name == "matmul_forward_pd":     # makes query, key and value
        op = matmul(chip, p, p["B"] * p["T"] * p["OC"] // 3)
        op.cache_write = 2 * p["B"] * p["T"] * p["OC"] // 3
        if rules.prompt_in_cache:       # each core keeps its own share of the heads
            op.cache_write //= p["R"]
        return op
    if name == "Attention_f_pd":
        b, t, n = p["B"], p["T"], context if rules.prompt_in_cache else p["T"]
        pairs = b * p["NH"] * t * n
        return Op([b * t * p["C"]], b * t * p["NH"] * p["DH"],
                  array_ops=4 * b * p["C"] * t * n, vector_ops=2 * pairs,
                  special_ops=pairs, cache_read=True, scratch=pairs)
    if name == "Layernorm_f":
        rows = p["B"] * p["T"]
        return Op([rows * p["C"]], rows * p["C"], 2 * p["C"],
                  vector_ops=rows * (8 * p["C"] + 3), special_ops=rows)
    if name == "Merge_matmul":
        size = p["B"] * p["T"] * p["C"]
        return Op([size] * p["slice"], size * (p["slice"] if p["dim"] == 2 else 1),
                  array_ops=size)
    if name == "Residual_f":
        return Op([p["N"]] * 2, p["N"], vector_ops=p["N"])
    if name == "Gelu_f":
        return Op([p["N"]], p["N"], vector_ops=4 * p["N"], special_ops=p["N"])
    if name == "switch_data":
        return Op([p["IN"]], p["OUT"])
    if name == "parse_input":
        return Op([p["size"]])
    if name == "parse_output":
        return Op([0], p["size"])
    raise ValueError(f"{name} is not modeled in Python yet; use engine.py")


@dataclass
class Block:
    size: int
    absent: int = 0     # bytes that are only in DRAM
    dirty: int = 0      # bytes that DRAM does not have yet
    used: int = 0       # when it was last used

    @property
    def here(self):
        return self.size - self.absent


class Sram:
    """What is in one core's SRAM. Methods return the bytes to move, not times."""

    def __init__(self, capacity, managed):
        self.capacity, self.managed = capacity, managed
        self.blocks, self.clock = {}, 0
        self.filled = 0             # bytes in use

    def set(self, label, block):
        self.remove(label)
        self.blocks[label] = block
        self.filled += block.here

    def remove(self, label):
        if label in self.blocks:
            self.filled -= self.blocks.pop(label).here

    def touch(self, label):
        self.clock += 1
        self.blocks[label].used = self.clock

    def put(self, label, size, dirty):
        """Place a block. Returns the bytes written back to make room."""
        self.set(label, Block(size, 0, dirty))
        self.touch(label)
        return self.make_room(label)

    def grow(self, label, size):
        """Append to a block. Returns (bytes read back first, bytes written back)."""
        old = self.blocks.get(label, Block(0))
        read = 0 if self.managed else old.absent
        self.set(label, Block(old.size + size, old.absent - read, old.dirty + size))
        self.touch(label)
        return read, self.make_room(label)

    def read(self, label):
        """Use a whole block. Returns (bytes read, bytes written back)."""
        block = self.blocks[label]
        self.touch(label)
        read = block.absent
        # managed: keep what fits, stream the rest past
        kept = min(read, max(0, self.capacity - self.filled)) if self.managed else read
        block.absent -= kept
        self.filled += kept
        return read, 0 if self.managed or not read else self.make_room(label)

    def victim(self, keep):
        here = [k for k, b in self.blocks.items() if k != keep and b.here]
        if not here:
            return None
        if self.managed:
            # DRAM has the weights already, so nothing needs to be written back. Among
            # equals, the block just used is needed last, because all are used in turn.
            for prefix in (WEIGHT, CACHE):
                kept = [k for k in here if k.startswith(prefix)]
                if kept:
                    return max(kept, key=lambda k: self.blocks[k].used)
        return min(here, key=lambda k: self.blocks[k].used)

    def make_room(self, keep):
        excess = self.filled - self.capacity
        written = 0
        while excess > 0:
            label = self.victim(keep)
            if label is None:
                if not self.managed:
                    raise MemoryError(f"{keep} does not fit in SRAM")
                self.blocks[keep].absent += excess      # streamed from DRAM
                self.filled -= excess
                return written
            block = self.blocks[label]
            here = block.here
            if self.managed:        # give up bytes that DRAM already has first
                out = min(here, excess)
                write = max(0, out - (here - block.dirty))
                block.dirty -= write
            else:
                out = here
                write = 0 if label.startswith(WEIGHT) else out
            block.absent += out
            self.filled -= out
            written += write
            excess -= out
        return written

    def drop_dead(self):
        for label in [k for k in self.blocks if not k.startswith((WEIGHT, CACHE))]:
            self.remove(label)


@dataclass
class Record:
    """One operation or message on one core."""
    core: int
    token: int
    name: str
    start_ns: float
    end_ns: float
    compute_ns: float = 0
    dram_read: int = 0
    dram_write: int = 0
    weight_read: int = 0            # part of dram_read
    sent: int = 0                   # bytes to another core
    macs: int = 0


@dataclass
class Pass:
    """The prompt (token 0) or one generated token, for all requests in the chip."""
    token: int
    end_ns: float
    time_ns: float
    dram_read: int = 0
    dram_write: int = 0
    weight_read: int = 0
    sent: int = 0
    macs: int = 0


@dataclass
class Result:
    passes: list
    records: list = field(repr=False)


class Core:
    """Runs one core's part of the workload."""

    def __init__(self, sim, spec):
        self.sim, self.id, self.steps = sim, spec["id"], spec["worklist"]
        self.sram = Sram(sim.chip.sram_bytes, sim.rules.managed_sram)
        self.cache = defaultdict(int)   # label -> bytes in the separate cache memory
        self.now = 0.0
        self.layers, layer = [], 0      # layer, within this core, of each step
        for step in self.steps:
            layer += sum(p["type"] == "matmul_forward_pd" for p in step["prims"])
            self.layers.append(layer)

    def value(self, v):
        return v if isinstance(v, int) else self.sim.vars[v]

    def params(self, prim, token):
        p = {k: self.value(v) for k, v in prim.items()
             if k not in ("type", "sram_address", "dram_address")}
        if token:       # the sizes in the file are for the whole prompt
            if "T" in p:
                p["T"] = 1
            for key in ("N", "size", "IN", "OUT"):
                if key in p:
                    p[key] = -(-p[key] // self.sim.prompt)
        return p

    def program(self):
        """Generator. Yields ("recv", tag) or ("send", core, tag, bytes) to wait for the
        other side, and ends when all tokens are done."""
        for token in range(self.sim.tokens + 1):
            for flight in range(self.sim.flights):
                if self.sim.rules.managed_sram:
                    self.sram.drop_dead()
                for n, step in enumerate(self.steps):
                    yield from self.step(token, flight, n, step)

    def step(self, token, flight, n, step):
        last = token == self.sim.tokens
        for _ in range(step["recv_cnt"]):
            if token or n or self.id not in self.sim.sources:
                yield "recv", step.get("recv_tag", self.id)
        out = 0
        for prim in step["prims"]:
            out = self.compute(prim, token, flight, n)
        for cast in step["cast"]:
            loop = cast.get("loopout", "both")
            if cast["dest"] < 0:
                if last:
                    self.sim.finish(token, self.now)
            elif loop == "both" or not last:
                size = -(-out // cast.get("weight", 1))
                start = self.now
                # The last stage leaves its result for the first and goes on, or a full
                # pipeline would wait for itself.
                kind = "send"
                if loop == "false":
                    self.sim.finish(token, self.now)
                    kind = "leave"
                yield kind, cast["dest"], cast.get("tag", cast["dest"]), size
                self.sim.record(Record(self.id, token, "send", start, self.now, sent=size))

    def compute(self, prim, token, flight, n):
        """Run one operation and return the size of its output."""
        chip, rules, sram = self.sim.chip, self.sim.rules, self.sram
        name, address = prim["type"], prim["sram_address"]
        p = self.params(prim, token)
        op = operation(chip, rules, name, p, self.sim.prompt + token)
        labels = address["indata"].split()
        prefix = address["outdata"].rpartition("_")[0] or address["outdata"]
        sram_ns = rom_ns = cache_ns = 0
        read = written = weight_read = 0

        for label, size in zip(labels, op.inputs):
            label = label.lstrip("_")
            if name == "parse_input" or label not in sram.blocks:
                written += sram.put(label, size, size)
            r, w = sram.read(label)
            read, written = read + r, written + w
            sram_ns += chip.sram_ns(size)

        if op.weights and chip.weights_in_rom:
            if chip.rom_bits:
                rom_ns = chip.cycle_ns * -(-op.weights * 8 // chip.rom_bits)
        elif op.weights:
            label = WEIGHT + prefix
            if label not in sram.blocks:
                sram.set(label, Block(op.weights, op.weights))
            r, w = sram.read(label)
            weight_read, read, written = r, read + r, written + w
            sram_ns += chip.sram_ns(op.weights)

        # the C++ simulator keeps the caches of all of a core's layers in one block
        cache = CACHE + (f"{self.layers[n]}/{flight}" if rules.prompt_in_cache
                         else str(token > 0))
        if op.cache_write:
            separate = min(op.cache_write, chip.cache_bytes - sum(self.cache.values()))
            self.cache[cache] += separate
            if op.cache_write > separate:
                r, w = sram.grow(cache, op.cache_write - separate)
                read, written = read + r, written + w
        if op.cache_read:
            cache_ns = self.cache[cache] / chip.cache_bytes_per_ns
            if cache in sram.blocks:
                r, w = sram.read(cache)
                read, written = read + r, written + w
                sram_ns += chip.sram_ns(sram.blocks[cache].size)
        sram_ns += 2 * chip.sram_ns(op.scratch)

        for label in labels:
            if not label.startswith("_"):
                sram.remove(label)

        if op.macs and chip.weights_in_rom and chip.rom_read_ns:
            compute, rom_ns = chip.rom_read_ns * p["B"] * p["T"], 0
        else:
            compute = chip.compute_ns(op)
        read_ns = read / chip.dram_bytes_per_ns
        before = written / chip.dram_bytes_per_ns
        late = sram.put(address["outdata"], op.output, op.output) if op.output else 0
        after = late / chip.dram_bytes_per_ns
        if rules.overlap_dram:
            busy = max(compute, sram_ns, rom_ns, cache_ns, read_ns + before + after)
        else:
            busy = read_ns + max(compute, sram_ns + rom_ns + cache_ns + before) + after
        start, self.now = self.now, self.now + busy + chip.step_ns
        self.sim.record(Record(self.id, token, name, start, self.now, compute, read,
                               written + late, weight_read, macs=op.macs))
        return op.output


class Simulation:
    def __init__(self, workload, chip, rules, flights):
        self.chip, self.rules, self.flights = chip, rules, flights
        self.vars = workload["vars"]
        self.prompt, self.tokens = self.vars["T"], self.vars["loop"] - 1
        self.sources = {s["dest"] for s in workload["source"]}
        self.records, self.ends = [], [0.0] * (self.tokens + 1)
        self.cores = [Core(self, c) for c in workload["chips"][0]["cores"]]
        if not 1 <= flights <= self.vars["pp"]:
            raise ValueError(f"flights must be 1 to {self.vars['pp']}, one per stage")

    def record(self, r):
        self.records.append(r)

    def finish(self, token, now):
        self.ends[token] = max(self.ends[token], now)

    def run(self):
        """A message starts when both sides are ready, so no global clock is needed:
        run each core until it has to wait for another."""
        programs = {c.id: c.program() for c in self.cores}
        senders = defaultdict(deque)    # (receiver, tag) -> (core or None, bytes, time)
        receivers = {}                  # (receiver, tag) -> waiting core
        ready, by_id, active = deque(self.cores), {c.id: c for c in self.cores}, set(programs)
        while ready:
            core = ready.popleft()
            request = next(programs[core.id], None)
            if request is None:
                active.discard(core.id)
                continue
            if request[0] != "recv":
                key = request[1], request[2]
                waits = request[0] == "send"
                senders[key].append((core if waits else None, request[3], core.now))
                if not waits:
                    ready.append(core)
            else:
                key = core.id, request[1]
                receivers[key] = core
            if key in receivers and senders[key]:
                receiver = receivers.pop(key)
                sender, size, since = senders[key].popleft()
                receiver.now = (max(since, receiver.now) + self.chip.message_ns
                                + self.chip.cycle_ns * math.ceil(size / self.chip.link_bytes))
                ready.append(receiver)
                if sender:
                    sender.now = receiver.now
                    ready.append(sender)
        if active:
            raise RuntimeError(f"cores {sorted(active)} wait for messages that never come")
        return Result(self.passes(), self.records)

    def passes(self):
        out = []
        for token, end in enumerate(self.ends):
            out.append(Pass(token, end, end - (self.ends[token - 1] if token else 0)))
        for r in self.records:
            p = out[r.token]
            for key in ("dram_read", "dram_write", "weight_read", "sent", "macs"):
                setattr(p, key, getattr(p, key) + getattr(r, key))
        return out


def run(workload, chip=Chip(), rules=BETTER, flights=1):
    return Simulation(workload, chip, rules, flights).run()


def workload(prompt=1024, output=20, batch=1, layers=32, stages=16, split=4,
             hidden=2560, heads=32, head=128, ffn=9728):
    """A workload dict from the repository's generator. The model's layers are divided
    over `stages` groups of `split` cores. The defaults are its 2.9-billion-weight
    example. `batch` requests run in step with each other."""
    spec = importlib.util.spec_from_file_location("workload_autogen", GENERATOR)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    with tempfile.TemporaryDirectory() as folder:
        options = {"T": prompt, "avg_output": output, "B": batch, "L": layers,
                   "pp": stages, "tp": f"1_{split}", "HS": hidden, "NH": heads,
                   "DH": head, "IS": ffn, "output_dir": folder, "output_name": "w"}
        argv = ["workload_autogen"] + [str(x) for k, v in options.items()
                                       for x in ("--" + k, v)]
        with mock.patch.object(sys, "argv", argv):
            generator.main()
        return json.loads(next(Path(folder).glob("*.json")).read_text())


def weights(w):
    """Weights used for each token, from the sizes in a workload."""
    v = w["vars"]
    return v["L"] * (4 * v["P"] * v["C"] + 2 * v["P"] * v["J"])
