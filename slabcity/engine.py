"""WaferAI-SIM as a Python library, through ctypes.

    make engine                     # builds /tmp/engine.so

    import engine
    r = engine.simulate(workload, hardware, simulation)
    r.time_ns, r.stats, r.trace     # the trace is a numpy record array

Configs are dicts in the same form as the JSON files under llm/test, or paths to such
files. The C side is llm/engine/engine_api.h.

SystemC keeps its state in global variables, so a process can run one simulation.
simulate() therefore runs each one in a forked copy of this process. To step through a
simulation, or to use a debugger, create an Engine directly.
"""
import ctypes as C
import json
import multiprocessing
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIBRARY = os.environ.get("ENGINE", "/tmp/engine.so")
MAPPING = ROOT / "llm/test/mapping_config/default_mapping.spec"
VERSION = 1             # ENGINE_VERSION in engine_api.h
STEP_NS = 1e6           # simulated time between checks for errors

STATS = ("dram_read", "weight_dram_read", "dram_write", "rom_read", "matmul_macs")
TRACE = np.dtype([("core", "i4"), ("name", "i4"), ("token", "i4"), ("peer", "i4"),
                  ("start_ns", "f8"), ("end_ns", "f8"), ("compute_ns", "i8"),
                  ("memory_ns", "i8"), ("dram_read", "i8"), ("dram_write", "i8"),
                  ("bytes_sent", "i8")])


class EngineError(RuntimeError):
    pass


class _Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in STATS]


class _CostRequest(C.Structure):
    _fields_ = [("core", C.c_int32), ("token", C.c_int32), ("name", C.c_char_p),
                ("n_params", C.c_int32), ("param_names", C.POINTER(C.c_char_p)),
                ("param_values", C.POINTER(C.c_int64)), ("exu_ops", C.c_int64),
                ("sfu_ops", C.c_int64), ("vec_ops", C.c_int64),
                ("memory_ns", C.c_int64), ("default_ns", C.c_int64)]


_COST = C.CFUNCTYPE(C.c_int64, C.POINTER(_CostRequest))


@dataclass
class Operation:
    """One computation, as a cost function sees it."""
    core: int
    token: int          # 0 for the prompt, then 1, 2, ...
    name: str           # Matmul_f, Attention_f, ...
    params: dict        # sizes, such as B (batch), T (tokens), C and OC (matrix)
    exu_ops: int        # operations for the matrix array
    sfu_ops: int        # for the special function unit
    vec_ops: int        # for the vector unit
    memory_ns: int      # time already spent on SRAM, DRAM and ROM
    default_ns: int     # what the C++ model says


@dataclass
class Result:
    time_ns: float
    stats: dict
    trace: np.ndarray   # empty unless asked for
    names: list         # trace["name"] is an index into this list

    def named(self, name):
        """Trace records of one kind of operation."""
        if name not in self.names:
            return self.trace[:0]
        return self.trace[self.trace["name"] == self.names.index(name)]


def load(path=None):
    """The C library with its function types set."""
    path = path or LIBRARY
    if not Path(path).exists():
        raise EngineError(f"{path} does not exist: run 'make engine' in slabcity/")
    lib = C.CDLL(str(path))
    lib.engine_error.restype = lib.engine_trace_name.restype = C.c_char_p
    lib.engine_time_ns.restype = C.c_double
    lib.engine_run.argtypes = [C.c_double]
    lib.engine_stats.argtypes = [C.POINTER(_Stats)]
    lib.engine_trace.argtypes = [C.POINTER(C.c_void_p)]
    lib.engine_trace.restype = C.c_int64
    lib.engine_open.argtypes = [C.c_char_p] * 5 + [C.c_int, C.c_int64, C.c_int, _COST]
    if lib.engine_version() != VERSION:
        raise EngineError(f"{path} is version {lib.engine_version()}, this file needs "
                          f"{VERSION}: run 'make engine' again")
    return lib


class Engine:
    """One simulation in this process. A second one needs a new process."""

    def __init__(self, workload, hardware, simulation, mapping=MAPPING, *, seed=1,
                 trace=True, cost=None, log_level=2, library=None):
        """`cost(operation)` returns the time in ns for the arithmetic of one Operation.
        None uses the C++ model. log_level: 0 debug, 1 info, 2 warnings, 3 errors."""
        self.finished = False
        self._exception = None
        self._cost = cost
        self._callback = _COST(self._ask) if cost else _COST()   # keep it alive
        self._lib = load(library)
        with tempfile.TemporaryDirectory() as folder:
            paths = [str(self._path(c, Path(folder) / f"{name}.json")).encode()
                     for name, c in (("workload", workload), ("hardware", hardware),
                                     ("simulation", simulation), ("mapping", mapping))]
            self._check(self._lib.engine_open(*paths, str(ROOT).encode(), log_level,
                                              seed, trace, self._callback))

    @staticmethod
    def _path(config, path):
        if isinstance(config, dict):
            path.write_text(json.dumps(config))
            return path
        return Path(config).resolve()

    def _ask(self, request):
        r = request.contents
        params = {r.param_names[i].decode(): r.param_values[i] for i in range(r.n_params)}
        try:
            return int(self._cost(Operation(
                r.core, r.token, r.name.decode(), params, r.exu_ops, r.sfu_ops,
                r.vec_ops, r.memory_ns, r.default_ns)))
        except BaseException as e:      # cannot pass through C++; raised by run()
            self._exception = self._exception or e
            return 0

    def _check(self, code):
        if self._exception:
            raise self._exception
        if code < 0:
            raise EngineError(self._lib.engine_error().decode())
        return code

    def run(self, ns=None):
        """Advance simulated time by `ns`, or to the end. True when all is finished."""
        end = self.time_ns + ns if ns is not None else float("inf")
        while not self.finished and self.time_ns < end:
            step = min(STEP_NS, end - self.time_ns)
            self.finished = bool(self._check(self._lib.engine_run(step)))
        return self.finished

    @property
    def time_ns(self):
        return self._lib.engine_time_ns()

    @property
    def stats(self):
        s = _Stats()
        self._lib.engine_stats(C.byref(s))
        return {name: getattr(s, name) for name in STATS}

    @property
    def trace(self):
        """Finished operations so far, as a copy."""
        pointer = C.c_void_p()
        n = self._lib.engine_trace(C.byref(pointer))
        if n == 0:
            return np.empty(0, TRACE)
        return np.frombuffer(C.string_at(pointer, n * TRACE.itemsize), TRACE).copy()

    @property
    def names(self):
        out = []
        while (name := self._lib.engine_trace_name(len(out))) is not None:
            out.append(name.decode())
        return out

    def result(self):
        return Result(self.time_ns, self.stats, self.trace, self.names)


def _child(pipe, args, kwargs):
    try:
        e = Engine(*args, **kwargs)
        e.run()
        pipe.send(e.result())
    except BaseException as error:
        pipe.send(error)
    pipe.close()
    os._exit(0)     # skip the C++ destructors


def start(*args, **kwargs):
    """Start a simulation in a forked process. Call the returned function for its
    Result, so that several can run at the same time."""
    context = multiprocessing.get_context("fork")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(send, args, kwargs))
    process.start()
    send.close()

    def wait():
        try:
            out = receive.recv()
        except EOFError:
            process.join()
            raise EngineError(f"the simulator crashed (exit code {process.exitcode})")
        process.join()
        if isinstance(out, BaseException):
            raise out
        return out
    return wait


def simulate(*args, **kwargs):
    """Run one simulation to the end. Takes the arguments of Engine."""
    return start(*args, **kwargs)()
