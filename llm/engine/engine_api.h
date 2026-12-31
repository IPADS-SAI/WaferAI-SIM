#pragma once
#include <stdint.h>

#include "utils/slab_utils.h"

// The simulator as a shared library with a C interface. slabcity/engine.py is the
// Python side.
//
// SystemC and this simulator keep their state in global variables, so a process can
// run one simulation. To run more, load the library in one process each.
//
// Functions that return int give a negative number on failure; engine_error() then
// says why.

#define ENGINE_API extern "C" __attribute__((visibility("default")))

// Raise this when a struct or function below changes.
#define ENGINE_VERSION 1
ENGINE_API int engine_version();

// Reads the configs and builds the chip. `root` is the folder that holds DRAMSys/.
// log_level: 0 debug, 1 info, 2 warnings, 3 errors. seed 0 uses the clock.
// Pass cost = null for the built-in cost model.
ENGINE_API int engine_open(const char *workload, const char *hardware,
                           const char *simulation, const char *mapping,
                           const char *root, int log_level, int64_t seed,
                           int trace, CostFunction cost);

// Advances simulated time by up to `ns`. Returns 1 when all requests have finished,
// 0 when time ran out first.
ENGINE_API int engine_run(double ns);

ENGINE_API double engine_time_ns();
ENGINE_API void engine_stats(SlabStats *out);

// The trace so far. The pointer is valid until the next engine_run().
ENGINE_API int64_t engine_trace(const TraceRecord **records);
// Null when `index` is out of range.
ENGINE_API const char *engine_trace_name(int index);

ENGINE_API const char *engine_error();
