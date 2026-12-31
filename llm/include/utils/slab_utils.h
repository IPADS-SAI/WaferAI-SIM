#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Support for Slab City (see slabcity/README.md): traffic counters, a record of what
// every core did, and a way for the caller to set the cost of each computation.

struct SlabStats {
    uint64_t dram_read = 0;        // bytes moved from DRAM to SRAM
    uint64_t weight_dram_read = 0; // the part of dram_read that is constant data
    uint64_t dram_write = 0;       // bytes written back to DRAM
    uint64_t rom_read = 0;         // bytes of constant data used from ROM
    uint64_t matmul_macs = 0;      // multiplications by a weight
};

extern SlabStats g_slab_stats;

// Called whenever a core computes for generated token 1, 2, ... The first call for
// each token stores the time and counters so far. For one request at a time.
void MarkToken(int token);

// Write the counters and the simulated time as JSON: totals, and their values when
// each generated token started. The first of these is the end of the prompt.
void WriteSlabStats(const std::string &path);

// One primitive on one core. Python reads these as an array (slabcity/engine.py),
// so keep both layouts the same.
struct TraceRecord {
    int32_t core;
    int32_t name;       // index for TraceName()
    int32_t token;      // 0 while processing the prompt
    int32_t peer;       // destination core of a send, otherwise -1
    double start_ns;
    double end_ns;
    int64_t compute_ns; // time the arithmetic needs
    int64_t memory_ns;  // time spent on SRAM, DRAM and ROM
    int64_t dram_read;  // bytes
    int64_t dram_write; // bytes
    int64_t bytes_sent;
};

extern bool g_trace_on;
extern std::vector<TraceRecord> g_trace;
const std::vector<std::string> &TraceNames();
void TraceBegin(int core);
void TraceEnd(int core, const std::string &name, int token, int peer,
              int64_t bytes_sent);

// Bytes moved between DRAM and SRAM by the primitive now running on a core.
void CountDramRead(int core, uint64_t bytes);
void CountDramWrite(int core, uint64_t bytes);

// What a caller-supplied cost function is told about one computation.
struct CostRequest {
    int32_t core;
    int32_t token;
    const char *name;
    int32_t n_params;
    const char *const *param_names;
    const int64_t *param_values;
    int64_t exu_ops; // matrix array, special function unit, vector unit
    int64_t sfu_ops;
    int64_t vec_ops;
    int64_t memory_ns;
    int64_t default_ns; // what the built-in model says
};

// Returns the time in ns for the arithmetic. Null: use the built-in model.
typedef int64_t (*CostFunction)(const CostRequest *);
extern CostFunction g_cost_function;

// Asks g_cost_function. The caller's code runs on the main stack, because SystemC
// threads have small stacks of their own. Call only from a SystemC thread.
int64_t AskCost(CostRequest &request);
// Must exist before the simulation starts if g_cost_function is set.
void CreateCostServer();

// Record the arithmetic and memory time of the primitive now running on a core.
void TraceWork(int core, int64_t compute_ns, int64_t memory_ns);
