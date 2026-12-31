#pragma once
#include <cstdint>
#include <string>

// Support for Slab City (see slabcity/README.md): counters for the traffic that
// weights in ROM remove. Weights in ROM are switched on by "weights_in_rom" in the
// simulation config.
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
