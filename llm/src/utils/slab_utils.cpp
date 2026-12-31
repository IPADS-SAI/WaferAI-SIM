#include "utils/slab_utils.h"

#include <fstream>
#include <utility>
#include <vector>

#include "nlohmann/json.hpp"
#include "systemc.h"
#include "utils/print_utils.h"

SlabStats g_slab_stats;

static std::vector<std::pair<double, SlabStats>> token_starts;

static double NowNs() { return sc_time_stamp().to_seconds() * 1e9; }

static nlohmann::ordered_json ToJson(const SlabStats &s, double time_ns) {
    nlohmann::ordered_json j;
    j["time_ns"] = time_ns;
    j["dram_read_bytes"] = s.dram_read;
    j["weight_dram_read_bytes"] = s.weight_dram_read;
    j["dram_write_bytes"] = s.dram_write;
    j["rom_read_bytes"] = s.rom_read;
    j["matmul_macs"] = s.matmul_macs;
    return j;
}

void MarkToken(int token) {
    if (token > (int)token_starts.size())
        token_starts.emplace_back(NowNs(), g_slab_stats);
}

void WriteSlabStats(const std::string &path) {
    std::ofstream out(path);
    if (!out) {
        LOG_ERROR(SYSTEM) << "Cannot write " << path;
        return;
    }

    nlohmann::ordered_json j;
    j["total"] = ToJson(g_slab_stats, NowNs());
    j["token_starts"] = nlohmann::ordered_json::array();
    for (const auto &t : token_starts)
        j["token_starts"].push_back(ToJson(t.second, t.first));
    out << j.dump(2) << std::endl;
}
