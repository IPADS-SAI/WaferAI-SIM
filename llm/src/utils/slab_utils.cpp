#include "utils/slab_utils.h"

#include <fstream>
#include <queue>
#include <unordered_map>
#include <utility>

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

// --- trace ------------------------------------------------------------------------

bool g_trace_on = false;
std::vector<TraceRecord> g_trace;

static std::vector<std::string> trace_names;
static std::unordered_map<int, TraceRecord> running; // by core

const std::vector<std::string> &TraceNames() { return trace_names; }

static int NameIndex(const std::string &name) {
    static std::unordered_map<std::string, int> index;
    auto it = index.find(name);
    if (it != index.end())
        return it->second;
    trace_names.push_back(name);
    return index[name] = (int)trace_names.size() - 1;
}

void TraceBegin(int core) {
    if (!g_trace_on)
        return;
    TraceRecord r{};
    r.core = core;
    r.start_ns = NowNs();
    running[core] = r;
}

void TraceEnd(int core, const std::string &name, int token, int peer,
              int64_t bytes_sent) {
    if (!g_trace_on)
        return;
    TraceRecord &r = running[core];
    r.name = NameIndex(name);
    r.token = token;
    r.peer = peer;
    r.end_ns = NowNs();
    r.bytes_sent = bytes_sent;
    g_trace.push_back(r);
}

void TraceWork(int core, int64_t compute_ns, int64_t memory_ns) {
    if (!g_trace_on)
        return;
    running[core].compute_ns = compute_ns;
    running[core].memory_ns = memory_ns;
}

void CountDramRead(int core, uint64_t bytes) {
    g_slab_stats.dram_read += bytes;
    if (g_trace_on)
        running[core].dram_read += bytes;
}

void CountDramWrite(int core, uint64_t bytes) {
    g_slab_stats.dram_write += bytes;
    if (g_trace_on)
        running[core].dram_write += bytes;
}

// --- cost function ----------------------------------------------------------------

CostFunction g_cost_function = nullptr;

namespace {
// SystemC runs methods, unlike threads, on the stack that called sc_start().
struct CostServer : sc_module {
    struct Job {
        const CostRequest *request;
        int64_t answer = 0;
        sc_event done;
    };
    std::queue<Job *> jobs;
    sc_event arrived;

    SC_HAS_PROCESS(CostServer);
    explicit CostServer(const sc_module_name &n) : sc_module(n) {
        SC_METHOD(serve);
        sensitive << arrived;
        dont_initialize();
    }

    void serve() {
        for (; !jobs.empty(); jobs.pop()) {
            jobs.front()->answer = g_cost_function(jobs.front()->request);
            jobs.front()->done.notify(SC_ZERO_TIME);
        }
    }
};
CostServer *cost_server = nullptr;
} // namespace

void CreateCostServer() { cost_server = new CostServer("cost-server"); }

int64_t AskCost(CostRequest &request) {
    CostServer::Job job;
    job.request = &request;
    cost_server->jobs.push(&job);
    cost_server->arrived.notify(SC_ZERO_TIME);
    wait(job.done);
    return job.answer;
}
