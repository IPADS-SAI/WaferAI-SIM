#include "engine_api.h"

#include <exception>
#include <iostream>
#include <string>

#include "defs/global.h"
#include "defs/spec.h"
#include "monitor/monitor.h"
#include "systemc.h"
#include "trace/Event_engine.h"
#include "utils/print_utils.h"
#include "utils/system_utils.h"

// libsystemc contains a main() that needs this name. It is never called here.
__attribute__((visibility("default"))) int sc_main(int, char **) { return 0; }

static std::string error;
static bool opened = false;

// Setting up prints tables of the memory configuration. Drops them while it lives.
struct QuietSetup {
    std::streambuf *saved;
    explicit QuietSetup(bool quiet) : saved(std::cout.rdbuf()) {
        if (quiet)
            std::cout.rdbuf(nullptr);
    }
    ~QuietSetup() { std::cout.rdbuf(saved); }
};

static bool Finished() {
    return sc_get_status() & (SC_STOPPED | SC_END_OF_SIMULATION);
}

static int Fail(const std::string &message) {
    if (error.empty())
        error = message;
    return -1;
}

// Every LOG_ERROR clears correct_exit and keeps its text.
static int CheckLog() {
    return correct_exit ? 0 : Fail(LogConfig::last_error);
}

int engine_version() { return ENGINE_VERSION; }
const char *engine_error() { return error.c_str(); }
double engine_time_ns() { return sc_time_stamp().to_seconds() * 1e9; }
void engine_stats(SlabStats *out) { *out = g_slab_stats; }

int64_t engine_trace(const TraceRecord **records) {
    *records = g_trace.data();
    return (int64_t)g_trace.size();
}

const char *engine_trace_name(int index) {
    const auto &names = TraceNames();
    return index >= 0 && index < (int)names.size() ? names[index].c_str()
                                                   : nullptr;
}

int engine_open(const char *workload, const char *hardware,
                const char *simulation, const char *mapping, const char *root,
                int log_level, int64_t seed, int trace, CostFunction cost) {
    if (opened)
        return Fail("a process can open one simulation only");
    opened = true;

    QuietSetup quiet(log_level > int(LogLevel::LOG_INFO));
    try {
        LogConfig::CONFIG_LOG_LEVEL = LogLevel(log_level);
        sc_report_handler::set_actions(SC_INFO, SC_DO_NOTHING);
        srand(seed ? (unsigned)seed : (unsigned)time(nullptr));
        SPEC_ROOT = root;
        SPEC_WRITE_FILES = false;
        g_trace_on = trace != 0;
        g_cost_function = cost;

        InitGrid(workload, hardware, simulation, mapping);
        LogConfig::CONFIG_LOG_LEVEL = LogLevel(log_level); // not the config's level
        if (CheckLog() < 0)
            return -1;
        InitGlobalMembers();
        InitializeMemorySpec();

        // These live until the process ends, like the rest of the simulator's state.
        if (cost)
            CreateCostServer();
        auto *events = new Event_engine("event-engine", 2);
        new Monitor("monitor", events, workload);
        // npusim also makes an sc_clock. Nothing is connected to it, and it takes most
        // of the running time. Without it, a stuck simulation also runs out of events.
        return CheckLog();
    } catch (const std::exception &e) {
        return Fail(e.what());
    }
}

int engine_run(double ns) {
    if (!error.empty())
        return -1;
    if (!opened)
        return Fail("engine_open() has not been called");
    if (Finished())
        return 1;

    try {
        sc_start(sc_time(ns, SC_NS), SC_RUN_TO_TIME);
        if (!Finished() && correct_exit && !sc_pending_activity())
            return Fail("stuck: nothing left to do, but requests are unfinished");
    } catch (const std::exception &e) {
        return Fail(e.what());
    }
    if (CheckLog() < 0)
        return -1;
    return Finished() ? 1 : 0;
}
