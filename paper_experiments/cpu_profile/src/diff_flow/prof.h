// Per-level timers for the profiling experiment. This directory is a copy of src/ with timers added;
// the main build in src/ has no timers.
// PROF_MODE=0 (default): epoch total only. PROF_MODE=2: every section and level.
// Every timed section ends at an implicit OpenMP barrier, so the master thread's
// clock brackets it. Intervals are contiguous: each mark closes the one before.
#ifndef PROF_H
#define PROF_H
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
struct Prof {
    using C = std::chrono::steady_clock;
    int mode = 0, warm = 10;
    bool active = false;          // inside run()'s epoch loop and past warm-up
    bool hard = false;            // softN==false: the hard-checkpoint forward
    C::time_point last;
    std::map<std::tuple<std::string,std::string,int>, std::pair<double,long>> acc;
    Prof() { if (const char* m = std::getenv("PROF_MODE")) mode = std::atoi(m);
             if (const char* w = std::getenv("PROF_WARM")) warm = std::atoi(w); }
    bool me() const {
#ifdef _OPENMP
        return omp_get_thread_num() == 0;
#else
        return true;
#endif
    }
    void start() { if (active && mode == 2 && me()) last = C::now(); }
    void mark(const char* section, int level = -1) {
        if (!active || mode != 2 || !me()) return;
        auto t = C::now();
        auto& a = acc[{hard ? "hard" : "soft", section, level}];
        a.first += std::chrono::duration<double>(t - last).count(); a.second++;
        last = C::now();
    }
};
inline Prof& prof() { static Prof p; return p; }
#endif
