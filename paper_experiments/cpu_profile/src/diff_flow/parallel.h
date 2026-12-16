#ifndef TIMING_PARALLEL_H
#define TIMING_PARALLEL_H

#include <algorithm>
#include <cstddef>
#include <cstdlib>

#ifdef _OPENMP
#include <omp.h>
#endif

// Forking an OpenMP team costs more than a short timing loop. Keep small
// testcases serial and cap the default team size; OMP_NUM_THREADS remains the
// explicit override for machines where a different count is better.
inline int timingThreadCount()
{
#ifdef _OPENMP
    static const int threadCount = [] {
        const char* configured = std::getenv("OMP_NUM_THREADS");
        if (configured && *configured) return std::max(1, omp_get_max_threads());
        return std::max(1, std::min(8, omp_get_num_procs()));
    }();
    return threadCount;
#else
    return 1;
#endif
}

inline bool timingParallelWork(std::size_t workItems)
{
    constexpr std::size_t minParallelWork = 2048;
    return timingThreadCount() > 1 && workItems >= minParallelWork;
}

inline bool timingInsideParallelRegion()
{
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

inline bool timingParallelLevel(std::size_t workItems)
{
#ifdef _OPENMP
    int teamSize = omp_in_parallel() ? omp_get_num_threads()
                                    : timingThreadCount();
    return teamSize > 1
        && workItems >= static_cast<std::size_t>(2 * teamSize);
#else
    (void)workItems;
    return false;
#endif
}

// Team-aware entry point. A top-level call creates one OpenMP team; calls made
// by every member of an existing team reuse it, allowing the callee to contain
// orphaned omp-for/single work-sharing regions without nested parallel teams.
template <typename TeamWork>
inline void timingRunTeam(std::size_t workItems, TeamWork&& work)
{
#ifdef _OPENMP
    if (omp_in_parallel())
    {
        work();
        return;
    }
    #pragma omp parallel if(timingParallelWork(workItems)) \
        num_threads(timingThreadCount())
    {
        work();
    }
#else
    (void)workItems;
    work();
#endif
}

#endif
