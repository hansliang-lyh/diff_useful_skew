#ifndef TIMING_CLEANUP_H
#define TIMING_CLEANUP_H
#include "time_budget.h"
#include "timing_engine.h"

struct TimingCleanupStats
{
    int acceptedMoves = 0;
    int insertedBuffers = 0;
    int evaluatedCandidates = 0;
    int initialViolations = 0;
    int finalViolations = 0;
    double setupTNSDelta = 0.0;
    double setupWNSDelta = 0.0;
    double holdTNSDelta = 0.0;
    double holdWNSDelta = 0.0;
    double areaDelta = 0.0;
    bool timedOut = false;
    bool hasFinalResult = false;
    ForwardResult finalResult;
};

// entryCostSeconds: see recoverAreaByChainGreedy -- the pass declines to start when its
// un-interruptible entry build + forward does not fit. 0 means "unknown, just start".
TimingCleanupStats repairFinalTimingByRetype(TimingEngine& engine, const Deadline& deadline = Deadline(),
                                             double entryCostSeconds = 0.0);

#endif
