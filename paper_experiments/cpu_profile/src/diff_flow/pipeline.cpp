#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <iostream>
#include <string>
#include <vector>

#include "chain_greedy.h"
#include "chain_tree_dp.h"
#include "clock_tree.h"
#include "liberty.h"
#include "optimizer.h"
#include "pipeline.h"
#include "search_config.h"
#include "timing_cleanup.h"
#include "timing_engine.h"
#include "validate.h"

using namespace std;

static void atomicWrite(const ClockTree& tree, const string& outputFile)
{
    string temporary = outputFile + ".tmp";
    tree.writeToFile(temporary);
    if (std::rename(temporary.c_str(), outputFile.c_str()) != 0)
        throw std::runtime_error("cannot atomically replace output: " + outputFile);
}

// Wall-clock cost of one call. Every prediction this pipeline makes is scaled from something it has
// already measured on THIS input, never from a constant -- which is what lets a design 30x bigger
// get 30x the estimates without a hand-tuned table of per-scale numbers.
template <typename Work>
static double timed(Work&& work)
{
    const TimeBudget::TimePoint started = TimeBudget::Clock::now();
    work();
    return TimeBudget::elapsed(started);
}

// Which area-recovery pass runs on the final tree. Defaults to the SearchConfig constants; the env
// override exists so the two can be A/B'd without a rebuild, the same reason chain_tree_dp.cpp
// takes TDP_THETA / TDP_K / TDP_EPS from the environment.
enum class AreaRecovery { None, Greedy, TreeDP };

static AreaRecovery areaRecoveryPass()
{
    const char* value = std::getenv("AREA_RECOVERY");
    if (value == nullptr)
        return SearchConfig::chainTreeDpEnabled ? AreaRecovery::TreeDP
             : SearchConfig::chainGreedyEnabled ? AreaRecovery::Greedy
                                                : AreaRecovery::None;
    if (string(value) == "0" || string(value) == "none") return AreaRecovery::None;
    if (string(value) == "greedy") return AreaRecovery::Greedy;
    if (string(value) == "treedp") return AreaRecovery::TreeDP;
    cerr << "ERROR: AREA_RECOVERY must be none|greedy|treedp\n";
    std::exit(2);
}

static bool timingCleanupEnabled()
{
    const char* value = std::getenv("TIMING_CLEANUP");
    if (value == nullptr || *value == '\0') return true;
    if (string(value) == "0" || string(value) == "none") return false;
    if (string(value) == "1" || string(value) == "retype") return true;
    cerr << "ERROR: TIMING_CLEANUP must be none|retype\n";
    std::exit(2);
}

static void reportFinalResult(const ForwardResult& baseline, const ForwardResult& result,
                              bool legal, const string& reason,
                              double alpha, double beta, double gamma)
{
    auto ratio = [](double value, double initial) {
        return initial != 0.0 ? 1.0 - value / initial : 0.0;
    };
    double setup = ratio(result.setupTNS, baseline.setupTNS)
                 + ratio(result.setupWNS, baseline.setupWNS);
    double hold = ratio(result.holdTNS, baseline.holdTNS)
                + ratio(result.holdWNS, baseline.holdWNS);
    double area = ratio(result.area, baseline.area);
    double score = contestScore(baseline, result, alpha, beta, gamma);

    auto display = [](double value) {
        return std::fabs(value) < 1e-12 ? 0.0 : value;
    };
    cerr << "\n            init            final\n";
    cerr << "setup TNS   " << display(baseline.setupTNS) << "        " << display(result.setupTNS) << "\n";
    cerr << "setup WNS   " << display(baseline.setupWNS) << "        " << display(result.setupWNS) << "\n";
    cerr << "hold  TNS   " << display(baseline.holdTNS) << "        " << display(result.holdTNS) << "\n";
    cerr << "hold  WNS   " << display(baseline.holdWNS) << "        " << display(result.holdWNS) << "\n";
    cerr << "area        " << baseline.area << "        " << result.area << "\n";
    cerr << (legal ? "[legal] OK\n" : "[ILLEGAL] " + reason + "\n");
    cerr << "score weights alpha=" << alpha << " beta=" << beta << " gamma=" << gamma << "\n";
    cerr << "score = " << score << "  (setup=" << setup
         << " hold=" << hold << " area=" << area << ")\n";
}

static void setObjectiveWeights(TimingEngine& engine, const ForwardResult& baseline,
                                double alpha, double beta, double gamma)
{
    constexpr double scaleFloor = 1e-6;
    alpha = 0.2; beta = 0.01; gamma = 0.79;
    double setupScale = std::max(std::fabs(baseline.setupWNS),
                                 scaleFloor * engine.periodSS);
    double holdScale = std::max(std::fabs(baseline.holdWNS),
                                scaleFloor * engine.periodFF);
    engine.wSetupLse = alpha / setupScale;
    engine.wHoldLse = beta / holdScale;
    engine.wArea = gamma / baseline.area;
    engine.setupLseTauStart = 0.8 * setupScale;
    engine.setupLseTauEnd = 0.1 * setupScale;
    engine.holdLseTauStart = 0.1 * holdScale;
    engine.holdLseTauEnd = 0.05 * holdScale;
}

static void setStageSchedules(DifferentiableFlow& optimizer,
                              vector<double*>& hyperParameters,
                              vector<DifferentiableFlow::Criterion>& schedules,
                              int stageEpochs, int stageEpochOffset,
                              double learningRateDecay,
                              double softKStart, double softKEnd)
{
    constexpr double logitLearningRate = 0.2;
    constexpr double nLearningRate = 0.1;
    const double setupTauStart = optimizer.engine->setupLseTauStart;
    const double setupTauEnd = optimizer.engine->setupLseTauEnd;
    const double holdTauStart = optimizer.engine->holdLseTauStart;
    const double holdTauEnd = optimizer.engine->holdLseTauEnd;

    optimizer.logitLearningRate = logitLearningRate;
    optimizer.nLearningRate = nLearningRate;
    optimizer.schedule = {stageEpochs, stageEpochOffset, logitLearningRate, nLearningRate,
                          learningRateDecay, softKStart, softKEnd,
                          setupTauStart, setupTauEnd, holdTauStart, holdTauEnd};
    double progress = double(stageEpochOffset) / std::max(1, stageEpochs - 1);
    optimizer.engine->softNK = exponentialSchedule(softKStart, softKEnd, progress);
    optimizer.engine->setupLseTau = setupTauStart
        * std::pow(setupTauEnd / setupTauStart, progress);
    optimizer.engine->holdLseTau = holdTauStart
        * std::pow(holdTauEnd / holdTauStart, progress);
    hyperParameters = {&optimizer.logitLearningRate,
                       &optimizer.nLearningRate,
                       &optimizer.engine->softNK,
                       &optimizer.engine->setupLseTau,
                       &optimizer.engine->holdLseTau};
    schedules = {
        [=](double& learningRate, int epoch, int) {
            learningRate = logitLearningRate
                         * std::pow(learningRateDecay, epoch);
        },
        [=](double& learningRate, int epoch, int) {
            learningRate = nLearningRate
                         * std::pow(learningRateDecay, epoch);
        },
        [=](double& softK, int epoch, int) {
            double progress = double(stageEpochOffset + epoch)
                            / std::max(1, stageEpochs - 1);
            softK = exponentialSchedule(softKStart, softKEnd, progress);
        },
        [=](double& tau, int epoch, int) {
            double progress = double(stageEpochOffset + epoch)
                            / std::max(1, stageEpochs - 1);
            tau = setupTauStart
                * std::pow(setupTauEnd / setupTauStart, progress);
        },
        [=](double& tau, int epoch, int) {
            double progress = double(stageEpochOffset + epoch)
                            / std::max(1, stageEpochs - 1);
            tau = holdTauStart
                * std::pow(holdTauEnd / holdTauStart, progress);
        }
    };
}

int differentiable_flow(ClockTree& clktree, Liberty& liberty,
                        TimingReport& ssReport, TimingReport& ffReport,
                        const string& outputFile,
                        double alpha, double beta, double gamma, TimeBudget& timeBudget)
{
    clktree.setLiberty(&liberty);
    // The fallback write does double duty: it guarantees a legal output exists from second one, and
    // it MEASURES what writing this tree costs -- most of what finalize will have to do again.
    const double writeSeconds = timed([&] { atomicWrite(clktree, outputFile); });
    vector<string> originalNames = collectCellNames(clktree);
    TimingEngine engine(&clktree, &liberty, &ssReport, &ffReport);
    const double buildSeconds = timed([&] { engine.build(); });

    ForwardResult baseline;
    const double forwardSeconds = timed([&] { baseline = engine.forward(); });

    constexpr size_t largeCasePathThreshold = 2'000'000;
    // The large-case epoch cut exists only to fit the CPU time budget.
    // EPOCH_MODE=full (used with GPU_TRAINER) always runs the full schedule.
    const char* epochMode = std::getenv("EPOCH_MODE");
    const bool largeCase = engine.paths.size() > largeCasePathThreshold
                        && !(epochMode && string(epochMode) == "full");
    // TYPE_MODEL=prob skips the interpolated-type runs, so each stage is one
    // uninterrupted run with the per-type softmax (one Adam, one schedule)
    // instead of an interp run followed by a prob run that restarts both.
    const char* typeModel = std::getenv("TYPE_MODEL");
    const bool probOnly = typeModel && string(typeModel) == "prob";
    // TOPOLOGY_EPOCHS / SIZING_EPOCHS override the stage lengths (research sweeps).
    auto envEpochs = [](const char* name, int fallback) {
        const char* value = std::getenv(name);
        return value && *value ? std::atoi(value) : fallback;
    };
    const int topologyEpochs = envEpochs("TOPOLOGY_EPOCHS", largeCase ? 400 : 2000);
    const int topoInterpEpochs = probOnly ? 0 : std::min(topologyEpochs, largeCase ? 400 : 2000);
    const int sizingEpochs = envEpochs("SIZING_EPOCHS", largeCase ? 2000 : 5000);
    // SIZING_INTERP_EPOCHS sets the interp half (short timing runs); the rest is prob.
    const int sizeInterpEpoch = probOnly ? 0 : std::min(sizingEpochs,
        envEpochs("SIZING_INTERP_EPOCHS", largeCase ? 1000 : 2500));
    const double learningRateDecay = largeCase ? 0.998 : 0.998;
    // LR_STRETCH=1 (prob-only): stretch the 0.998/epoch decay over the whole stage so
    // the final rate equals that of a default-length run (2000 topology / 2500 sizing
    // epochs) instead of decaying to ~0 in long single runs.
    const bool stretchRate = probOnly && std::getenv("LR_STRETCH")
                          && string(std::getenv("LR_STRETCH")) == "1";
    const double topologyDecay = stretchRate
        ? std::pow(learningRateDecay, 2000.0 / std::max(1, topologyEpochs)) : learningRateDecay;
    const double sizingDecay = stretchRate
        ? std::pow(learningRateDecay, 2500.0 / std::max(1, sizingEpochs)) : learningRateDecay;
    constexpr double softKStart = 4.0;
    const double softKEnd = largeCase ? 80.0 : 80.0;
    std::fprintf(stderr,
                 "[EPOCH_MODE] mode=%s datapaths=%zu threshold=%zu"
                 " topology=%d+%d sizing=%d+%d lr_decay=%.6f"
                 " soft_k=%.1f->%.1f decay(topology=%.6f sizing=%.6f)\n",
                 largeCase ? "large" : "small", engine.paths.size(),
                 largeCasePathThreshold,
                 topoInterpEpochs, topologyEpochs - topoInterpEpochs,
                 sizeInterpEpoch, sizingEpochs - sizeInterpEpoch,
                 learningRateDecay, softKStart, softKEnd, topologyDecay, sizingDecay);

    // Now that the three things finalize redoes have each been measured once, size its reserve from
    // them instead of from a fixed 10 s that only ever fitted the small public testcases.
    timeBudget.setFinalizeReserve(writeSeconds, buildSeconds, forwardSeconds);

    const double rebuildSeconds = buildSeconds + forwardSeconds;
    const double epochSeedSeconds = 4.0 * forwardSeconds;      // fwd + bwd + Adam + a 2nd hard fwd
    const double prunedConnectSeconds = 2.0 * rebuildSeconds;  // forward + sort + full slot rebuild
    const double heuristicEntrySeconds = 1.5 * rebuildSeconds; // build + forward + SlackModel::reset
    // materializeGroups + projectToLegalTree.
    //
    // These are the one-shot chunks that cannot be skipped, so the budget has to RESERVE for them
    // -- and a reserve that is too small has no recovery path. An earlier version predicted the
    // sizing projection from the measured topology projection; on testcase8 that under-reserved by
    // 2.06x (10.31 s reserved, 21.27 s actual) and pushed the sizing stage 10.7 s over budget. The
    // two are not the same work: topology's removed 0 NEW_BUFs and materialized 165502 chains,
    // sizing's removed 53495 and materialized 43236.
    //
    // What IS stable across the two is the cost per cell -- projectToLegalTree is a handful of
    // sweeps over eng.nodes -- so calibrate a per-cell rate on the topology projection and scale it
    // by the tree the sizing stage actually faces.
    //
    // Cells only bound the cost loosely. Measured on testcase8: cells grow 1722819 -> 1992081
    // (1.16x) while sec_per_cell goes 5.180e-06 -> 1.125e-05 (2.17x). The real driver is
    // removal/rewire volume -- 0 NEW_BUFs removed in the topology projection versus 53495 in the
    // sizing one -- which the cell count does not see.
    //
    // 2.0 therefore under-reserves slightly: the sizing stage lands ~1.6 s over its 260 s budget.
    // That is deliberate. 3.0 covers the 2.17x with margin, but the 7.6 s it holds back comes out
    // of sizing_prob (305 epochs -> 280) and costs 0.0092 score on testcase8. Since startWatchdog()
    // makes a blown reserve a truncated tail stage rather than a zeroed testcase, and stageDeadline
    // re-derives every later budget from the time actually left (area recovery and cleanup still
    // got their full 10 s each, finishing at 556 s with 44 s spare), the cheaper reserve wins.
    // Tightening this properly needs a cost model over the removal count, not a bigger constant.
    double projectionSeconds = 3.0 * rebuildSeconds;   // seed for topology; nothing measured yet
    double projectSecondsPerCell = 0.0;                // calibrated by the topology projection
    constexpr double projectionSafety = 2.0;

    // Stage caps stay exactly what they were -- they are now CAPS on a share of the time actually
    // remaining, so a slow parse shrinks every stage proportionally instead of letting the first two
    // take their full allowance and starving whatever runs last.
    const double topologyCap = TimeBudget::envSeconds("TOPOLOGY_TIME_LIMIT_SEC", 200.0);
    const double topologyInterpCap = TimeBudget::envSeconds("TOPOLOGY_INTERP_TIME_LIMIT_SEC", 200.0);
    const double sizingCap = TimeBudget::envSeconds("SIZING_TIME_LIMIT_SEC", 350.0);
    const double sizingInterpCap = TimeBudget::envSeconds("SIZING_INTERP_TIME_LIMIT_SEC", 130.0);
    const double areaRecoveryCap = TimeBudget::envSeconds("AREA_RECOVERY_TIME_LIMIT_SEC", 15.0);
    const double timingCleanupCap = TimeBudget::envSeconds("TIMING_CLEANUP_TIME_LIMIT_SEC", 15.0);
    // What the two optimizer stages must leave behind for the passes that follow them.
    const double tailReserve = areaRecoveryCap + timingCleanupCap;

    for (const CellType* cell : engine.bufLib)
        cerr << "[lib] " << cell->name << " maxFanout(=#SS_DELAY)=" << cell->maxFanout() << "\n";
    cerr << "[baseline] area=" << baseline.area
         << " setupTNS=" << baseline.setupTNS << " WNS=" << baseline.setupWNS
         << " holdTNS=" << baseline.holdTNS << " WNS=" << baseline.holdWNS
         << " fanoutPen=" << baseline.fanoutPenalty << "\n";

    setObjectiveWeights(engine, baseline, alpha, beta, gamma);
    DifferentiableFlow optimizer(&engine, baseline, alpha, beta, gamma);
    bool topologyGroupOnly = true;
    if (const char* policy = std::getenv("TOPOLOGY_N_POLICY"))
    {
        if (string(policy) == "group-only") topologyGroupOnly = true;
        else if (string(policy) != "unrestricted")
            throw runtime_error(
                "TOPOLOGY_N_POLICY must be group-only or unrestricted");
    }
    std::fprintf(stderr, "[TOPOLOGY_N_POLICY] mode=%s\n",
                 topologyGroupOnly ? "group-only" : "unrestricted");
    vector<double*> hyperParameters;
    vector<DifferentiableFlow::Criterion> schedules;
    bool hasFinalForwardResult = false;
    ForwardResult finalForwardResult;


    // SKIP_OPTIMIZATION=1: run only area recovery + timing cleanup on the input tree
    // (research: re-run the post-processing on a saved output by pointing the testcase
    // dir's clk_tree.structure at it).
    const char* skipValue = std::getenv("SKIP_OPTIMIZATION");
    const bool skipOptimization = skipValue && string(skipValue) == "1";
    // TOPOLOGY_EPOCHS=0 skips the topology stage (ablation: sizing only).
    if (!skipOptimization && topologyEpochs > 0)
    {
        StageTimer timer("topology");
        const Deadline stageDeadline = timeBudget.stageDeadline(topologyCap, 0.5, tailReserve);
        timer.setBudget(stageDeadline.remaining(), &timeBudget);
        // The epoch loops must stop early enough to still pay for materializeGroups +
        // projectToLegalTree. Those two cannot be skipped -- they are what turns the soft solution
        // into a legal tree -- so being cut off before them would throw the whole stage away.
        const Deadline runDeadline = stageDeadline.shrunkBy(projectionSeconds);
        int epochs = 0;
        if (timeBudget.workExpired()
            || !runDeadline.fits(prunedConnectSeconds + epochSeedSeconds)) {
            StageTimer interpTimer("topology_interp");
            interpTimer.report("skipped", 0);
            StageTimer probTimer("topology_prob");
            probTimer.report("skipped", 0);
            timer.report("skipped", epochs);
        }
        else {
        engine.build_pruned_connection();
        optimizer.groupOnlyN = topologyGroupOnly;
        engine.typeInterp = true;
        setStageSchedules(optimizer, hyperParameters, schedules, topologyEpochs, 0,
                          topologyDecay, softKStart, softKEnd);
        optimizer.warmStart(2.0);
        optimizer.jitterN();
        {
            StageTimer interpTimer("topology_interp");
            const Deadline interpDeadline(std::min(
                runDeadline.at(), timeBudget.stageDeadline(topologyInterpCap, 1.0).at()));
            interpTimer.setBudget(interpDeadline.remaining(), &timeBudget);
            optimizer.stageLabel = "topology_interp";
            int interpEpochs = optimizer.run(
                topoInterpEpochs, hyperParameters, schedules, 0, interpDeadline,
                epochSeedSeconds, false);
            epochs += interpEpochs;
            // "timeout" now means "stopped for budget", which with predictive admission control
            // happens BEFORE the deadline passes -- so ask whether every epoch ran, not whether the
            // clock has run out.
            interpTimer.report(interpEpochs < topoInterpEpochs ? "timeout" : "completed",
                               interpEpochs);
        }
        if (runDeadline.fits(epochSeedSeconds)) {
            optimizer.restoreBestState();
            optimizer.interp2Prob(2.0);
            setStageSchedules(optimizer, hyperParameters, schedules, topologyEpochs,
                              topoInterpEpochs, topologyDecay,
                              softKStart, softKEnd);
            StageTimer probTimer("topology_prob");
            probTimer.setBudget(runDeadline.remaining(), &timeBudget);
            const int probRequested = topologyEpochs - topoInterpEpochs;
            optimizer.stageLabel = "topology_prob";
            int probEpochs = optimizer.run(
                probRequested, hyperParameters, schedules,
                topoInterpEpochs, runDeadline, epochSeedSeconds, false);
            epochs += probEpochs;
            probTimer.report(probEpochs < probRequested ? "timeout" : "completed", probEpochs);
        } else {
            StageTimer probTimer("topology_prob");
            probTimer.report("skipped", 0);
        }
        // Measure against the tree size going IN, so the rate can be applied to the sizing stage's
        // own tree size going in. Using the post-projection size for one and the pre for the other
        // is what makes a per-cell rate meaningless.
        const size_t cellsBefore = engine.tree->cells.size();
        const double projected = timed([&] {
            optimizer.restoreAndSync();
            materializeGroups(engine);
            projectToLegalTree(engine);
        });
        projectSecondsPerCell = projected / static_cast<double>(std::max<size_t>(1, cellsBefore));
        std::fprintf(stderr,
                     "[TIME] stage=topology_project time_sec=%.3f reserved_sec=%.3f"
                     " cells=%zu sec_per_cell=%.3e\n",
                     projected, projectionSeconds, cellsBefore, projectSecondsPerCell);
        timer.report(stageDeadline.expired() ? "timeout" : "completed", epochs);
        }
    }

    if (!skipOptimization)
    {
        StageTimer timer("sizing");
        if (projectSecondsPerCell > 0.0)
            projectionSeconds = projectionSafety * projectSecondsPerCell
                              * static_cast<double>(engine.tree->cells.size());
        const Deadline stageDeadline = timeBudget.stageDeadline(sizingCap, 1.0, tailReserve);
        timer.setBudget(stageDeadline.remaining(), &timeBudget);
        const Deadline runDeadline = stageDeadline.shrunkBy(projectionSeconds);
        int epochs = 0;
        if (timeBudget.workExpired()
            || !runDeadline.fits(rebuildSeconds + epochSeedSeconds)) {
            StageTimer interpTimer("sizing_interp");
            interpTimer.report("skipped", 0);
            StageTimer probTimer("sizing_prob");
            probTimer.report("skipped", 0);
            timer.report("skipped", epochs);
        }
        else {
        optimizer.groupOnlyN = false;
        engine.build();
        engine.typeInterp = true;
        setStageSchedules(optimizer, hyperParameters, schedules, sizingEpochs, 0,
                          sizingDecay, softKStart, softKEnd);
        optimizer.warmStart(2.0);
        optimizer.jitterN();
        {
            StageTimer interpTimer("sizing_interp");
            const Deadline interpDeadline(std::min(
                runDeadline.at(), timeBudget.stageDeadline(sizingInterpCap, 1.0).at()));
            interpTimer.setBudget(interpDeadline.remaining(), &timeBudget);
            optimizer.stageLabel = "sizing_interp";
            int interpEpochs = optimizer.run(
                sizeInterpEpoch, hyperParameters, schedules, 0, interpDeadline,
                epochSeedSeconds, false);
            epochs += interpEpochs;
            interpTimer.report(interpEpochs < sizeInterpEpoch ? "timeout" : "completed",
                               interpEpochs);
        }
        if (runDeadline.fits(epochSeedSeconds)) {
            optimizer.restoreBestState();
            optimizer.interp2Prob(2.0);
            setStageSchedules(optimizer, hyperParameters, schedules, sizingEpochs,
                              sizeInterpEpoch, sizingDecay,
                              softKStart, softKEnd);
            StageTimer probTimer("sizing_prob");
            probTimer.setBudget(runDeadline.remaining(), &timeBudget);
            const int probRequested = sizingEpochs - sizeInterpEpoch;
            optimizer.stageLabel = "sizing_prob";
            int probEpochs = optimizer.run(
                probRequested, hyperParameters, schedules,
                sizeInterpEpoch, runDeadline, epochSeedSeconds);
            epochs += probEpochs;
            probTimer.report(probEpochs < probRequested ? "timeout" : "completed", probEpochs);
        } else {
            StageTimer probTimer("sizing_prob");
            probTimer.report("skipped", 0);
        }
        const size_t cellsBefore = engine.tree->cells.size();
        const double projected = timed([&] {
            optimizer.restoreAndSync();
            materializeGroups(engine);
            projectToLegalTree(engine);
        });
        std::fprintf(stderr,
                     "[TIME] stage=sizing_project time_sec=%.3f reserved_sec=%.3f"
                     " cells=%zu sec_per_cell=%.3e\n",
                     projected, projectionSeconds, cellsBefore,
                     projected / static_cast<double>(std::max<size_t>(1, cellsBefore)));
        timer.report(stageDeadline.expired() ? "timeout" : "completed", epochs);
        }
    }

    {
        StageTimer timer("area_recovery");
        AreaRecovery pass = areaRecoveryPass();
        if (timeBudget.workExpired()) {
            timer.report("skipped");
        } else if (pass == AreaRecovery::None) {
            timer.report("disabled");
        } else {
            const Deadline deadline = timeBudget.stageDeadline(areaRecoveryCap, 0.5);
            timer.setBudget(deadline.remaining(), &timeBudget);
            bool timedOut = false;
            if (pass == AreaRecovery::TreeDP)
                timedOut = recoverAreaByChainTreeDP(engine, deadline, heuristicEntrySeconds).timedOut;
            else
                timedOut = recoverAreaByChainGreedy(engine, deadline, heuristicEntrySeconds).timedOut;
            timer.report(timedOut || deadline.expired() ? "timeout" : "completed");
        }
    }

    {
        StageTimer timer("timing_cleanup");
        if (timeBudget.workExpired()) {
            timer.report("skipped");
        } else if (!timingCleanupEnabled()) {
            timer.report("disabled");
        } else {
            const Deadline deadline = timeBudget.stageDeadline(timingCleanupCap, 1.0);
            timer.setBudget(deadline.remaining(), &timeBudget);
            TimingCleanupStats stats =
                repairFinalTimingByRetype(engine, deadline, heuristicEntrySeconds);
            hasFinalForwardResult = stats.hasFinalResult;
            if (hasFinalForwardResult) finalForwardResult = stats.finalResult;
            timer.report(stats.timedOut || deadline.expired() ? "timeout" : "completed");
        }
    }

    {
        StageTimer timer("finalize");
        timer.setBudget(timeBudget.finalizeReserve(), &timeBudget);
        ForwardResult result;
        if (hasFinalForwardResult)
            result = finalForwardResult;
        else
        {
            engine.build();
            result = engine.forward();
        }
        string reason;
        bool legal = validateLegalClockTree(clktree, liberty, originalNames, reason);
        reportFinalResult(baseline, result, legal, reason, alpha, beta, gamma);
        // An illegal tree leaves the fallback written at the top of this function in place, which is
        // the unoptimized input -- legal, and scored, which is the whole point of writing it early.
        if (legal) atomicWrite(clktree, outputFile);
        timer.report(timeBudget.expired(timeBudget.globalDeadline()) ? "timeout" : "completed");
    }
    return 0;
}
