#include "timing_cleanup.h"

#include "tree_edit.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr double slackEpsilon = 1e-6;
constexpr double compareEpsilon = 1e-12;

struct CleanupScore
{
    int violations = 0;
    double worstSlack = 0.0;
    double totalNegativeSlack = 0.0;
    double area = 0.0;
};

struct Candidate
{
    std::string bufferName;     // retype: the buffer to change
    std::string typeName;       // retype: its new type; insert: the inserted buffer's type
    Cell* insertAbove = nullptr;// insert: a NEW_BUF goes on the edge feeding this cell
    CleanupScore score;
};

// Candidates whose subtree holds more DFF sinks than this are skipped: scoring
// one touches every path of every sink below it, and near the root that is a
// large share of the design while such moves are rarely the best one.
// Default 2000; TIMING_CLEANUP_MAX_SINKS=0 means no limit.
size_t cleanupMaxSinks()
{
    const char* value = std::getenv("TIMING_CLEANUP_MAX_SINKS");
    if (!value || !*value) return 2000;
    return static_cast<size_t>(std::strtoul(value, nullptr, 10));
}

// TIMING_CLEANUP_INSERT=0 restricts the pass to retyping (the old behavior).
bool cleanupInsertEnabled()
{
    const char* value = std::getenv("TIMING_CLEANUP_INSERT");
    return !(value && std::string(value) == "0");
}

int cleanupMaxMoves()
{
    const char* value = std::getenv("TIMING_CLEANUP_MAX_MOVES");
    if (!value || !*value) return 200;
    char* end = nullptr;
    long parsed = std::strtol(value, &end, 10);
    if (*end != '\0' || parsed < 1 || parsed > 100000)
    {
        std::fprintf(stderr,
                     "ERROR: TIMING_CLEANUP_MAX_MOVES must be in [1,100000]\n");
        std::exit(2);
    }
    return static_cast<int>(parsed);
}

CleanupScore scoreResult(const TimingEngine& engine,
                         const ForwardResult& result)
{
    CleanupScore score;
    score.area = result.area;
    for (const PathState& path : engine.paths)
    {
        if (path.setupSlack < -slackEpsilon) score.violations++;
        if (path.holdSlack < -slackEpsilon) score.violations++;
        score.worstSlack = std::min(
            score.worstSlack, std::min(path.setupSlack, path.holdSlack));
        score.totalNegativeSlack += std::min(0.0, path.setupSlack)
                                  + std::min(0.0, path.holdSlack);
    }
    return score;
}

CleanupScore trialScore(const SlackModel& model,
                        const CleanupScore& current, double areaDelta)
{
    CleanupScore trial = current;
    for (size_t i = 0; i < model.affected.size(); i++)
    {
        int path = model.affected[i];
        trial.violations -= model.setupSlack[path] < -slackEpsilon;
        trial.violations -= model.holdSlack[path] < -slackEpsilon;
        trial.violations += model.nextSetup[i] < -slackEpsilon;
        trial.violations += model.nextHold[i] < -slackEpsilon;
    }
    trial.worstSlack = std::min(model.nextSetupWNS, model.nextHoldWNS);
    trial.totalNegativeSlack = model.setupTNS + model.dSetupTNS
                             + model.holdTNS + model.dHoldTNS;
    trial.area += areaDelta;
    return trial;
}

// Worst slack, then total negative slack, then area. The contest score is
// built from WNS and TNS only; the violation count is not scored, and ranking
// it first accepted moves that cut a few violations but deepened the WNS.
bool better(const CleanupScore& left, const CleanupScore& right)
{
    if (left.worstSlack > right.worstSlack + compareEpsilon) return true;
    if (left.worstSlack < right.worstSlack - compareEpsilon) return false;
    if (left.totalNegativeSlack
        > right.totalNegativeSlack + compareEpsilon) return true;
    if (left.totalNegativeSlack
        < right.totalNegativeSlack - compareEpsilon) return false;
    return left.area < right.area - compareEpsilon;
}


size_t worstPathIndex(const SlackModel& model)
{
    size_t worst = 0;
    double worstSlack = std::numeric_limits<double>::infinity();
    for (size_t index = 0; index < model.setupSlack.size(); index++)
    {
        double slack = std::min(model.setupSlack[index], model.holdSlack[index]);
        if (slack < worstSlack)
        {
            worstSlack = slack;
            worst = index;
        }
    }
    return worst;
}

void collectExclusiveBuffers(Cell* launch, Cell* capture,
                             std::vector<std::string>& names)
{
    std::unordered_set<Cell*> launchAncestors;
    for (Cell* cell = launch; cell; cell = cell->parent)
        launchAncestors.insert(cell);
    Cell* common = capture;
    while (common && !launchAncestors.count(common))
        common = common->parent;

    std::unordered_set<std::string> seen;
    auto appendBranch = [&](Cell* endpoint) {
        for (Cell* cell = endpoint->parent;
             cell && cell != common; cell = cell->parent)
            if (cell->isBuffer() && seen.insert(cell->name).second)
                names.push_back(cell->name);
    };
    appendBranch(launch);
    appendBranch(capture);
}

// The capture DFF and every cell on its branch below the common ancestor with
// the launch: a buffer inserted above any of them delays the capture only.
void collectCaptureBranch(Cell* launch, Cell* capture, std::vector<Cell*>& cells)
{
    std::unordered_set<Cell*> launchAncestors;
    for (Cell* cell = launch; cell; cell = cell->parent)
        launchAncestors.insert(cell);
    for (Cell* cell = capture; cell && cell->parent && !launchAncestors.count(cell);
         cell = cell->parent)
        cells.push_back(cell);
}

// A NEW_BUF of type `into` above `cell` drives only `cell`: fanout 1.
bool insertDelta(const CellType* into, double delta[2], double& areaDelta)
{
    if (!into || into->maxFanout() < 1) return false;
    for (int corner = 0; corner < 2; corner++)
        delta[corner] = interpDelay(into->delays(Corner(corner)), 1, nullptr);
    areaDelta = into->area();
    return true;
}

bool retypeDelta(TimingEngine& engine, Buffer* buffer,
                 const CellType* into, double delta[2], double& areaDelta)
{
    const CellType* from = engine.lib->findCellType(buffer->type);
    int fanout = static_cast<int>(buffer->children.size());
    if (!from || !into || into->maxFanout() < fanout) return false;
    for (int corner = 0; corner < 2; corner++)
        delta[corner] =
            interpDelay(into->delays(Corner(corner)), fanout, nullptr)
            - interpDelay(from->delays(Corner(corner)), fanout, nullptr);
    areaDelta = into->area() - from->area();
    return true;
}

}  // namespace

TimingCleanupStats repairFinalTimingByRetype(TimingEngine& engine, const Deadline& deadline,
                                             double entryCostSeconds)
{
    TimingCleanupStats stats;

    // build() + forward() below is un-interruptible and scales with the design. Declining the pass
    // outright is strictly better than spending the last seconds on setup for moves that will never
    // be evaluated -- and it leaves those seconds to finalize, which needs a build+forward anyway.
    if (!deadline.fits(entryCostSeconds))
    {
        stats.timedOut = true;
        std::fprintf(stderr,
                     "[timing-cleanup] skipped: entry build+forward (~%.3fs) exceeds the %.3fs left\n",
                     entryCostSeconds, deadline.remaining());
        return stats;
    }

    const bool allowInsert = cleanupInsertEnabled();
    const size_t maxSinks = cleanupMaxSinks();
    auto tooWide = [&](const std::vector<int>& sinks) {
        return maxSinks && sinks.size() > maxSinks;
    };
    if (allowInsert) renumberInserted(*engine.tree);   // sets nextNewBuf
    engine.build();
    ForwardResult entry = engine.forward();
    stats.finalResult = entry;
    stats.hasFinalResult = true;
    CleanupScore current = scoreResult(engine, entry);
    stats.initialViolations = current.violations;

    if (current.violations == 0)
    {
        stats.finalViolations = 0;
        std::fprintf(stderr,
                     "[timing-cleanup] skipped: no setup/hold violations\n");
        return stats;
    }

    SlackModel model;
    model.reset(engine);
    Pending pending;
    pending.resize(model.sinkIndex.size());

    std::vector<std::string> availableTypes;
    for (const CellType* type : engine.bufLib)
        availableTypes.push_back(type->name);

    std::unordered_map<Cell*, std::vector<int>> sinkCache;
    auto sinksFor = [&](Cell* buffer) -> const std::vector<int>& {
        auto inserted = sinkCache.emplace(buffer, std::vector<int>{});
        if (inserted.second)
            collectSinks(buffer, model, inserted.first->second);
        return inserted.first->second;
    };
    const int maxMoves = cleanupMaxMoves();
    for (int move = 0; move < maxMoves && current.violations > 0; move++)
    {
        if (deadline.expired()) { stats.timedOut = true; break; }
        size_t pathIndex = worstPathIndex(model);
        const PathState& worstPath = engine.paths[pathIndex];
        std::string pathName = worstPath.path->name;
        std::vector<std::string> candidateBuffers;
        collectExclusiveBuffers(worstPath.launch->cell, worstPath.capture->cell,
                                candidateBuffers);

        Candidate best;
        bool found = false;
        // Score candidates within the sink limit first; only when none of them
        // improves, score the wide ones too (otherwise the greedy can stall).
        auto search = [&](bool capped)
        {
            for (const std::string& bufferName : candidateBuffers)
            {
                if (deadline.expired()) { stats.timedOut = true; break; }
                Cell* cell = engine.tree->findCell(bufferName);
                if (!cell || !cell->isBuffer()) continue;
                Buffer* buffer = static_cast<Buffer*>(cell);
                const std::vector<int>& sinks = sinksFor(buffer);
                if (sinks.empty() || (capped && tooWide(sinks))) continue;

                for (const std::string& typeName : availableTypes)
                {
                    if (deadline.expired()) { stats.timedOut = true; break; }
                    if (typeName == buffer->type) continue;
                    const CellType* type = engine.lib->findCellType(typeName);
                    double delta[2], areaDelta;
                    if (!retypeDelta(engine, buffer, type, delta, areaDelta))
                        continue;

                    pending.clear();
                    pending.add(sinks, delta);
                    model.evaluate(pending.touched,
                                   pending.deltaSS, pending.deltaFF);
                    if (deadline.expired()) { stats.timedOut = true; break; }
                    CleanupScore trial = trialScore(model, current, areaDelta);
                    stats.evaluatedCandidates++;
                    if (better(trial, current)
                        && (!found || better(trial, best.score)))
                    {
                        found = true;
                        best = {bufferName, typeName, nullptr, trial};
                    }
                }
                if (stats.timedOut) break;
            }

            if (!stats.timedOut && allowInsert)
            {
                std::vector<Cell*> branch;
                collectCaptureBranch(worstPath.launch->cell, worstPath.capture->cell, branch);
                for (Cell* cell : branch)
                {
                    if (deadline.expired()) { stats.timedOut = true; break; }
                    const std::vector<int>& sinks = sinksFor(cell);
                    if (sinks.empty() || (capped && tooWide(sinks))) continue;
                    for (const CellType* type : engine.bufLib)
                    {
                        double delta[2], areaDelta;
                        if (!insertDelta(type, delta, areaDelta)) continue;
                        pending.clear();
                        pending.add(sinks, delta);
                        model.evaluate(pending.touched, pending.deltaSS, pending.deltaFF);
                        CleanupScore trial = trialScore(model, current, areaDelta);
                        stats.evaluatedCandidates++;
                        if (better(trial, current) && (!found || better(trial, best.score)))
                        {
                            found = true;
                            best = {"", type->name, cell, trial};
                        }
                    }
                }
            }

        };
        search(true);
        if (!found && maxSinks && !stats.timedOut) search(false);

        if (stats.timedOut) break;
        if (!found) break;

        if (best.insertAbove)
        {
            Cell* target = best.insertAbove;
            const CellType* type = engine.lib->findCellType(best.typeName);
            double delta[2], areaDelta;
            insertDelta(type, delta, areaDelta);
            const std::vector<int>& sinks = sinksFor(target);
            pending.clear();
            pending.add(sinks, delta);
            model.evaluate(pending.touched, pending.deltaSS, pending.deltaFF);
            model.commit();
            engine.tree->SeriesInsert(target, 1, best.typeName);
            stats.hasFinalResult = false;
            current = best.score;
            stats.acceptedMoves++;
            stats.insertedBuffers++;
            std::fprintf(stderr,
                         "[timing-cleanup] move %d path=%s insert %s above %s "
                         "violations=%d worst=%+.6f negsum=%+.6f area=%.3f\n",
                         stats.acceptedMoves, pathName.c_str(), best.typeName.c_str(),
                         target->name.c_str(), current.violations, current.worstSlack,
                         current.totalNegativeSlack, current.area);
            continue;
        }

        Buffer* accepted = static_cast<Buffer*>(
            engine.tree->findCell(best.bufferName));
        const CellType* type = engine.lib->findCellType(best.typeName);
        double delta[2], areaDelta;
        retypeDelta(engine, accepted, type, delta, areaDelta);
        const std::vector<int>& sinks = sinksFor(accepted);
        pending.clear();
        pending.add(sinks, delta);
        if (deadline.expired()) { stats.timedOut = true; break; }
        model.evaluate(pending.touched, pending.deltaSS, pending.deltaFF);
        if (deadline.expired()) { stats.timedOut = true; break; }
        model.commit();

        stats.hasFinalResult = false;
        std::string oldType = accepted->type;
        accepted->type = best.typeName;
        engine.tree->nameToType[best.bufferName] = best.typeName;
        current = best.score;
        stats.acceptedMoves++;
        std::fprintf(stderr,
                     "[timing-cleanup] move %d path=%s buffer=%s %s->%s "
                     "violations=%d worst=%+.6f negsum=%+.6f area=%.3f\n",
                     stats.acceptedMoves, pathName.c_str(),
                     best.bufferName.c_str(), oldType.c_str(),
                     best.typeName.c_str(), current.violations,
                     current.worstSlack, current.totalNegativeSlack,
                     current.area);
    }

    if (!stats.timedOut && deadline.expired())
        stats.timedOut = true;

    // Default to the incremental model's view of where we ended up. It is all we have when there is
    // no room for a confirming forward -- and in that case finalize does the one authoritative
    // build+forward inside its own reserve, so paying for a second one here would be pure waste.
    stats.finalViolations = current.violations;
    stats.setupTNSDelta = model.setupTNS - entry.setupTNS;
    stats.setupWNSDelta = model.setupWNS - entry.setupWNS;
    stats.holdTNSDelta = model.holdTNS - entry.holdTNS;
    stats.holdWNSDelta = model.holdWNS - entry.holdWNS;
    stats.areaDelta = current.area - entry.area;

    if (!stats.timedOut)
    {
        ForwardResult final;
        bool haveFinal = stats.hasFinalResult;
        if (haveFinal)
        {
            final = stats.finalResult;
        }
        else if (deadline.fits(entryCostSeconds))
        {
            engine.build();
            final = engine.forward();
            stats.finalResult = final;
            stats.hasFinalResult = true;
            haveFinal = true;
        }
        if (haveFinal)
        {
            CleanupScore finalScore = scoreResult(engine, final);
            stats.finalViolations = finalScore.violations;
            stats.setupTNSDelta = final.setupTNS - entry.setupTNS;
            stats.setupWNSDelta = final.setupWNS - entry.setupWNS;
            stats.holdTNSDelta = final.holdTNS - entry.holdTNS;
            stats.holdWNSDelta = final.holdWNS - entry.holdWNS;
            stats.areaDelta = final.area - entry.area;
        }
    }
    std::fprintf(stderr,
                 "[timing-cleanup] accepted=%d (inserted %d) evaluated=%d violations=%d->%d "
                 "setup(TNS=%+.6f WNS=%+.6f) hold(TNS=%+.6f WNS=%+.6f) "
                 "area=%+.3f\n",
                 stats.acceptedMoves, stats.insertedBuffers, stats.evaluatedCandidates,
                 stats.initialViolations, stats.finalViolations,
                 stats.setupTNSDelta, stats.setupWNSDelta,
                 stats.holdTNSDelta, stats.holdWNSDelta, stats.areaDelta);
    return stats;
}
