#ifndef TREE_EDIT_H
#define TREE_EDIT_H

#include "search_config.h"
#include "timing_engine.h"

#include <algorithm>
#include <string>
#include <unordered_map>
#include <vector>

// Shared machinery for passes that rewire the projected tree directly (chain_greedy, chain_tree_dp).
// Ported from the dp-area-recovery branch, where it was extracted from chain_factor.cpp so the
// merge passes agree on how slack is scored and, more importantly, so there is exactly one
// renumberInserted().

// Exact slack state, updated incrementally. A candidate only shifts the arrival of the sinks
// under one parent, so it can be scored by touching just the paths incident to those sinks:
//   TNS  -- exact, sum of min(0,slack) changes over the affected paths;
//   WNS  -- exact, min over the affected paths' new slacks and the still-negative others
//           (`negSetup`/`negHold` are a superset of the negative paths, scanned by value).
struct SlackModel
{
    struct Ends { int launch, capture; };

    std::vector<Ends> ends;
    std::vector<double> setupSlack, holdSlack;
    std::vector<std::vector<int>> incident;     // sink slot -> incident path indices
    std::unordered_map<Cell*, int> sinkIndex;

    double setupTNS = 0, holdTNS = 0, setupWNS = 0, holdWNS = 0;
    std::vector<int> negSetup, negHold;

    // Weights for evaluate()'s scalar return. BOTH area-recovery passes ignore that return value --
    // they gate on the exact per-path floor instead -- so these only matter to a caller that wants
    // to trade timing for area, which is the one pass (chain_factor) not ported here.
    //
    // dp-area-recovery read these straight off the engine's wSetupTNS/wSetupWNS/wHoldTNS/wHoldWNS.
    // This branch's engine states its objective as a smooth LSE over negative slacks instead
    // (wSetupLse/wHoldLse), which is a soft TNS: it sums violations and ignores positive slack. So
    // the LSE weights map onto the TNS terms, and the WNS terms stay at zero.
    double wSetupTNS = 0, wSetupWNS = 0, wHoldTNS = 0, wHoldWNS = 0;

    std::vector<int> stamp, affected;
    int stampId = 0;
    std::vector<double> nextSetup, nextHold;    // parallel to `affected`, last evaluation
    double dSetupTNS = 0, dHoldTNS = 0, nextSetupWNS = 0, nextHoldWNS = 0;

    void reset(const TimingEngine& eng)
    {
        wSetupTNS = eng.wSetupLse; wSetupWNS = 0.0;
        wHoldTNS = eng.wHoldLse;   wHoldWNS = 0.0;

        sinkIndex.clear(); ends.clear(); setupSlack.clear(); holdSlack.clear();
        ends.reserve(eng.paths.size());
        auto slotOf = [&](Cell* cell)
        {
            auto found = sinkIndex.find(cell);
            if (found != sinkIndex.end()) return found->second;
            int slot = static_cast<int>(sinkIndex.size());
            sinkIndex.emplace(cell, slot);
            return slot;
        };
        for (const PathState& path : eng.paths)
        {
            ends.push_back({slotOf(path.launch->cell), slotOf(path.capture->cell)});
            setupSlack.push_back(path.setupSlack);
            holdSlack.push_back(path.holdSlack);
        }

        incident.assign(sinkIndex.size(), {});
        setupTNS = holdTNS = setupWNS = holdWNS = 0.0;
        negSetup.clear(); negHold.clear();
        for (size_t path = 0; path < ends.size(); path++)
        {
            incident[ends[path].launch].push_back(static_cast<int>(path));
            if (ends[path].capture != ends[path].launch)
                incident[ends[path].capture].push_back(static_cast<int>(path));
            if (setupSlack[path] < 0)
            {
                setupTNS += setupSlack[path];
                setupWNS = std::min(setupWNS, setupSlack[path]);
                negSetup.push_back(static_cast<int>(path));
            }
            if (holdSlack[path] < 0)
            {
                holdTNS += holdSlack[path];
                holdWNS = std::min(holdWNS, holdSlack[path]);
                negHold.push_back(static_cast<int>(path));
            }
        }
        stamp.assign(ends.size(), 0); stampId = 0;
    }

    int indexOf(Cell* cell) const
    {
        auto found = sinkIndex.find(cell);
        return found == sinkIndex.end() ? -1 : found->second;
    }

    // Weighted objective change of shifting the touched sinks by (deltaSS, deltaFF).
    double evaluate(const std::vector<int>& touched,
                    const std::vector<double>& deltaSS,
                    const std::vector<double>& deltaFF)
    {
        stampId++;
        affected.clear();
        for (int sink : touched)
            for (int path : incident[sink])
                if (stamp[path] != stampId) { stamp[path] = stampId; affected.push_back(path); }

        nextSetup.resize(affected.size()); nextHold.resize(affected.size());
        dSetupTNS = dHoldTNS = 0.0;
        nextSetupWNS = nextHoldWNS = 0.0;
        for (size_t i = 0; i < affected.size(); i++)
        {
            int path = affected[i];
            const Ends& e = ends[path];
            double setup = setupSlack[path] + (deltaSS[e.capture] - deltaSS[e.launch]);
            double hold  = holdSlack[path]  - (deltaFF[e.capture] - deltaFF[e.launch]);
            nextSetup[i] = setup; nextHold[i] = hold;
            dSetupTNS += std::min(0.0, setup) - std::min(0.0, setupSlack[path]);
            dHoldTNS  += std::min(0.0, hold)  - std::min(0.0, holdSlack[path]);
            nextSetupWNS = std::min(nextSetupWNS, setup);
            nextHoldWNS  = std::min(nextHoldWNS, hold);
        }
        for (int path : negSetup)
            if (stamp[path] != stampId) nextSetupWNS = std::min(nextSetupWNS, setupSlack[path]);
        for (int path : negHold)
            if (stamp[path] != stampId) nextHoldWNS = std::min(nextHoldWNS, holdSlack[path]);

        return wSetupTNS * dSetupTNS + wSetupWNS * (nextSetupWNS - setupWNS)
             + wHoldTNS * dHoldTNS  + wHoldWNS * (nextHoldWNS - holdWNS);
    }

    // Make the last evaluate() the new state.
    void commit()
    {
        for (size_t i = 0; i < affected.size(); i++)
        {
            int path = affected[i];
            if (setupSlack[path] >= 0 && nextSetup[i] < 0) negSetup.push_back(path);
            if (holdSlack[path] >= 0 && nextHold[i] < 0) negHold.push_back(path);
            setupSlack[path] = nextSetup[i];
            holdSlack[path] = nextHold[i];
        }
        setupTNS += dSetupTNS; holdTNS += dHoldTNS;
        setupWNS = nextSetupWNS; holdWNS = nextHoldWNS;
        compact(negSetup, setupSlack);
        compact(negHold, holdSlack);
    }

    static void compact(std::vector<int>& negative, const std::vector<double>& slack)
    {
        if (negative.size() < 4096) return;
        negative.erase(std::remove_if(negative.begin(), negative.end(),
                           [&](int path) { return slack[path] >= 0; }),
                       negative.end());
    }
};

// Dense per-sink arrival shift plus the list of sinks it touches, reused across candidates.
struct Pending
{
    std::vector<double> deltaSS, deltaFF;
    std::vector<char> marked;
    std::vector<int> touched;

    void resize(size_t sinks)
    {
        deltaSS.assign(sinks, 0.0); deltaFF.assign(sinks, 0.0);
        marked.assign(sinks, 0); touched.clear();
    }
    void add(const std::vector<int>& sinks, const double delta[2])
    {
        for (int sink : sinks)
        {
            if (!marked[sink]) { marked[sink] = 1; touched.push_back(sink); }
            deltaSS[sink] += delta[0]; deltaFF[sink] += delta[1];
        }
    }
    void clear()
    {
        for (int sink : touched) { deltaSS[sink] = deltaFF[sink] = 0.0; marked[sink] = 0; }
        touched.clear();
    }
};

// -- shared chain / spine machinery (chain_greedy, chain_tree_dp) ------------------------------------
//
// ORD-RESIDUE lives here, in ONE copy, because both merge passes depend on it for legality: only
// NEW_BUFs may be pooled onto a shared spine, and each chain's original buffers stay as a private
// residue -- in their original order -- between that chain's tap and its terminal. Duplicating this
// would let the two passes drift apart on the rule that keeps the output legal at all.

constexpr int kMaxSpineDepth = 64;

// A private delay line under one parent, split by ORD-RESIDUE.
struct SpineChain
{
    std::vector<Cell*> newBufs;     // inserted, top-down -- absorbed into the spine
    std::vector<Cell*> origs;       // original, top-down -- private residue, order preserved
    Cell* head = nullptr;           // the child of the parent to detach
    Cell* terminal = nullptr;       // first cell below that is not a fanout-1 buffer
    int n = 0;                      // newBufs.size(): this chain's spine depth and tap level + 1
    double newArea = 0.0;           // area of the NEW_BUFs only
    double newDelay[2] = {0.0, 0.0};// their delay at fanout 1, per corner -- what a merge replaces
    std::vector<int> sinks;         // sink slots under `terminal`
};

// One spine shared by the chains in `members`.
struct SpineBlock
{
    unsigned members = 0;
    const CellType* spine = nullptr;
    int depth = 0;
    double areaSaved = 0.0;
    double delta[2][SearchConfig::chainMergeMaxChains] = {};   // per corner, by member order
};

bool isChainLink(const Cell* cell);

// Every maximal same-type fanout-1 chain under `parent`, longest first, capped at chainMergeMaxChains.
void collectSpineChains(TimingEngine& eng, const SlackModel& model, Cell* parent,
                        std::vector<SpineChain>& out);

// Score one (subset, spine cell) pair. False if the spine cannot be built (fanout, depth, or it
// would remove nothing).
bool spineBlockOutcome(const std::vector<SpineChain>& chains, unsigned sub, const CellType* spine,
                       SpineBlock& out);

// A whole plan for one parent: disjoint spines, plus the parent's own fanout drop.
struct SpinePlan
{
    std::vector<SpineBlock> blocks;
    int drop = 0;
    double areaSaved = 0.0;
};

// Every way to carve this parent's chains into disjoint spines, each spine over every library cell.
// Chains left out of every block simply stay where they are. Exhaustive: at the measured maximum of
// 5 chains the whole lattice is 3^5 submask steps, so it is free. Sorted by areaSaved descending.
//
// Both merge passes generate candidates with this, so an A/B between them compares SELECTION only.
void enumerateSpinePlans(const std::vector<SpineChain>& chains, TimingEngine& eng,
                         std::vector<SpinePlan>& out);

// Rewire one block; returns the NEW_BUFs it leaves unused (callers hand these to dropCells).
std::vector<Cell*> applySpineBlock(TimingEngine& eng, Cell* parent,
                                   const std::vector<SpineChain>& chains, const SpineBlock& block);

// The parent's delay change from losing `drop` fanout and optionally switching to `into`. Root and
// DFFs have n == 0 in the engine, so their delay is identically zero and a fanout drop there shifts
// nothing -- the root is the highest-fanout node in the tree, so this guard matters.
bool parentFanoutDelta(TimingEngine& eng, Cell* parent, int drop, const CellType* into,
                       double delta[2], double& areaDelta);

// Only NEW_BUFs may be deleted (legality rule (a)).
bool isInserted(const Cell* cell);

// DFF slots (SlackModel sink indices) under `root`; sinks on no path are dropped.
void collectSinks(Cell* root, const SlackModel& model, std::vector<int>& out);

void dropCells(ClockTree& tree, const std::vector<Cell*>& dead);

// Deletions leave gaps in the NEW_BUF_<k> numbering, which legality rule (c) forbids.
void renumberInserted(ClockTree& tree);

#endif
