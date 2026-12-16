#ifndef CHAIN_GREEDY_H
#define CHAIN_GREEDY_H
#include "time_budget.h"
#include "timing_engine.h"

// Bottom-up tree DP that recovers buffer area by factoring sibling private chains onto a shared
// spine, under a HARD per-path setup floor: no path may end below min(0, its slack at pass entry).
// Hold is assumed to hold -- it is measured and logged, never constrained.
//
// This is the never-worsen counterpart to factorSharedChains, which instead trades setup TNS for
// area whenever the weighted objective improves. The formulation follows Lillis et al. (JSSC 31(3)
// 1996) section V, "minimizing the area subject to timing constraints": each node carries a Pareto
// set of (areaSaved, qup, qdown) states, dominated states are dropped, and the chosen decisions are
// recovered by backtracking from the root.
//
//   shift(s)  -- signed change in clock arrival at sink s (+ = later)
//   up(s)     -- min over paths s LAUNCHES of theta*M_p        (how much LATER s may arrive)
//   down(s)   -- min over paths s CAPTURES of (1-theta)*M_p    (how much EARLIER s may arrive)
//               with M_p = max(0, slack_p); the theta split is what makes the pair sound, since
//               setup moves by (shift(capture) - shift(launch)) and budgeting both endpoints at
//               the full M_p would let a path lose 2*M_p.
//   qup(v)    -- min over sinks in T_v of (up(s)   - shift(s))
//   qdown(v)  -- min over sinks in T_v of (down(s) + shift(s))
//
// Every decision shifts a whole subtree uniformly, so a subtree collapses to that pair and the
// recursion is just `qup -= delta; qdown += delta` / `min` on merge.
//
// ORD-RESIDUE: only NEW_BUFs may occupy the shared spine; each chain's original buffers stay as a
// private residue, in original order, between that chain's spine tap and its terminal. This keeps
// every original's ancestor and descendant sets among originals bit-identical, which the contest
// requires (任何既有元件的前後關係須保持不變) but validateLegalClockTree does not check.
//
// Runs on a projected tree and leaves engine node states STALE, exactly like projectToLegalTree;
// call eng.build() before the next eng.forward(). The setup guarantee holds at pass exit and does
// NOT survive legalizeFanout(), which inserts buffers afterwards.
struct ChainGreedyStats
{
    int mergedGroups = 0;
    int removedBuffers = 0;
    int decisionNodes = 0;      // nodes that had >= 2 eligible chains to choose between
    int frozenNodes = 0;        // decision nodes where the budget admitted no merge at all
    int floorRejects = 0;       // plans the exact per-path check vetoed
    int parentResizes = 0;      // merges that also re-picked the parent's cell
    double areaSaved = 0.0;
    double setupTNSDelta = 0.0;
    double setupWNSDelta = 0.0;
    double holdTNSDelta = 0.0;  // logged only, never constrained
    double holdWNSDelta = 0.0;
    bool timedOut = false;
};

// entryCostSeconds: caller's estimate of this pass's un-interruptible entry cost (build + forward +
// SlackModel::reset). The pass declines to start at all when that does not fit in the deadline,
// rather than paying it and only then discovering it is out of time. 0 means "unknown, just start".
ChainGreedyStats recoverAreaByChainGreedy(TimingEngine& eng, const Deadline& deadline = Deadline(),
                                          double entryCostSeconds = 0.0);

#endif
