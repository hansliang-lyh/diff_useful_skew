#ifndef CHAIN_TREE_DP_H
#define CHAIN_TREE_DP_H
#include "time_budget.h"
#include "timing_engine.h"

// GLOBAL bottom-up tree DP for buffer-area recovery, under a HARD per-path setup floor: no path may
// end below min(0, its slack at pass entry). Hold is assumed to hold -- measured and logged, never
// constrained. Follows Lillis et al. (JSSC 31(3) 1996) section V, "minimizing the area subject to
// timing constraints": per-node Pareto solution sets, domination pruning, decisions recovered by
// backtracking from the root.
//
// This is the DP counterpart to recoverAreaByChainGreedy, which decides one parent at a time and
// commits immediately. Both draw candidates from the SAME generator (enumerateSpinePlans in
// tree_edit.h), so an A/B between them compares selection strategy and nothing else.
//
//   shift(s)  -- signed change in clock arrival at sink s (+ = later)
//   M_p       -- max(0, setupSlack_p): what path p may give away; 0 freezes an already-violating one
//   up(s)     -- min over paths s LAUNCHES  of  theta*M_p        (how much LATER s may arrive)
//   down(s)   -- min over paths s CAPTURES  of (1-theta)*M_p     (how much EARLIER s may arrive)
//   qup(v)    -- min over sinks in T_v of (up(s)   - shift(s))   } the DP state: room LEFT for an
//   qdown(v)  -- min over sinks in T_v of (down(s) + shift(s))   } ancestor to shift all of T_v
//
// setup moves by (shift(capture) - shift(launch)), so budgeting BOTH endpoints at the full M_p
// would let one path lose 2*M_p. The theta split is what makes the pair sound: adding the two
// inequalities recovers shift(cap) - shift(launch) >= -M_p for any theta in [0,1]. It is a
// conservative relaxation -- it can reject a legal move, never accept an illegal one.
//
// Every decision shifts a whole subtree UNIFORMLY, so a subtree collapses to that pair and the
// recursion is exactly `qup -= delta; qdown += delta` on shift and `min` on fold. A state is
// feasible iff qup >= 0 && qdown >= 0, but an overdrawn state is not dead on the spot: an ancestor
// applying a negative delta refunds qup.
//
// What IS decidable on the spot is the sum. `qup + qdown` is invariant under every shift -- one
// delta moves the pair in opposite directions by the same amount -- and folding takes the min of
// each, which can only lower it. Feasibility at the root needs both >= 0, hence sum >= 0. So the
// moment the sum goes negative the state can never be completed, whatever happens above it: the two
// budgets have been driven past each other, one sink below needing to move later and another
// earlier by more than the slack between them, which no uniform shift can satisfy. Dropping those
// during the fold, before they are ever stored, is exact and is what keeps the state sets sparse --
// on tc4 it cuts the decision trail from 2.3M entries to 264k and the runtime by half, while
// slightly IMPROVING the result, because it replaces a lossy heuristic cap that was doing the same
// job badly.
//
// ORD-RESIDUE (tree_edit.h) decides which cells may form a spine: only NEW_BUFs, with each chain's
// originals left as a private residue in their original order. That keeps every original's ancestor
// and descendant sets among originals bit-identical, which the contest requires
// (任何既有元件的前後關係須保持不變) but validateLegalClockTree does not check.
//
// Runs on a projected tree and leaves engine node states STALE, exactly like projectToLegalTree;
// call eng.build() before the next eng.forward(). The setup guarantee holds at pass exit and does
// NOT survive legalizeFanout(), which inserts buffers afterwards.
struct ChainTreeDPStats
{
    int decisionNodes = 0;      // nodes with >= 2 eligible chains
    int chosenNodes = 0;        // decision nodes the DP actually merged at
    int mergedGroups = 0;       // spines built
    int removedBuffers = 0;
    int parentResizes = 0;
    int prunedStates = 0;       // states dropped by domination / the K cap
    int peakStates = 0;         // largest Pareto set at any one node
    int verifyRejects = 0;      // decisions the exact replay vetoed -- MUST be 0; a hit is a bug
    double areaSaved = 0.0;
    double setupTNSDelta = 0.0;
    double setupWNSDelta = 0.0;
    double holdTNSDelta = 0.0;  // logged only, never constrained
    double holdWNSDelta = 0.0;
    bool timedOut = false;
};

// entryCostSeconds: see recoverAreaByChainGreedy -- the pass declines to start when its
// un-interruptible entry build + forward does not fit. 0 means "unknown, just start".
ChainTreeDPStats recoverAreaByChainTreeDP(TimingEngine& eng, const Deadline& deadline = Deadline(),
                                          double entryCostSeconds = 0.0);

#endif
