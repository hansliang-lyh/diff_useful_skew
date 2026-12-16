#pragma once

// Tuning knobs for the heuristic post-passes, collected here instead of scattered as local
// constants so they can be found and swept from one place.
//
// Ported from the dp-area-recovery branch, trimmed to the knobs the two area-recovery passes
// actually read. That branch's file also carries epoch/optimizer/jitter knobs for a pipeline this
// branch does not have; those were deliberately left behind rather than added as dead constants.
namespace SearchConfig
{

// -- Chain-greedy area recovery (heuristic/chain_greedy.cpp) --
// Per-parent greedy sweep: decide one parent at a time and commit immediately.
constexpr bool chainGreedyEnabled = true;
// Per-path floor. 0.0 = never worsen any path. Set to 1.0 to floor at the entry WNS instead, which
// admits considerably more merges at the cost of the never-worsen guarantee.
constexpr double chainGreedyFloorAtWNS = 0.0;
// Ceiling on exact per-path checks per parent. Candidates are tried best-area first, so this only
// bites when many good plans in a row are vetoed.
constexpr int chainGreedyMaxTrials = 64;

// -- Global tree DP area recovery (heuristic/chain_tree_dp.cpp) --
// Takes precedence over chainGreedyEnabled. A bottom-up Pareto DP over (areaSaved, qup, qdown)
// instead of chain_greedy's per-parent sweep: every merge site in the tree is decided together.
constexpr bool chainTreeDpEnabled = false;
// How each path's margin M_p = max(0, slack_p) is split between its two endpoints. The launch may
// arrive up to theta*M_p LATER and the capture up to (1-theta)*M_p EARLIER, so a path can lose at
// most M_p however both ends move -- sound for any theta in [0,1]. 0.5 is the even split.
constexpr double chainTreeDpTheta = 0.5;
// Pareto set cap per node. Over this, states are subsampled by uniform stride over area-descending
// order: keeping the top K by area would keep exactly the tight-budget states most likely to be
// infeasible at the root, and drop the safe ones.
constexpr int chainTreeDpMaxStates = 1024;
// Budget quantum for epsilon-domination, ns. Budgets are FLOORED onto this grid, so a state that
// looks feasible after quantizing really is feasible.
constexpr double chainTreeDpEps = 5e-5;
// Extra heuristic cap on the slack debt a partial state may carry, ns. SUPERSEDED -- leave at 0.
// It existed because there was no exact early prune, and without something the Pareto cap filled
// with unrecoverable high-area states and the DP returned zero merges. The qup + qdown >= 0
// invariant (chain_tree_dp.h) now does that job exactly. Nonzero values only throw away completable
// states.
constexpr double chainTreeDpDebtCeiling = 0.0;
// Derive up(s) from U(s), a structural bound on how far a sink can actually move LATER, instead of
// reserving theta*M_p of every path margin. Sound either way. MEASURED WORSE on dp-area-recovery,
// kept gated because the reason is worth not rediscovering:
//
// The idea is that merges drop the parent's fanout, making it FASTER, so sinks move earlier and the
// up direction is barely used -- reserve a small U instead of half of every margin. The mechanism
// does work: with upward options dropped, `down` median rises and most sinks become provably
// immovable. It still loses, badly, for two reasons that pull in opposite directions. Keep the
// upward options and U grows LARGER than theta*M, because a parent retyped to a slower cell gives a
// big positive delta0; `down` gets squeezed. Drop them and U collapses to 0, but so does `up`, and
// the parent upsize was the single highest-value option. theta = 0.5 sits between those failures.
constexpr bool chainTreeDpUseShiftBound = false;

// -- Shared chain/spine machinery (heuristic/tree_edit.cpp) --
// Most chains under one parent to consider. Measured max in the five testcases is 4.
constexpr int chainMergeMaxChains = 5;
// Re-pick the parent's own cell as part of the move. A merge drops the parent's fanout, so the
// parent gets FASTER, and speeding a subtree eats the slack of every path captured inside it --
// measured at |delta0| ~0.019 ns against ~0.009 ns of margin, which is what vetoes most plans.
// Downsizing the parent pulls delta0 back toward zero and saves area doing it.
constexpr bool chainMergeRetypeParent = true;
// Require every chain sharing a spine to have the same buffer type. The spine is retyped anyway,
// so this only restricts which chains may group.
constexpr bool chainMergeSameTypeGroups = false;

}  // namespace SearchConfig
