#include "chain_tree_dp.h"

#include "search_config.h"
#include "tree_edit.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace {

// A finite sentinel, not infinity: `min`/`+-` on inf would produce NaN the moment a sink sits on no
// path. Any value far above the largest real budget works.
constexpr double kBig = 1e6;

struct State
{
    double areaSaved = 0.0;
    double qup = kBig;      // min over T_v of (up(s)   - shift(s))
    double qdown = kBig;    // min over T_v of (down(s) + shift(s))
    int32_t back = -1;      // arena index, -1 = nothing was decided in this subtree
};

// The decision trail. A fold entry joins two subtrees; a decide entry records that `option` was
// taken at `site`, on top of the subtree state `a`.
struct Back
{
    int32_t a = -1, b = -1;
    int32_t site = -1, option = -1;
};

// One complete decision available at one node: a set of spines plus the parent cell to wear.
struct Option
{
    const SpinePlan* plan = nullptr;
    const CellType* parentType = nullptr;   // nullptr = keep the parent's own cell
    double areaSaved = 0.0;                 // spines plus the parent's resize
    double delta0 = 0.0;                    // SS shift applied to EVERY sink under the parent
    double delta0FF = 0.0;
};

struct Site
{
    Cell* parent = nullptr;
    std::vector<SpineChain> chains;
    std::vector<SpinePlan> plans;
    std::vector<Option> options;
    std::vector<int> parentSinks;   // every sink under `parent`: who delta0 lands on
};

using StateSet = std::vector<State>;

// Candidates before they earn an arena slot -- allocating a Back for every product term and then
// pruning 90% of them is what makes a naive version run out of memory.
struct Cand
{
    double areaSaved, qup, qdown;
    int32_t a, b, site, option;
};

struct Arena
{
    std::vector<Back> nodes;
    int32_t add(int32_t a, int32_t b, int32_t site, int32_t option)
    {
        if (a < 0 && b < 0 && site < 0) return -1;      // nothing decided: keep the trail empty
        nodes.push_back({a, b, site, option});
        return static_cast<int32_t>(nodes.size()) - 1;
    }
};

double envDouble(const char* name, double fallback)
{
    const char* text = std::getenv(name);
    return text ? std::atof(text) : fallback;
}

// Sweepable so the cap / debt ceiling can be explored without a rebuild per point.
double tuneEps()   { return envDouble("TDP_EPS",  SearchConfig::chainTreeDpEps); }
int    tuneCap()   { return (int)envDouble("TDP_K", SearchConfig::chainTreeDpMaxStates); }
double tuneDebt()  { return envDouble("TDP_DEBT", SearchConfig::chainTreeDpDebtCeiling); }

// How much a state at this node can still be refunded by decisions at or above it. An overdrawn
// state is NOT dead on the spot: qup -= delta, so an ancestor whose delta is negative pays qup back
// (and a positive one pays qdown back). Past this bound it can never be completed, and dropping it
// there is exact -- no feasible solution is lost.
struct Refund { double up = 0.0, down = 0.0; };

// A state is dead iff no future can rescue it. Two exact tests, and the first is the strong one:
//
//   qup + qdown is INVARIANT under every shift. A decision above this node moves the whole subtree
//   by one delta, and qup -= delta while qdown += delta -- so the sum never changes, no matter how
//   many decisions are stacked above. Folding with a sibling takes the min of each, which can only
//   lower it. At the root feasibility needs qup >= 0 and qdown >= 0, hence sum >= 0. So once the sum
//   goes negative the state can never be completed, and that is decidable on the spot with no
//   lookahead at all. The two budgets have simply been driven past each other: the subtree contains
//   one sink that must move later and another that must move earlier, by more than the slack
//   between them, and a uniform shift cannot satisfy both.
//
//   The second test catches the rest: even with the sum still positive, the shift needed to
//   rebalance has to be available from the decisions that remain above.
bool unrecoverable(double qup, double qdown, const Refund& refund)
{
    if (qup < kBig && qdown < kBig && qup + qdown < 0.0) return true;
    return qup + refund.up < 0.0 || qdown + refund.down < 0.0;
}

// Pareto-minimise: drop every state another state beats on all three of (area, qup, qdown), then
// cap the survivors. Budgets are FLOORED onto the epsilon grid first, so a state that looks
// feasible after quantising really is feasible.
void prune(std::vector<Cand>& cands, ChainTreeDPStats& stats, const Refund& refund)
{
    const double eps = tuneEps();
    const int cap = tuneCap();
    const double debt = tuneDebt();
    const size_t before = cands.size();

    for (Cand& c : cands)
    {
        if (c.qup < kBig) c.qup = std::floor(c.qup / eps) * eps;
        if (c.qdown < kBig) c.qdown = std::floor(c.qdown / eps) * eps;
    }
    // Exact: these cannot be completed no matter what happens above.
    cands.erase(std::remove_if(cands.begin(), cands.end(), [&](const Cand& c)
                { return unrecoverable(c.qup, c.qdown, refund); }), cands.end());
    // Optional extra squeeze on top, heuristic and lossy. Left at 0 (off) since the exact bound
    // above subsumes what it was doing.
    if (debt > 0.0)
        cands.erase(std::remove_if(cands.begin(), cands.end(), [&](const Cand& c)
                    { return c.qup < -debt || c.qdown < -debt; }), cands.end());
    std::sort(cands.begin(), cands.end(), [](const Cand& l, const Cand& r)
    {
        if (l.areaSaved != r.areaSaved) return l.areaSaved > r.areaSaved;
        if (l.qup != r.qup) return l.qup > r.qup;
        return l.qdown > r.qdown;
    });

    // Sorted by area descending, so anything kept earlier already has >= area: a candidate dies iff
    // some survivor also has >= qup and >= qdown.
    std::vector<Cand> kept;
    for (const Cand& c : cands)
    {
        bool dominated = false;
        for (const Cand& k : kept)
            if (k.qup >= c.qup && k.qdown >= c.qdown) { dominated = true; break; }
        if (!dominated) kept.push_back(c);
    }

    // Uniform stride, never the top K: the highest-area states carry the tightest budgets and are
    // the ones most likely to be infeasible at the root, so keeping only those throws away every
    // fallback. First and last are pinned -- last is the safest state we have.
    if (static_cast<int>(kept.size()) > cap)
    {
        std::vector<Cand> thin;
        thin.reserve(cap);
        const double stride = static_cast<double>(kept.size() - 1) / (cap - 1);
        for (int i = 0; i < cap; i++)
            thin.push_back(kept[static_cast<size_t>(std::llround(i * stride))]);
        thin.erase(std::unique(thin.begin(), thin.end(), [](const Cand& l, const Cand& r)
                   { return l.areaSaved == r.areaSaved && l.qup == r.qup && l.qdown == r.qdown; }),
                   thin.end());
        kept.swap(thin);
    }

    stats.prunedStates += static_cast<int>(before - kept.size());
    stats.peakStates = std::max(stats.peakStates, static_cast<int>(kept.size()));
    cands.swap(kept);
}

void materialise(std::vector<Cand>& cands, Arena& arena, StateSet& out)
{
    out.clear();
    out.reserve(cands.size());
    for (const Cand& c : cands)
        out.push_back({c.areaSaved, c.qup, c.qdown, arena.add(c.a, c.b, c.site, c.option)});
}

// acc <- acc (x) other. Area adds; both budgets take the min, because whatever an ancestor does to
// this node it does to every sink under it, so only the tightest sink is ever observable.
//
// The product is filtered AS IT IS BUILT, not afterwards. Two levels of it, both exact:
//   * a whole operand is skipped if it is already unrecoverable -- `min` only ever lowers a budget,
//     so every product term involving it is unrecoverable too;
//   * each surviving term is tested before it is stored.
// Nothing dead is ever allocated, and no arena slot is spent on a state that cannot reach the root.
void foldInto(StateSet& acc, const StateSet& other, Arena& arena, ChainTreeDPStats& stats,
              const Refund& refund)
{
    std::vector<Cand> cands;
    size_t liveOther = 0;
    for (const State& r : other) liveOther += !unrecoverable(r.qup, r.qdown, refund);
    cands.reserve(acc.size() * liveOther);

    for (const State& l : acc)
    {
        if (unrecoverable(l.qup, l.qdown, refund)) { stats.prunedStates++; continue; }
        for (const State& r : other)
        {
            if (unrecoverable(r.qup, r.qdown, refund)) continue;
            const double qup = std::min(l.qup, r.qup), qdown = std::min(l.qdown, r.qdown);
            if (unrecoverable(qup, qdown, refund)) { stats.prunedStates++; continue; }
            cands.push_back({l.areaSaved + r.areaSaved, qup, qdown, l.back, r.back, -1, -1});
        }
    }
    prune(cands, stats, refund);
    materialise(cands, arena, acc);
}

}   // namespace

ChainTreeDPStats recoverAreaByChainTreeDP(TimingEngine& eng, const Deadline& deadline,
                                          double entryCostSeconds)
{
    ChainTreeDPStats stats;
    SlackModel model;
    Pending pending;

    // See recoverAreaByChainGreedy: the entry below is un-interruptible and scales with the design,
    // so declining the pass beats spending the last seconds on setup for a DP that cannot run.
    if (!deadline.fits(entryCostSeconds))
    {
        stats.timedOut = true;
        std::fprintf(stderr,
                     "[chaintreedp] skipped: entry build+forward (~%.3fs) exceeds the %.3fs left\n",
                     entryCostSeconds, deadline.remaining());
        return stats;
    }

    eng.build();                    // fresh states and paths after the projection above us
    ForwardResult before = eng.forward();
    model.reset(eng);
    pending.resize(model.sinkIndex.size());

    const double entrySetupTNS = model.setupTNS, entrySetupWNS = model.setupWNS;
    const double entryHoldTNS = model.holdTNS, entryHoldWNS = model.holdWNS;

    // The floor, frozen at pass entry. model.setupSlack MOVES as decisions commit, so reading the
    // floor off it later is wrong in both directions -- a path that improved would get an
    // incorrectly tight floor, and one that degraded an incorrectly loose one.
    std::vector<double> floorSetup(model.setupSlack.size());
    for (size_t path = 0; path < floorSetup.size(); path++)
        floorSetup[path] = std::min(0.0, model.setupSlack[path]);

    // -- post-order over the projected tree ------------------------------------------------------
    // Reverse pre-order is a valid post-order: every child is emitted before its parent. Recursion
    // is avoided on purpose; these trees run deep and test_legalize already budgets depth 64.
    std::vector<Cell*> order;
    order.reserve(eng.tree->cells.size());
    {
        std::vector<Cell*> stack{eng.tree->root};
        while (!stack.empty())
        {
            Cell* cell = stack.back(); stack.pop_back();
            if (!cell) continue;
            order.push_back(cell);
            for (Cell* child : cell->children) stack.push_back(child);
        }
        std::reverse(order.begin(), order.end());
    }
    std::unordered_map<Cell*, int> slotOf;
    slotOf.reserve(order.size() * 2);
    for (size_t i = 0; i < order.size(); i++) slotOf.emplace(order[i], static_cast<int>(i));

    const double theta = envDouble("TDP_THETA", SearchConfig::chainTreeDpTheta);
    const bool useShiftBound = envDouble("TDP_SHIFTBOUND",
                                         SearchConfig::chainTreeDpUseShiftBound ? 1.0 : 0.0) != 0.0;
    // Under the shift bound, an option that moves a subtree LATER is what inflates U(s) and so
    // starves every capture below it. Retypes that merely pull delta0 back toward 0 survive.
    const bool dropUpwardOptions =
        useShiftBound && envDouble("TDP_DROPUP", 1.0) != 0.0;

    // -- pass 1: every merge site, with its full option list -------------------------------------
    // Built BEFORE the budgets, because bounding how far a sink can actually move means knowing
    // which decisions sit above it and what they could do.
    std::vector<Site> sites;
    std::vector<int> siteAt(order.size(), -1);
    {
        std::vector<SpineChain> chains;
        for (size_t index = 0; index < order.size(); index++)
        {
            if (deadline.expired()) { stats.timedOut = true; break; }
            Cell* cell = order[index];
            if (cell->isDFF()) continue;
            collectSpineChains(eng, model, cell, chains);
            if (chains.size() < 2) continue;

            siteAt[index] = static_cast<int>(sites.size());
            sites.emplace_back();
            Site& site = sites.back();
            site.parent = cell;
            site.chains = chains;
            collectSinks(cell, model, site.parentSinks);
            enumerateSpinePlans(site.chains, eng, site.plans);

            // Every (plan, parent cell) pair that is buildable, plus the do-nothing option.
            site.options.push_back(Option{});  // index 0: merge nothing, keep the parent's cell
            for (const SpinePlan& plan : site.plans)
            {
                double delta0[2], parentArea;
                if (parentFanoutDelta(eng, cell, plan.drop, nullptr, delta0, parentArea)
                    && (!dropUpwardOptions || delta0[0] <= 0.0))
                    site.options.push_back({&plan, nullptr, plan.areaSaved, delta0[0], delta0[1]});
                if (!SearchConfig::chainMergeRetypeParent || !cell->isBuffer()) continue;
                for (const CellType* into : eng.bufLib)
                    if (parentFanoutDelta(eng, cell, plan.drop, into, delta0, parentArea)
                        && (!dropUpwardOptions || delta0[0] <= 0.0))
                        site.options.push_back({&plan, into, plan.areaSaved + parentArea,
                                                delta0[0], delta0[1]});
            }
        }
        stats.decisionNodes = static_cast<int>(sites.size());
    }
    if (stats.timedOut) return stats;

    // -- pass 2: U(s), how much LATER sink s could possibly end up arriving ----------------------
    // Not a budget we allocate -- a fact about the tree. Every decision above s takes its most
    // upward option at once; a real solution takes one option per site, so the true shift is <= U.
    // Option 0 is do-nothing (delta0 == 0), so U >= 0 always.
    std::vector<double> shiftUp(model.sinkIndex.size(), 0.0);
    for (const Site& site : sites)
    {
        if (deadline.expired()) { stats.timedOut = true; break; }
        double base = 0.0;                              // best delta0 over all options
        for (const Option& option : site.options) base = std::max(base, option.delta0);
        for (int sink : site.parentSinks) shiftUp[sink] += base;

        for (size_t i = 0; i < site.chains.size(); i++)
        {
            double best = base;                         // plus this chain's own spine shift
            for (const Option& option : site.options)
            {
                if (!option.plan) continue;
                for (const SpineBlock& block : option.plan->blocks)
                {
                    if (!(block.members >> i & 1u)) continue;
                    const int member = __builtin_popcount(block.members & ((1u << i) - 1u));
                    best = std::max(best, option.delta0 + block.delta[0][member]);
                }
            }
            if (best > base)
                for (int sink : site.chains[i].sinks) shiftUp[sink] += best - base;
        }
    }

    if (stats.timedOut) return stats;   // nothing applied yet, so bailing here leaves the tree intact

    // -- pass 3: per-sink budgets ----------------------------------------------------------------
    // Soundness needs exactly one thing per path: down(capture) + up(launch) <= M_p, with
    // M_p = max(0, slack_p). theta satisfies it by splitting proportionally, which reserves half of
    // EVERY margin against a far-endpoint move it never measures. Instead reserve what the far
    // endpoint can actually do: up(s) = min(U(s), tightest margin s launches), then hand the
    // capture side everything left over. Strictly tighter than theta wherever U < theta*M -- and U
    // is small because a merge drops the parent's fanout, which makes it FASTER, so merges push
    // sinks earlier and the upward direction is barely used at all.
    std::vector<double> up(model.sinkIndex.size(), kBig), down(model.sinkIndex.size(), kBig);
    if (useShiftBound)
    {
        for (size_t path = 0; path < model.ends.size(); path++)
        {
            const SlackModel::Ends& e = model.ends[path];
            if (e.launch == e.capture) continue;
            up[e.launch] = std::min(up[e.launch], std::max(0.0, model.setupSlack[path]));
        }
        for (size_t sink = 0; sink < up.size(); sink++) up[sink] = std::min(up[sink], shiftUp[sink]);
        // up[] is final before this loop runs, so M_p - up[launch] >= 0 and needs no clamp.
        for (size_t path = 0; path < model.ends.size(); path++)
        {
            const SlackModel::Ends& e = model.ends[path];
            if (e.launch == e.capture) continue;
            const double margin = std::max(0.0, model.setupSlack[path]);
            down[e.capture] = std::min(down[e.capture], margin - up[e.launch]);
        }
    }
    else
    {
        for (size_t path = 0; path < model.ends.size(); path++)
        {
            const SlackModel::Ends& e = model.ends[path];
            if (e.launch == e.capture) continue;  // delta slack is identically 0, but the per-sink
                                                  // form would freeze that sink in both directions
            const double margin = std::max(0.0, model.setupSlack[path]);
            up[e.launch] = std::min(up[e.launch], theta * margin);
            down[e.capture] = std::min(down[e.capture], (1.0 - theta) * margin);
        }
    }
    {   // -- DIAGNOSTIC -- how much room do the per-sink budgets actually leave?
        std::vector<double> u = up, d = down, su = shiftUp;
        std::sort(u.begin(), u.end()); std::sort(d.begin(), d.end()); std::sort(su.begin(), su.end());
        auto q = [](const std::vector<double>& v, double f)
        { return v.empty() ? 0.0 : v[std::min(v.size() - 1, size_t(f * v.size()))]; };
        int zu = 0, zd = 0, immovable = 0;
        for (double x : up) if (x <= 1e-12) zu++;
        for (double x : down) if (x <= 1e-12) zd++;
        for (double x : shiftUp) if (x <= 1e-12) immovable++;
        std::fprintf(stderr, "[chaintreedp] budgets (%s) over %zu sinks: up %.5f/%.5f/%.5f (%d "
                             "frozen) down %.5f/%.5f/%.5f (%d frozen)\n",
                     useShiftBound ? "shift-bound" : "theta", up.size(),
                     q(u, .1), q(u, .5), q(u, .9), zu, q(d, .1), q(d, .5), q(d, .9), zd);
        std::fprintf(stderr, "[chaintreedp] U(s) upward-shift bound: %.5f/%.5f/%.5f, %d sinks "
                             "(%.1f%%) provably immovable\n",
                     q(su, .1), q(su, .5), q(su, .9), immovable,
                     shiftUp.empty() ? 0.0 : 100.0 * immovable / shiftUp.size());
    }

    // -- pass 4: per-node refund bound ------------------------------------------------------------
    // R(v) = how much a state at v can still be paid back by decisions at v or above it. Summed
    // top-down over the ancestor chain, taking each site's most generous option in each direction.
    // Over-estimating the refund only weakens the prune, so this stays exact.
    std::vector<Refund> refundAt(order.size());
    {
        std::vector<Refund> own(order.size());
        for (size_t index = 0; index < order.size(); index++)
        {
            // Cheap per node, so check on a stride: calling the clock every iteration would cost
            // more than the work it is guarding.
            if ((index & 0xFFFu) == 0 && deadline.expired()) { stats.timedOut = true; break; }
            const int siteId = siteAt[index];
            if (siteId < 0) continue;
            const Site& site = sites[siteId];
            for (const Option& option : site.options)
            {
                // The shift a decision hands down: delta0 to every sink, plus a chain's own delta.
                own[index].up = std::max(own[index].up, std::max(0.0, -option.delta0));
                own[index].down = std::max(own[index].down, std::max(0.0, option.delta0));
                if (!option.plan) continue;
                for (const SpineBlock& block : option.plan->blocks)
                {
                    int member = 0;
                    for (size_t i = 0; i < site.chains.size(); i++)
                    {
                        if (!(block.members >> i & 1u)) continue;
                        const double shift = option.delta0 + block.delta[0][member++];
                        own[index].up = std::max(own[index].up, std::max(0.0, -shift));
                        own[index].down = std::max(own[index].down, std::max(0.0, shift));
                    }
                }
            }
        }
        // `order` is post-order, so walking it backwards visits every parent before its children.
        for (size_t i = order.size(); i-- > 0; )
        {
            Cell* cell = order[i];
            const Refund here{refundAt[i].up + own[i].up, refundAt[i].down + own[i].down};
            refundAt[i] = here;
            for (Cell* child : cell->children)
            {
                auto found = slotOf.find(child);
                if (found != slotOf.end()) refundAt[found->second] = here;
            }
        }
    }

    if (stats.timedOut) return stats;   // still nothing applied

    Arena arena;
    std::vector<StateSet> setAt(order.size());

    for (size_t index = 0; index < order.size(); index++)
    {
        if (deadline.expired()) { stats.timedOut = true; break; }
        Cell* cell = order[index];

        if (cell->isDFF())
        {
            int sink = model.indexOf(cell);
            setAt[index] = StateSet{sink >= 0 ? State{0.0, up[sink], down[sink], -1}
                                              : State{0.0, kBig, kBig, -1}};
            continue;
        }

        // ---- no decision here: fold the children and pass the subtree up unchanged ----
        const int siteId = siteAt[index];
        if (siteId < 0)
        {
            StateSet acc{State{0.0, kBig, kBig, -1}};
            for (Cell* child : cell->children)
            {
                auto found = slotOf.find(child);
                if (found == slotOf.end()) continue;
                foldInto(acc, setAt[found->second], arena, stats, refundAt[index]);
                StateSet().swap(setAt[found->second]);      // the child is consumed
            }
            setAt[index] = std::move(acc);
            continue;
        }

        Site& site = sites[siteId];
        // Which children are chain heads? Those move with their spine; the rest just fold in.
        std::unordered_map<Cell*, int> chainOf;
        for (size_t i = 0; i < site.chains.size(); i++)
            chainOf.emplace(site.chains[i].head, static_cast<int>(i));

        // ---- the decision: union over options of (fold the children under that option) ----
        std::vector<Cand> union_;
        for (size_t optionId = 0; optionId < site.options.size(); optionId++)
        {
            const Option& option = site.options[optionId];

            // Which chain gets which shift under this option?
            std::vector<double> chainShift(site.chains.size(), 0.0);
            if (option.plan)
                for (const SpineBlock& block : option.plan->blocks)
                {
                    int member = 0;
                    for (size_t i = 0; i < site.chains.size(); i++)
                        if (block.members >> i & 1u) chainShift[i] = block.delta[0][member++];
                }

            StateSet acc{State{0.0, kBig, kBig, -1}};
            for (Cell* child : cell->children)
            {
                auto found = slotOf.find(child);
                if (found == slotOf.end()) continue;
                StateSet shifted = setAt[found->second];
                auto isChain = chainOf.find(child);
                if (isChain != chainOf.end())
                {
                    const double delta = chainShift[isChain->second];
                    for (State& s : shifted) { s.qup -= delta; s.qdown += delta; }
                }
                foldInto(acc, shifted, arena, stats, refundAt[index]);
            }

            // delta0 lands on every sink under this node, chains and non-chains alike -- this is
            // the term that makes a merge expensive, and nothing below can cancel it.
            for (State& s : acc)
            {
                s.areaSaved += option.areaSaved;
                s.qup -= option.delta0;
                s.qdown += option.delta0;
                union_.push_back({s.areaSaved, s.qup, s.qdown, s.back, -1, siteId,
                                  static_cast<int32_t>(optionId)});
            }
        }
        for (Cell* child : cell->children)
        {
            auto found = slotOf.find(child);
            if (found != slotOf.end()) StateSet().swap(setAt[found->second]);
        }
        prune(union_, stats, refundAt[index]);
        materialise(union_, arena, setAt[index]);
    }
    if (stats.timedOut) return stats;

    // -- pick the best feasible state at the root, then walk the trail back --------------------
    std::vector<std::pair<int, int>> taken;     // (site, option)
    {
        const StateSet& root = setAt[slotOf[eng.tree->root]];
        const State* best = nullptr;
        for (const State& s : root)
            if (s.qup >= 0.0 && s.qdown >= 0.0 && (!best || s.areaSaved > best->areaSaved))
                best = &s;
        {   // The gap between these two numbers IS the cost of the theta relaxation: area the DP
            // built but could not certify feasible through per-sink budgets.
            double maxArea = 0.0, maxFeasible = 0.0;
            for (const State& s : root)
            {
                maxArea = std::max(maxArea, s.areaSaved);
                if (s.qup >= 0.0 && s.qdown >= 0.0) maxFeasible = std::max(maxFeasible, s.areaSaved);
            }
            std::fprintf(stderr, "[chaintreedp] root frontier: %zu states, best area %.3f, "
                                 "best FEASIBLE area %.3f\n", root.size(), maxArea, maxFeasible);
        }
        if (best)
        {
            std::vector<int32_t> stack;
            if (best->back >= 0) stack.push_back(best->back);
            while (!stack.empty())
            {
                const Back& node = arena.nodes[stack.back()]; stack.pop_back();
                if (node.site >= 0) taken.push_back({node.site, node.option});
                if (node.a >= 0) stack.push_back(node.a);
                if (node.b >= 0) stack.push_back(node.b);
            }
        }
    }

    // -- verify against the EXACT model, then apply ---------------------------------------------
    // The DP's guarantee is about the UNION of its decisions, not any prefix of them: two moves can
    // each dip a path below the floor and still be fine together (one shifts a capture earlier, the
    // other shifts that path's launch earlier by as much). So the deltas are accumulated across
    // every chosen decision and checked ONCE. Checking them one at a time instead rejects moves the
    // DP legitimately proved, purely because of the order they happen to be replayed in.
    auto accumulate = [&](const Site& site, const Option& option)
    {
        for (const SpineBlock& block : option.plan->blocks)
        {
            int member = 0;
            for (size_t i = 0; i < site.chains.size(); i++)
            {
                if (!(block.members >> i & 1u)) continue;
                double delta[2] = {block.delta[0][member], block.delta[1][member]};
                pending.add(site.chains[i].sinks, delta);
                member++;
            }
        }
        if (option.delta0 != 0.0 || option.delta0FF != 0.0)
        {
            double delta[2] = {option.delta0, option.delta0FF};
            pending.add(site.parentSinks, delta);   // snapshotted pre-mutation, in pass 1
        }
    };

    pending.clear();
    for (auto& [siteId, optionId] : taken)
        if (sites[siteId].options[optionId].plan) accumulate(sites[siteId], sites[siteId].options[optionId]);

    model.evaluate(pending.touched, pending.deltaSS, pending.deltaFF);
    bool allOk = true;
    for (size_t i = 0; i < model.affected.size(); i++)
        if (model.nextSetup[i] < floorSetup[model.affected[i]] - 1e-9)
        { allOk = false; stats.verifyRejects++; }

    std::vector<Cell*> dead;
    if (!allOk)
    {
        // The budget algebra is wrong, not the plan. Applying nothing is the only safe answer --
        // the whole contract of this pass is that no path ends below its entry floor.
        std::fprintf(stderr, "[chaintreedp] BUG: the combined decision set puts %d paths below the "
                             "floor; applying nothing\n", stats.verifyRejects);
        taken.clear();
    }
    else
        model.commit();

    for (auto& [siteId, optionId] : taken)
    {
        Site& site = sites[siteId];
        const Option& option = site.options[optionId];
        if (!option.plan) continue;

        for (const SpineBlock& block : option.plan->blocks)
        {
            std::vector<Cell*> surplus = applySpineBlock(eng, site.parent, site.chains, block);
            dead.insert(dead.end(), surplus.begin(), surplus.end());
            stats.mergedGroups++;
        }
        if (option.parentType)
        {
            static_cast<Buffer*>(site.parent)->type = option.parentType->name;
            eng.tree->nameToType[site.parent->name] = option.parentType->name;
            stats.parentResizes++;
        }
        stats.areaSaved += option.areaSaved;
        stats.chosenNodes++;
    }

    stats.removedBuffers = static_cast<int>(dead.size());
    stats.setupTNSDelta = model.setupTNS - entrySetupTNS;
    stats.setupWNSDelta = model.setupWNS - entrySetupWNS;
    stats.holdTNSDelta = model.holdTNS - entryHoldTNS;
    stats.holdWNSDelta = model.holdWNS - entryHoldWNS;
    dropCells(*eng.tree, dead);
    renumberInserted(*eng.tree);

    std::fprintf(stderr,
                 "[chaintreedp] theta %.2f K %d: merged %d spines at %d/%d chain parents, "
                 "%d parent resizes, removed %d buffers, area %.2f -> %.2f\n",
                 SearchConfig::chainTreeDpTheta, SearchConfig::chainTreeDpMaxStates,
                 stats.mergedGroups, stats.chosenNodes, stats.decisionNodes, stats.parentResizes,
                 stats.removedBuffers, before.area, before.area - stats.areaSaved);
    std::fprintf(stderr,
                 "[chaintreedp] states: peak %d, pruned %d, arena %zu | verify rejects %d%s\n",
                 stats.peakStates, stats.prunedStates, arena.nodes.size(), stats.verifyRejects,
                 stats.verifyRejects ? "  <-- BUG: the budget algebra let an illegal move through"
                                     : "");
    std::fprintf(stderr,
                 "[chaintreedp] setupTNS %+.4f WNS %+.4f | hold TNS %+.4f WNS %+.4f (unconstrained)\n",
                 stats.setupTNSDelta, stats.setupWNSDelta,
                 stats.holdTNSDelta, stats.holdWNSDelta);
    return stats;
}
