#include "chain_greedy.h"

#include "search_config.h"
#include "tree_edit.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

}   // namespace

ChainGreedyStats recoverAreaByChainGreedy(TimingEngine& eng, const Deadline& deadline,
                                          double entryCostSeconds)
{
    ChainGreedyStats stats;
    SlackModel model;
    Pending pending;

    // The entry below is un-interruptible and, on a large design, can outlast the whole pass budget
    // on its own. Decline the pass rather than spend the remaining time on setup for work that will
    // never run.
    if (!deadline.fits(entryCostSeconds))
    {
        stats.timedOut = true;
        std::fprintf(stderr,
                     "[chain-greedy] skipped: entry build+forward (~%.3fs) exceeds the %.3fs left\n",
                     entryCostSeconds, deadline.remaining());
        return stats;
    }

    eng.build();                    // fresh states and paths after the projection above us
    ForwardResult before = eng.forward();
    model.reset(eng);
    pending.resize(model.sinkIndex.size());

    // The hard floor, frozen at pass entry: no path may ever end below min(0, its slack now).
    // model.setupSlack moves as merges are committed, so the floor needs its own snapshot.
    const double relax = SearchConfig::chainGreedyFloorAtWNS * std::min(0.0, model.setupWNS);
    std::vector<double> floorSetup(model.setupSlack.size());
    for (size_t path = 0; path < floorSetup.size(); path++)
        floorSetup[path] = std::min(relax, model.setupSlack[path]);
    const double entrySetupTNS = model.setupTNS, entrySetupWNS = model.setupWNS;
    const double entryHoldTNS = model.holdTNS, entryHoldWNS = model.holdWNS;

    std::vector<Cell*> parents;     // snapshot: the sweep below rewires the tree as it goes
    parents.reserve(eng.tree->cells.size());
    for (auto& cell : eng.tree->cells)
        if (cell->isBuffer() || cell->isRoot()) parents.push_back(cell.get());

    std::vector<SpineChain> chains;
    std::vector<SpinePlan> plans;
    std::vector<int> parentSinks;
    std::vector<Cell*> dead;

    for (Cell* parent : parents)
    {
        for (int pass = 0; pass < 4; pass++)
        {
            if (deadline.expired()) { stats.timedOut = true; break; }
            if (parent->children.size() < 2) break;
            collectSpineChains(eng, model, parent, chains);
            if (chains.size() < 2) break;
            if (pass == 0) stats.decisionNodes++;

            enumerateSpinePlans(chains, eng, plans);
            collectSinks(parent, model, parentSinks);

            // Pair every plan with every parent cell it could be applied under, and rank by the
            // TOTAL area recovered -- the parent's own resize is part of the same move.
            struct Trial { const SpinePlan* plan; const CellType* parentType; double areaSaved; };
            std::vector<Trial> trials;
            for (const SpinePlan& plan : plans)
            {
                double delta0[2], parentArea;
                if (parentFanoutDelta(eng, parent, plan.drop, nullptr, delta0, parentArea))
                    trials.push_back({&plan, nullptr, plan.areaSaved});
                if (!SearchConfig::chainMergeRetypeParent || !parent->isBuffer()) continue;
                for (const CellType* into : eng.bufLib)
                    if (parentFanoutDelta(eng, parent, plan.drop, into, delta0, parentArea))
                        trials.push_back({&plan, into, plan.areaSaved + parentArea});
            }
            std::sort(trials.begin(), trials.end(),
                      [](const Trial& a, const Trial& b) { return a.areaSaved > b.areaSaved; });
            if (static_cast<int>(trials.size()) > SearchConfig::chainGreedyMaxTrials)
                trials.resize(SearchConfig::chainGreedyMaxTrials);

            const SpinePlan* taken = nullptr;
            const CellType* takenParent = nullptr;
            double takenArea = 0.0;
            for (const Trial& trial : trials)
            {
                const SpinePlan& plan = *trial.plan;
                if (trial.areaSaved <= 0.0) break;      // sorted, so nothing better remains

                double delta0[2], parentArea;
                if (!parentFanoutDelta(eng, parent, plan.drop, trial.parentType, delta0, parentArea))
                    continue;

                pending.clear();
                for (const SpineBlock& block : plan.blocks)
                {
                    int member = 0;
                    for (size_t i = 0; i < chains.size(); i++)
                    {
                        if (!(block.members >> i & 1u)) continue;
                        double delta[2] = {block.delta[0][member], block.delta[1][member]};
                        pending.add(chains[i].sinks, delta);
                        member++;
                    }
                }
                if (delta0[0] != 0.0 || delta0[1] != 0.0) pending.add(parentSinks, delta0);

                // Exact, per path. This is the one check that sees BOTH endpoints of a path move
                // together, which is why plans are scored here rather than against a per-subtree
                // budget: a merge shifts a whole subtree, and most paths have both ends inside it,
                // so their slack does not move at all.
                model.evaluate(pending.touched, pending.deltaSS, pending.deltaFF);
                bool ok = true;
                for (size_t i = 0; i < model.affected.size() && ok; i++)
                    ok = model.nextSetup[i] >= floorSetup[model.affected[i]] - 1e-9;
                if (!ok) { stats.floorRejects++; continue; }

                model.commit();
                taken = &plan;
                takenParent = trial.parentType;
                takenArea = trial.areaSaved;
                break;
            }
            if (!taken) { if (pass == 0) stats.frozenNodes++; break; }

            for (const SpineBlock& block : taken->blocks)
            {
                std::vector<Cell*> surplus = applySpineBlock(eng, parent, chains, block);
                dead.insert(dead.end(), surplus.begin(), surplus.end());
                stats.mergedGroups++;
            }
            if (takenParent)
            {
                static_cast<Buffer*>(parent)->type = takenParent->name;
                eng.tree->nameToType[parent->name] = takenParent->name;
                stats.parentResizes++;
            }
            stats.areaSaved += takenArea;
        }
        if (stats.timedOut) break;
    }

    stats.removedBuffers = static_cast<int>(dead.size());
    stats.setupTNSDelta = model.setupTNS - entrySetupTNS;
    stats.setupWNSDelta = model.setupWNS - entrySetupWNS;
    stats.holdTNSDelta = model.holdTNS - entryHoldTNS;
    stats.holdWNSDelta = model.holdWNS - entryHoldWNS;
    dropCells(*eng.tree, dead);
    renumberInserted(*eng.tree);

    std::fprintf(stderr,
                 "[chaingreedy] merged %d spines at %d/%d chain parents (%d frozen, %d plans vetoed by "
                 "the floor), %d parent resizes, removed %d buffers, area %.2f -> %.2f\n",
                 stats.mergedGroups, stats.decisionNodes - stats.frozenNodes, stats.decisionNodes,
                 stats.frozenNodes, stats.floorRejects, stats.parentResizes, stats.removedBuffers,
                 before.area, before.area - stats.areaSaved);
    std::fprintf(stderr,
                 "[chaingreedy] setupTNS %+.4f WNS %+.4f | hold TNS %+.4f WNS %+.4f (unconstrained)\n",
                 stats.setupTNSDelta, stats.setupWNSDelta,
                 stats.holdTNSDelta, stats.holdWNSDelta);
    return stats;
}
