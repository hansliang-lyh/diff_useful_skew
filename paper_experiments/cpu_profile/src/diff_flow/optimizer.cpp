#include "optimizer.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "parallel.h"
#include "prof.h"
#include "timing_export.h"

double contestScore(const ForwardResult& baseline, const ForwardResult& result,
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
    return alpha * setup + beta * hold + gamma * area;
}

static bool optimizerDetailedLogEnabled()
{
    const char* value = std::getenv("OPTIMIZER_DETAILED_LOG");
    if (value == nullptr || *value == '\0' || std::string(value) == "0")
        return false;
    if (std::string(value) == "1")
        return true;
    std::fprintf(stderr, "ERROR: OPTIMIZER_DETAILED_LOG must be 0 or 1\n");
    std::exit(2);
}

void DifferentiableFlow::warmStart(double bias)
{
    for (NodeState& node : engine->nodes)
    {
        int best = 0;
        for (size_t i = 1; i < node.U.size(); i++)
            if (node.U[i] > node.U[best]) best = i;
        std::fill(node.logits.begin(), node.logits.end(), 0.0);
        node.logits[best] = bias;

        if (engine->typeInterp)
        {
            TypeInterpolation& interpolation = node.typeInterpolation;
            std::fill(interpolation.familyLogits.begin(),
                      interpolation.familyLogits.end(), 0.0);
            std::fill(interpolation.familyIndices.begin(),
                      interpolation.familyIndices.end(), 0.0);
            for (size_t family = 0; family < engine->typeFamilies.size(); family++)
                for (size_t index = 0; index < engine->typeFamilies[family].size(); index++)
                    if (engine->typeFamilies[family][index] == best)
                    {
                        interpolation.familyLogits[family] = bias;
                        interpolation.familyIndices[family] = index;
                    }
        }
    }
    adam.reset();
}

void DifferentiableFlow::updateTypeInterpolationParameters(
    TypeInterpolation& interpolation)
{
    for (size_t family = 0; family < interpolation.familyLogits.size(); family++)
        adam.step(interpolation.familyLogits[family],
                  interpolation.familyLogitGradients[family], logitLearningRate);

    for (size_t family = 0; family < interpolation.familyIndices.size(); family++)
    {
        adam.step(interpolation.familyIndices[family],
                  interpolation.familyIndexGradients[family], logitLearningRate);
        double maxIndex = engine->typeFamilies[family].size() - 1;
        interpolation.familyIndices[family] = std::clamp(
            interpolation.familyIndices[family], 0.0, maxIndex);
    }
}

void DifferentiableFlow::updateNodeParameters(NodeState& node)
{
    if (engine->typeInterp)
        updateTypeInterpolationParameters(node.typeInterpolation);
    else
        for (size_t i = 0; i < node.logits.size(); i++)
            adam.step(node.logits[i], node.gradLogits[i], logitLearningRate);
    for (size_t i = 0; i < node.membership.logits.size(); i++)
        adam.step(node.membership.logits[i], node.membership.gradLogits[i],
                  logitLearningRate);
    if (nLearningRate != 0.0)
    {
        if (!groupOnlyN || !node.cell)
        {
            adam.step(node.n, node.gradN, nLearningRate);
            double upper = groupOnlyN ? 1.0 : nMax;
            node.n = std::clamp(node.n, node.nMin, upper);
        }
    }
}

void DifferentiableFlow::prepareNodeAdamSlots(NodeState& node)
{
    if (engine->typeInterp)
    {
        for (double& value : node.typeInterpolation.familyLogits)
            adam.findSlot(&value);
        for (double& value : node.typeInterpolation.familyIndices)
            adam.findSlot(&value);
    }
    else
    {
        for (double& value : node.logits) adam.findSlot(&value);
    }
    for (double& value : node.membership.logits) adam.findSlot(&value);
    if (nLearningRate != 0.0 && (!groupOnlyN || !node.cell))
        adam.findSlot(&node.n);
}

void DifferentiableFlow::prepareAdamSlots()
{
    if (adam.frozen) return;
    for (NodeState* node : engine->graph)
    {
        // The root is the only real node without an original parent. Slots
        // have no Cell and remain trainable, matching the former nested loop.
        if (node->cell && !node->orgParent) continue;
        prepareNodeAdamSlots(*node);
    }
    adam.frozen = true;
}

void DifferentiableFlow::optimizationStep()
{
    size_t workItems = std::max(engine->graph.size(), engine->paths.size());
    timingRunTeam(workItems, [&] {
        prof().start();
        engine->forward();
        engine->zeroGradAndBackward();

        #pragma omp single
        {
            adam.advance();
            prepareAdamSlots();
        }
        prof().mark("adam_serial");

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(engine->graph.size()); index++)
        {
            NodeState* node = engine->graph[index];
            if (node->cell && !node->orgParent) continue;
            updateNodeParameters(*node);
        }
        prof().mark("adam_update");
    });
}

// Per-epoch buffer-tree stats = what materialize would produce NOW (round n / slot exist):
//   usedAux : group buffers in use (slots with exist >= 0.5).
//   deleted : removable NEW_BUFs driven to round(n)=0 (candidates for projection removal).
//   added   : new buffers at materialize = usedAux + series chains (round(n) beyond each segment).
ProjectionWork estimateProjectionWork(const TimingEngine& e)
{
    ProjectionWork work;
    for (const NodeState& s : e.nodes)
    {
        int rn = static_cast<int>(std::lround(s.n));
        if (s.cell->isBuffer()) {
            if (rn == 0 && s.nMin == 0.0
                && s.cell->name.rfind("NEW_BUF", 0) == 0)
                work.deleted++;
            else if (rn > 1)
                work.added += rn - 1;
        }
        else if (rn > 0) work.added += rn;
        for (const NodeState& sl : s.slots)
        {
            int rg = static_cast<int>(std::lround(sl.n));
            if (rg >= 1) { work.usedAux++; work.added += rg; }
        }
    }
    return work;
}

void DifferentiableFlow::jitterN()
{
    std::mt19937 generator(777);
    std::normal_distribution<double> jitter(0.0, 0.14);
    for (NodeState& node : engine->nodes)
        if (node.orgParent && !groupOnlyN)
            node.n = std::clamp(node.n + jitter(generator), node.nMin, nMax);
}

void DifferentiableFlow::interp2Prob(double bias)
{
    auto seedTypeLogits = [&](NodeState& node)
    {
        std::fill(node.logits.begin(), node.logits.end(), 0.0);
        if (engine->typeFamilies.empty()) return;

        const TypeInterpolation& interpolation = node.typeInterpolation;
        size_t selectedFamily = 0;
        for (size_t family = 1; family < engine->typeFamilies.size(); family++)
            if (interpolation.familyLogits[family]
                > interpolation.familyLogits[selectedFamily])
                selectedFamily = family;

        const std::vector<int>& family = engine->typeFamilies[selectedFamily];
        double maxPosition = family.size() - 1;
        double position = std::clamp(interpolation.familyIndices[selectedFamily],
                                     0.0, maxPosition);
        size_t lower = std::floor(position);
        size_t upper = std::min(lower + 1, family.size() - 1);
        double upperWeight = position - lower;
        node.logits[family[lower]] = bias * (1.0 - upperWeight);
        node.logits[family[upper]] += bias * upperWeight;
    };

    for (NodeState& node : engine->nodes)
    {
        if (node.orgParent) seedTypeLogits(node);
        for (NodeState& slot : node.slots) seedTypeLogits(slot);
    }

    engine->typeInterp = false;
    adam.reset();
    bestStateBuffer.clear();
    bestStateOffsets.clear();
}

void DifferentiableFlow::saveBestState()
{
    const size_t nodeCount = engine->graph.size();
    bestStateOffsets.resize(nodeCount + 1);
    bestStateOffsets[0] = 0;
    for (size_t i = 0; i < nodeCount; i++)
    {
        const NodeState& node = *engine->graph[i];
        bestStateOffsets[i + 1] = bestStateOffsets[i]
            + node.logits.size()
            + node.typeInterpolation.familyLogits.size()
            + node.typeInterpolation.familyIndices.size()
            + node.membership.logits.size()
            + 1;
    }
    bestStateBuffer.resize(bestStateOffsets.back());

    timingRunTeam(nodeCount, [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0;
             i < static_cast<std::ptrdiff_t>(nodeCount); i++)
        {
            const NodeState& node = *engine->graph[i];
            double* output = bestStateBuffer.data() + bestStateOffsets[i];
            output = std::copy(node.logits.begin(), node.logits.end(), output);
            output = std::copy(node.typeInterpolation.familyLogits.begin(),
                               node.typeInterpolation.familyLogits.end(), output);
            output = std::copy(node.typeInterpolation.familyIndices.begin(),
                               node.typeInterpolation.familyIndices.end(), output);
            output = std::copy(node.membership.logits.begin(),
                               node.membership.logits.end(), output);
            *output = node.n;
        }
    });
}

void DifferentiableFlow::restoreBestState()
{
    const size_t nodeCount = engine->graph.size();
    if (bestStateOffsets.size() != nodeCount + 1
        || bestStateOffsets.back() != bestStateBuffer.size()) return;

    timingRunTeam(nodeCount, [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0;
             i < static_cast<std::ptrdiff_t>(nodeCount); i++)
        {
            NodeState& node = *engine->graph[i];
            const double* input = bestStateBuffer.data() + bestStateOffsets[i];
            std::copy_n(input, node.logits.size(), node.logits.begin());
            input += node.logits.size();
            std::copy_n(input, node.typeInterpolation.familyLogits.size(),
                        node.typeInterpolation.familyLogits.begin());
            input += node.typeInterpolation.familyLogits.size();
            std::copy_n(input, node.typeInterpolation.familyIndices.size(),
                        node.typeInterpolation.familyIndices.begin());
            input += node.typeInterpolation.familyIndices.size();
            std::copy_n(input, node.membership.logits.size(),
                        node.membership.logits.begin());
            input += node.membership.logits.size();
            node.n = *input;
        }
    });
}

void DifferentiableFlow::restoreAndSync()
{
    engine->softN = false;
    restoreBestState();
    engine->syncU();
}

static size_t profEdges(TimingEngine& engine, int level)
{
    size_t e = 0;
    for (NodeState* node : engine.dependencyLevels[level]) e += node->membership.cand.size();
    return e;
}

int DifferentiableFlow::run(
    int epochs,
    const std::vector<double*>& parameters,
    const std::vector<Criterion>& criteria,
    int epochOffset,
    const Deadline& deadline,
    double seedEpochSeconds,
    bool hardCheckpoint,
    const std::function<double()>& tailReserveEstimator)
{
    assert(parameters.size() == criteria.size());
    if (externalTrainer())
    {
        // Leave the post-run work (projection etc.) and ~3 s for reading the result back.
        double budget = deadline.remaining();
        if (budget < 1e299)
            budget -= (tailReserveEstimator ? tailReserveEstimator() : 0.0) + 3.0;
        return runExternalTrainer(*this, epochs, hardCheckpoint, budget);
    }
    bestStateBuffer.clear();
    bestStateOffsets.clear();
    double bestObjective = -1e300;
    engine->softN = true;
    const bool detailedLog = optimizerDetailedLogEnabled();

    // One epoch is un-interruptible. When hardCheckpoint is enabled it also includes a hard
    // forward and, on improvement, a copy of every parameter into the checkpoint buffer.
    ChunkCost epochCost(seedEpochSeconds);
    double tailReserve = tailReserveEstimator ? tailReserveEstimator() : 0.0;
    int skippedForBudget = 0;

    int completed = 0;
    Prof::C::time_point profStart;
    for (int epoch = 0; epoch < epochs; epoch++)
    {
        if (!deadline.fits(epochCost.estimate() + tailReserve))
        {
            skippedForBudget = epochs - epoch;
            break;
        }
        if (epoch == prof().warm) { prof().acc.clear(); prof().active = true; profStart = Prof::C::now(); }
        const TimeBudget::TimePoint epochStart = TimeBudget::Clock::now();

        for (size_t i = 0; i < parameters.size(); i++)
            criteria[i](*parameters[i], epoch, epochs);

        const TimingExportPre exportPre = timingExportBeforeStep(*this, epoch);
        optimizationStep();
        timingExportAfterStep(*this, exportPre, epoch);
        completed++;

        ForwardResult hardResult;
        double score = 0.0;
        if (hardCheckpoint)
        {
            engine->softN = false;
            prof().hard = true; prof().start();
            hardResult = engine->forward(true);
            prof().hard = false;
            score = contestScore(contestBaseline, hardResult,
                                 contestAlpha, contestBeta, contestGamma);
            if (score > bestObjective)
            {
                bestObjective = score;
                saveBestState();
            }
        }

        engine->softN = true;
        bool reportEpoch = detailedLog
                        && ((epoch + 1) % 10 == 0 || epoch + 1 == epochs);
        if (reportEpoch && hardCheckpoint)
        {
            double hardSetupLse = engine->setupLse(engine->setupLseTau);
            double hardHoldLse = engine->holdLse(engine->holdLseTau);
            double hardObjective = engine->wSetupLse * hardSetupLse
                + engine->wHoldLse * hardHoldLse
                - engine->wArea * hardResult.area
                - engine->wFanout * hardResult.fanoutPenalty;

            ForwardResult softResult = engine->forward();
            double softSetupLse = engine->setupLse(engine->setupLseTau);
            double softHoldLse = engine->holdLse(engine->holdLseTau);
            double softObjective = engine->wSetupLse * softSetupLse
                + engine->wHoldLse * softHoldLse
                - engine->wArea * softResult.area
                - engine->wFanout * softResult.fanoutPenalty;
            const ProjectionWork work = estimateProjectionWork(*engine);
            int stageEpoch = epochOffset + epoch + 1;
            const char* typeMode = engine->typeInterp ? "interp" : "prob";
            std::fprintf(stderr,
                         "  iter %3d %-6s soft J=% .5f setupLSE=% .5f"
                         " holdLSE=% .5f tau=(%.6g,%.6g) setupTNS=% .3f area=%.1f\n",
                         stageEpoch, typeMode, softObjective,
                         softSetupLse, softHoldLse,
                         engine->setupLseTau, engine->holdLseTau,
                         softResult.setupTNS, softResult.area);
            std::fprintf(stderr,
                         "  iter %3d %-6s hard J=% .5f contestScore=% .5f"
                         " setupLSE=% .5f holdLSE=% .5f setupTNS=% .3f area=%.1f"
                         "  usedAux=%d deleted=%d added=%d\n",
                         stageEpoch, typeMode, hardObjective, score,
                         hardSetupLse, hardHoldLse,
                         hardResult.setupTNS, hardResult.area,
                         work.usedAux, work.deleted, work.added);
        }
        epochCost.observe(TimeBudget::elapsed(epochStart));
        if (tailReserveEstimator && (epoch + 1) % 10 == 0)
            tailReserve = tailReserveEstimator();
    }

    if (prof().active)
    {
        const double total = std::chrono::duration<double>(Prof::C::now() - profStart).count();
        prof().active = false;
        const long n = completed - prof().warm;
        std::printf("[PROF_TOTAL] stage=%s mode=%d threads=%d epochs=%ld total_ms=%.6f G=%zu P=%zu\n",
                    stageLabel.c_str(), prof().mode, timingThreadCount(), n, 1e3 * total / n,
                    engine->graph.size(), engine->paths.size());
        for (const auto& [key, value] : prof().acc)
            std::printf("[PROF] stage=%s ctx=%s section=%s level=%d width=%zu edges=%zu ms=%.6f count=%ld\n",
                        stageLabel.c_str(), std::get<0>(key).c_str(), std::get<1>(key).c_str(), std::get<2>(key),
                        std::get<2>(key) >= 0 ? engine->dependencyLevels[std::get<2>(key)].size() : 0,
                        std::get<2>(key) >= 0 ? profEdges(*engine, std::get<2>(key)) : 0,
                        1e3 * value.first / n, value.second);
        std::fflush(stdout);
    }
    if (!hardCheckpoint && completed > 0) saveBestState();

    if (skippedForBudget > 0)
        std::fprintf(stderr,
                     "[TIME] stage=epochs status=budget_stop ran=%d skipped=%d"
                     " epoch_est_sec=%.4f project_est_sec=%.3f remaining_sec=%.3f\n",
                     completed, skippedForBudget, epochCost.estimate(), tailReserve,
                     deadline.remaining());

    engine->softN = false;
    return completed;
}

void materializeGroups(TimingEngine& eng, bool keepGrouping)
{
    // Discretize each node's group SLOTS into real NEW_BUFs. Read the plan from the
    // current (post-syncU, hard-argmax) state, then mutate the tree:
    //  - argmax each child's membership [ungroup, slot0, ...] to a slot (or ungroup);
    //  - a slot is ACTIVE if it has direct members or an active nested slot;
    //  - EVERY active slot becomes a real chain of round(n_g) NEW_BUFs (type argmax U),
    //    nesting via parentSlot. We deliberately do NOT fold a members-less pass-through
    //    slot away: the soft forward routed children through it (with its delay), so
    //    folding would make the discrete tree disagree with the optimized soft one.
    std::unordered_map<NodeState*, size_t> idx;
    for (size_t i = 0; i < eng.nodes.size(); i++) idx[&eng.nodes[i]] = i;

    std::vector<std::vector<std::vector<Cell*>>> members(eng.nodes.size());
    for (size_t i = 0; i < eng.nodes.size(); i++) members[i].assign(eng.nodes[i].slots.size(), {});
    for (NodeState& c : eng.nodes)
    {
        if (!c.orgParent || c.membership.cand.size() <= 1) continue;
        size_t m = 0;                          // chosen membership over [ungroup=orgParent, slot0, ...]
        for (size_t k = 1; k < c.membership.prob.size(); k++) if (c.membership.prob[k] > c.membership.prob[m]) m = k;
        if (m >= 1) members[idx[c.orgParent]][m - 1].push_back(c.cell);
    }

    // preserve the optimized logits/n across the rebuild
    std::unordered_map<std::string, std::pair<std::vector<double>, double>> saved;
    for (NodeState& s : eng.nodes)
        saved[s.cell->name] =
            {std::vector<double>(s.logits.begin(), s.logits.end()), s.n};

    std::unordered_map<std::string, std::string> newBufType;
    // argmax membership.prob -> the chosen parent, returned as a slot INDEX in s.slots (-1 = owner node).
    auto argParentIdx = [](const NodeState& s, const NodeState& sl) -> int
    {
        if (sl.membership.cand.empty()) return -1;
        int b = 0;
        for (size_t p = 1; p < sl.membership.prob.size(); p++) if (sl.membership.prob[p] > sl.membership.prob[b]) b = static_cast<int>(p);
        const NodeState* par = sl.membership.cand[b];
        return (par == &s) ? -1 : static_cast<int>(par - &s.slots[0]);
    };
    for (size_t i = 0; i < eng.nodes.size(); i++)
    {
        NodeState& s = eng.nodes[i];
        int ns = static_cast<int>(s.slots.size());
        if (ns == 0) continue;
        // materialized iff round(n) >= 1 AND it actually drives something (members or an active
        // nested aux buffer). A round(n)>=1 aux buffer with no hard members is a dangling buffer --
        // it would just sit on the node's load and inflate its fanout, so drop it.
        std::vector<char> active(ns, 0);
        for (int j = ns - 1; j >= 0; j--)         // bottom-up: a child slot is resolved before its parent
        {
            bool drives = !members[i][j].empty();
            for (int m = 0; m < ns; m++)
                if (argParentIdx(s, s.slots[m]) == j && active[m]) drives = true;
            active[j] = (std::lround(s.slots[j].n) >= 1 && drives) ? 1 : 0;
        }
        std::vector<Cell*> host(ns, nullptr);     // last chain buffer per slot
        for (int j = 0; j < ns; j++)              // forward: a parent slot has lower idx
        {
            int parj = argParentIdx(s, s.slots[j]);
            Cell* ph = (parj < 0) ? s.cell : host[parj];
            if (!active[j])   // dead aux buffer (round(n)=0): parent-hop -- its members reconnect to
            {                 // ph (the nearest already-materialized ancestor), not pile onto the node.
                host[j] = ph;
                if (ph != s.cell)
                {
                    auto& sch = s.cell->children;
                    for (Cell* mc : members[i][j])
                    {
                        sch.erase(std::remove(sch.begin(), sch.end(), mc), sch.end());
                        ph->addChild(mc);
                    }
                }
                continue;
            }
            int t = 0;
            for (size_t k = 1; k < s.slots[j].U.size(); k++) if (s.slots[j].U[k] > s.slots[j].U[t]) t = static_cast<int>(k);
            // chain of round(n_g) NEW_BUFs in series under ph; members hang off the last
            int ng = std::max(1, static_cast<int>(std::lround(s.slots[j].n)));
            const CellType* ct = eng.bufLib[t];
            if (parj < 0 && !members[i][j].empty() && !keepGrouping)   // final TOP slot -> BranchMerging
            {
                std::vector<Cell*> mem = members[i][j];        // children of s.cell == merge source
                int firstNew = eng.tree->nextNewBuf;
                Buffer* nb = eng.tree->BranchMerging(s.cell, mem, ct);   // s.cell -> nb -> members
                if (nb && ng > 1) eng.tree->SeriesInsert(nb, ng - 1, ct->name);   // chain above nb
                for (int x = firstNew; x < eng.tree->nextNewBuf; x++)
                    newBufType["NEW_BUF_" + std::to_string(x)] = ct->name;
                host[j] = nb ? static_cast<Cell*>(nb) : ph;
            }
            else   // nested slot, or members-less pass-through: manual chain + members
            {
                Cell* prev = ph, *last = ph;
                for (int b = 0; b < ng; b++)
                {
                    Buffer* nb = eng.tree->addBuffer(
                        "NEW_BUF_" + std::to_string(eng.tree->nextNewBuf++), ct->name);
                    prev->addChild(nb);
                    newBufType[nb->name] = ct->name;
                    prev = nb; last = nb;
                }
                auto& sch = s.cell->children;     // members are children of s.cell
                for (Cell* mc : members[i][j])
                {
                    sch.erase(std::remove(sch.begin(), sch.end(), mc), sch.end());
                    last->addChild(mc);
                }
                host[j] = last;
            }
        }
    }

    eng.build();   // rebuild on the discretized tree (membership resets to all-ungrouped)
    for (NodeState& s : eng.nodes)
    {
        auto it = saved.find(s.cell->name);
        if (it != saved.end())
        {
            std::copy(it->second.first.begin(), it->second.first.end(),
                      s.logits.begin());
            s.n = it->second.second;
        }
        else // a freshly inserted group buffer: ~one-hot on its type, n=1
        {
            auto jt = newBufType.find(s.cell->name);
            if (jt != newBufType.end() && eng.bufLibIndex.count(jt->second))
            {
                std::fill(s.logits.begin(), s.logits.end(), 0.0);
                s.logits[eng.bufLibIndex[jt->second]] = 30.0;
            }
            s.n = 1.0;
        }
    }
    eng.syncU();
}

void projectToLegalTree(TimingEngine& eng)
{
    // most permissive library type (largest max fanout)
    int libMaxFan = 0, permissive = 0;
    for (size_t i = 0; i < eng.bufLib.size(); i++)
        if (eng.bufLib[i]->maxFanout() > libMaxFan)
        {
            libMaxFan = eng.bufLib[i]->maxFanout(); permissive = static_cast<int>(i);
        }

    // 1. resize every buffer to its most-likely feasible type (argmax U, fanout<=max).
    for (NodeState& s : eng.nodes)
    {
        if (!s.cell->isBuffer()) continue;
        int fanout = static_cast<int>(s.cell->children.size()), best = -1;
        for (size_t i = 0; i < eng.bufLib.size(); i++)
        {
            if (eng.bufLib[i]->maxFanout() < fanout)
                continue;                  // type cannot drive this fanout
            if (best < 0 || s.U[i] > s.U[best]) best = static_cast<int>(i);
        }
        if (best < 0) best = permissive;
        static_cast<Buffer*>(s.cell)->type = eng.bufLib[best]->name;
    }

    // 1b. collect the series-chain plan: a segment whose continuous count n rounds
    //     to k wants a chain of that many buffers on its feeding edge. A buffer
    //     cell IS the last buffer of its chain (insert k-1 more); a DFF sink is NOT
    //     a buffer, so a private chain of k feeds it (insert all k). Captured BEFORE
    //     removal (which only touches n<0.5 buffers, a disjoint set) so these Cell*
    //     stay valid; the chain buffers take the segment's argmax type (they each
    //     drive a single load, so any type is feasible at fanout 1).
    struct Chain { Cell* cell; int extra; std::string type; };
    std::vector<Chain> chains;
    for (NodeState& s : eng.nodes)
    {
        if (s.cell->isRoot()) continue;
        int k = static_cast<int>(std::lround(s.n)), extra = s.cell->isBuffer() ? (k - 1) : k;
        if (extra < 1) continue;
        int plain = 0;
        for (size_t i = 1; i < s.U.size(); i++) if (s.U[i] > s.U[plain]) plain = static_cast<int>(i);
        chains.push_back({s.cell, extra, eng.bufLib[plain]->name});
    }

    // 2. collect inserted NEW_BUFs the optimizer drove toward removal (n < 0.5)
    std::vector<Cell*> cand;
    for (NodeState& s : eng.nodes)
        if (s.nMin == 0.0 && s.n < 0.5 && s.cell->isBuffer()
            && s.cell->name.rfind("NEW_BUF", 0) == 0)
            cand.push_back(s.cell);

    // 3. remove them, guarding (live) that the parent stays within the limit.
    //    After this, eng.nodes is stale; only touch the tree directly below.
    int removed = 0;
    for (Cell* c : cand)
    {
        Cell* p = c->parent;
        if (!p) continue;
        int after = static_cast<int>(p->children.size()) - 1
                  + static_cast<int>(c->children.size());
        if (after <= libMaxFan)
        {
            eng.tree->BufferRemoval(c);
            removed++;
        }
    }

    // 3b. materialize the series chains: parent -> NEW_BUF... -> cell. eng.nodes is
    //     now stale (removal/insertion mutated the tree); touch only the tree.
    int chainBufs = 0;
    for (const Chain& ch : chains)
    {
        eng.tree->SeriesInsert(ch.cell, ch.extra, ch.type);
        chainBufs += ch.extra;
    }
    std::fprintf(stderr, "[project] removed %d NEW_BUF (n<0.5); materialized %zu chains (+%d buffers)\n",
        removed, chains.size(), chainBufs);

    // 4. final legality sweep: any buffer whose type can no longer drive its
    //    (possibly grown) fanout is bumped to the most permissive type
    for (auto& up : eng.tree->cells)
    {
        Cell* c = up.get();
        if (!c->isBuffer()) continue;
        const CellType* ct = eng.lib->findCellType(static_cast<Buffer*>(c)->type);
        if (static_cast<int>(c->children.size()) > ct->maxFanout()) static_cast<Buffer*>(c)->type = eng.bufLib[permissive]->name;
    }

    // 5. renumber the surviving NEW_BUFs to 0..m-1 (removals leave gaps, which
    //    the legality check forbids).
    std::vector<Cell*> news;
    for (auto& up : eng.tree->cells)
        if (up->isBuffer() && up->name.rfind("NEW_BUF", 0) == 0) news.push_back(up.get());
    for (Cell* c : news)
    {
        eng.tree->nameToCell.erase(c->name);
        eng.tree->nameToType.erase(c->name);
    }
    for (size_t i = 0; i < news.size(); i++) news[i]->name = "NEW_BUF_" + std::to_string(i);
    for (Cell* c : news)
    {
        eng.tree->nameToCell[c->name] = c;
        eng.tree->nameToType[c->name] = static_cast<Buffer*>(c)->type;
    }
    eng.tree->nextNewBuf = static_cast<int>(news.size());
}
