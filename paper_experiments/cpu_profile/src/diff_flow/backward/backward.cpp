#include "timing_engine.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#include "parallel.h"
#include "prof.h"

namespace
{

template <typename SlackAt>
double anchoredLseLogA(size_t count, double tau, SlackAt slackAt)
{
    assert(tau > 0.0 && std::isfinite(tau));
    assert(!timingInsideParallelRegion());

    double maxX = 0.0;
    size_t violations = 0;
    for (size_t i = 0; i < count; i++)
    {
        double slack = slackAt(i);
        if (slack < 0.0)
        {
            maxX = std::max(maxX, -slack / tau);
            violations++;
        }
    }
    if (violations == 0) return 0.0;

    // Keep a reusable per-caller term array. Exp/expm1 dominates this
    // operation and is parallel; the final long-double sum remains in path
    // order, making the result independent of the OpenMP team size.
    thread_local std::vector<long double> terms;
    terms.resize(count);
    long double* termData = terms.data();

    // log(1 + sum(expm1(x))). expm1/log1p preserve precision near
    // zero; max shifting prevents overflow for severe violations.
    if (maxX < 50.0)
    {
        timingRunTeam(count, [&] {
            #pragma omp for schedule(static)
            for (std::ptrdiff_t i = 0;
                 i < static_cast<std::ptrdiff_t>(count); i++)
            {
                double slack = slackAt(i);
                termData[i] = slack < 0.0 ? std::expm1(-slack / tau) : 0.0L;
            }
        });

        long double sum = 0.0L;
        for (size_t i = 0; i < count; i++)
        {
            if (slackAt(i) < 0.0) sum += terms[i];
        }
        return std::log1p(static_cast<double>(sum));
    }

    long double scaled = std::exp(-maxX); // the anchor
    const long double removedOnes = std::exp(-maxX);
    timingRunTeam(count, [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t i = 0;
             i < static_cast<std::ptrdiff_t>(count); i++)
        {
            double slack = slackAt(i);
            termData[i] = slack < 0.0
                ? std::exp((-slack / tau) - maxX) - removedOnes
                : 0.0L;
        }
    });
    for (size_t i = 0; i < count; i++)
        if (slackAt(i) < 0.0) scaled += terms[i];
    return maxX + std::log(static_cast<double>(scaled));
}

} // namespace

double anchoredViolationLse(const std::vector<double>& slacks, double tau,
                            std::vector<double>* gradients)
{
    double logA = anchoredLseLogA(slacks.size(), tau,
                                  [&](size_t i) { return slacks[i]; });
    if (gradients)
    {
        gradients->assign(slacks.size(), 0.0);
        for (size_t i = 0; i < slacks.size(); i++)
            if (slacks[i] < 0.0)
                (*gradients)[i] = std::exp(-slacks[i] / tau - logA);
    }
    return -tau * logA;
}

double TimingEngine::setupLse(double tau) const
{
    double logA = anchoredLseLogA(paths.size(), tau,
        [&](size_t i) { return paths[i].setupSlack; });
    return -tau * logA;
}

double TimingEngine::holdLse(double tau) const
{
    double logA = anchoredLseLogA(paths.size(), tau,
        [&](size_t i) { return paths[i].holdSlack; });
    return -tau * logA;
}

double TimingEngine::objective() const
{
    return wSetupLse * setupLse(setupLseTau)
         + wHoldLse * holdLse(holdLseTau)
         - wArea * result.area - wFanout * result.fanoutPenalty;
}

double TimingEngine::selectionObjective() const
{
    return wSetupLse * setupLse(setupLseTauEnd)
         + wHoldLse * holdLse(holdLseTauEnd)
         - wArea * result.area - wFanout * result.fanoutPenalty;
}

void TimingEngine::zeroGrad()
{
    timingRunTeam(std::max(graph.size(), paths.size()), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];
            node->gradArrival[CI_SS] = node->gradArrival[CI_FF] = 0.0;
            node->gradDelay[CI_SS] = node->gradDelay[CI_FF] = 0.0;
            node->gradN = 0.0;
            node->gradFanout = 0.0;
            std::fill(node->gradU.begin(), node->gradU.end(), 0.0);
            std::fill(node->gradLogits.begin(), node->gradLogits.end(), 0.0);
            std::fill(node->typeInterpolation.familyLogitGradients.begin(),
                      node->typeInterpolation.familyLogitGradients.end(), 0.0);
            std::fill(node->typeInterpolation.familyIndexGradients.begin(),
                      node->typeInterpolation.familyIndexGradients.end(), 0.0);
            node->membership.zeroGrad();
        }

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(paths.size()); index++)
        {
            PathState& path = paths[index];
            path.gradSetupSlack = 0.0;
            path.gradHoldSlack = 0.0;
        }
    });
}

void Membership::backward()
{
    if (cand.empty()) return;

    double weightedGradient = 0.0;
    for (size_t parent = 0; parent < probSoft.size(); parent++)
        weightedGradient += gradProb[parent] * probSoft[parent];

    for (size_t parent = 0; parent < probSoft.size(); parent++)
        gradLogits[parent] = probSoft[parent]
                           * (gradProb[parent] - weightedGradient);
}

void TimingEngine::decodeTypeGrad(NodeState& node) const
{
    if (!typeInterp)
    {
        double weightedGradient = 0.0;
        for (size_t cell = 0; cell < node.Usoft.size(); cell++)
            weightedGradient += node.gradU[cell] * node.Usoft[cell];

        for (size_t cell = 0; cell < node.Usoft.size(); cell++)
            node.gradLogits[cell] = node.Usoft[cell]
                                   * (node.gradU[cell] - weightedGradient);
        return;
    }

    TypeInterpolation& interpolation = node.typeInterpolation;
    if (typeFamilies.empty()) return;

    double weightedGradient = 0.0;
    for (size_t familyIndex = 0; familyIndex < typeFamilies.size(); familyIndex++)
    {
        const std::vector<int>& family = typeFamilies[familyIndex];
        int cellIndex = std::lround(interpolation.familyIndices[familyIndex]);
        cellIndex = std::clamp(cellIndex, 0, int(family.size()) - 1);
        weightedGradient += interpolation.familyProbabilities[familyIndex]
                          * node.gradU[family[cellIndex]];
    }

    for (size_t familyIndex = 0; familyIndex < typeFamilies.size(); familyIndex++)
    {
        const std::vector<int>& family = typeFamilies[familyIndex];
        int cellIndex = std::lround(interpolation.familyIndices[familyIndex]);
        cellIndex = std::clamp(cellIndex, 0, int(family.size()) - 1);
        interpolation.familyLogitGradients[familyIndex] =
            interpolation.familyProbabilities[familyIndex]
            * (node.gradU[family[cellIndex]] - weightedGradient);
    }

    size_t selectedFamily = 0;
    for (size_t familyIndex = 1; familyIndex < typeFamilies.size(); familyIndex++)
        if (interpolation.familyProbabilities[familyIndex]
            > interpolation.familyProbabilities[selectedFamily])
            selectedFamily = familyIndex;

    const std::vector<int>& family = typeFamilies[selectedFamily];
    if (family.size() < 2) return;

    int cellIndex = std::lround(interpolation.familyIndices[selectedFamily]);
    cellIndex = std::clamp(cellIndex, 0, int(family.size()) - 1);
    int lowerCell = std::max(cellIndex - 1, 0);
    int upperCell = std::min(cellIndex + 1, int(family.size()) - 1);
    interpolation.familyIndexGradients[selectedFamily] =
        (node.gradU[family[upperCell]] - node.gradU[family[lowerCell]])
        / (upperCell - lowerCell);
}

void TimingEngine::deltaSlack()
{
    timingRunTeam(paths.size(), [&] {
        #pragma omp single
        {
            setupLseTermsScratch.resize(paths.size());
            holdLseTermsScratch.resize(paths.size());
            setupLseMaxScratch = holdLseMaxScratch = 0.0;
            setupLseViolationScratch = holdLseViolationScratch = 0;
            for (const PathState& path : paths)
            {
                if (path.setupSlack < 0.0)
                {
                    setupLseMaxScratch = std::max(
                        setupLseMaxScratch, -path.setupSlack / setupLseTau);
                    setupLseViolationScratch++;
                }
                if (path.holdSlack < 0.0)
                {
                    holdLseMaxScratch = std::max(
                        holdLseMaxScratch, -path.holdSlack / holdLseTau);
                    holdLseViolationScratch++;
                }
            }
        }
        prof().mark("dslack_serial_max");

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(paths.size()); index++)
        {
            const PathState& path = paths[index];
            setupLseTermsScratch[index] = path.setupSlack >= 0.0 ? 0.0L
                : setupLseMaxScratch < 50.0
                    ? std::expm1(-path.setupSlack / setupLseTau)
                    : std::exp((-path.setupSlack / setupLseTau)
                               - setupLseMaxScratch)
                        - std::exp(-setupLseMaxScratch);
            holdLseTermsScratch[index] = path.holdSlack >= 0.0 ? 0.0L
                : holdLseMaxScratch < 50.0
                    ? std::expm1(-path.holdSlack / holdLseTau)
                    : std::exp((-path.holdSlack / holdLseTau)
                               - holdLseMaxScratch)
                        - std::exp(-holdLseMaxScratch);
        }
        prof().mark("dslack_terms");

        #pragma omp single
        {
            long double setupSum = setupLseMaxScratch >= 50.0
                ? std::exp(-setupLseMaxScratch) : 0.0L;
            long double holdSum = holdLseMaxScratch >= 50.0
                ? std::exp(-holdLseMaxScratch) : 0.0L;
            for (size_t index = 0; index < paths.size(); index++)
            {
                if (paths[index].setupSlack < 0.0)
                    setupSum += setupLseTermsScratch[index];
                if (paths[index].holdSlack < 0.0)
                    holdSum += holdLseTermsScratch[index];
            }
            setupLogAScratch = setupLseViolationScratch == 0 ? 0.0
                : setupLseMaxScratch < 50.0
                    ? std::log1p(static_cast<double>(setupSum))
                    : setupLseMaxScratch
                        + std::log(static_cast<double>(setupSum));
            holdLogAScratch = holdLseViolationScratch == 0 ? 0.0
                : holdLseMaxScratch < 50.0
                    ? std::log1p(static_cast<double>(holdSum))
                    : holdLseMaxScratch
                        + std::log(static_cast<double>(holdSum));
        }
        prof().mark("dslack_serial_sum");

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(paths.size()); index++)
        {
            PathState& path = paths[index];
            path.gradSetupSlack = path.setupSlack < 0.0
                ? wSetupLse * std::exp(
                    -path.setupSlack / setupLseTau - setupLogAScratch)
                : 0.0;
            path.gradHoldSlack = path.holdSlack < 0.0
                ? wHoldLse * std::exp(
                    -path.holdSlack / holdLseTau - holdLogAScratch)
                : 0.0;
        }
        prof().mark("dslack_grad");
    });
}

void TimingEngine::deltaDataSkew()
{
    timingRunTeam(nodes.size(), [&] {
        #pragma omp for schedule(guided, 64)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(nodes.size()); index++)
        {
            NodeState& node = nodes[index];
            for (const PathEndpoint& endpoint : node.pathEndpoints)
            {
                const PathState& path = paths[endpoint.pathIndex];
                if (endpoint.launch)
                {
                    node.gradArrival[CI_SS] -= path.gradSetupSlack;
                    node.gradArrival[CI_FF] += path.gradHoldSlack;
                }
                else
                {
                    node.gradArrival[CI_SS] += path.gradSetupSlack;
                    node.gradArrival[CI_FF] -= path.gradHoldSlack;
                }
            }
        }
        prof().mark("d_data_skew");
    });
}

void TimingEngine::deltaBufferTree()
{
    timingRunTeam(graph.size(), [&] {
        for (size_t level = dependencyLevels.size(); level-- > 0;)
        {
            std::vector<NodeState*>& levelNodes = dependencyLevels[level];
            auto processNode = [&](std::ptrdiff_t index) {
                NodeState& node = *levelNodes[index];
                for (int corner = 0; corner < 2; corner++)
                {
                    // Reverse child order reproduces the former reverse-graph
                    // accumulation while avoiding cross-thread parent writes.
                    for (auto child = node.candidateChildren.rbegin();
                         child != node.candidateChildren.rend(); child++)
                    {
                        node.gradArrival[corner] +=
                            child->node->gradArrival[corner]
                            * child->node->membership.prob[child->parentIndex];
                    }
                    node.gradDelay[corner] += node.gradArrival[corner];
                    for (size_t parent = 0;
                         parent < node.membership.cand.size(); parent++)
                    {
                        NodeState* candidateParent = node.membership.cand[parent];
                        node.membership.gradProb[parent] +=
                            node.gradArrival[corner]
                            * candidateParent->arrival[corner];
                    }
                }
            };

            if (timingParallelLevel(levelNodes.size()))
            {
                #pragma omp for schedule(static)
                for (std::ptrdiff_t index = 0;
                     index < static_cast<std::ptrdiff_t>(levelNodes.size());
                     index++)
                    processNode(index);
            }
            else
            {
                #pragma omp single
                {
                    for (std::ptrdiff_t index = 0;
                         index < static_cast<std::ptrdiff_t>(levelNodes.size());
                         index++)
                        processNode(index);
                }
            }
            prof().mark("d_tree_level", int(level));
        }

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];
            double bufferCount = nEffFwd(node->n);
            double countGradient = nEffGrad(node->n);
            double serialCount = std::max(bufferCount - 1.0, 0.0);
            double driverCount = std::min(bufferCount, 1.0);
            double serialCountGradient =
                bufferCount >= 1.0 ? countGradient : 0.0;
            double driverCountGradient =
                bufferCount < 1.0 ? countGradient : 0.0;

            for (int corner = 0; corner < 2; corner++)
            {
                double unitFanoutDelay = 0.0;
                double drivenFanoutDelay = 0.0;
                double drivenFanoutSlope = 0.0;

                for (size_t cell = 0; cell < bufLib.size(); cell++)
                {
                    int row = static_cast<int>(cell) * 2 + corner;
                    const double* delayTable =
                        delayTableData.data() + delayRowOffset[row];
                    double cellSlope = 0.0;
                    double unitDelay = unitDelayTable[row];
                    double drivenDelay =
                        interpDelayRaw(delayTable, delayRowLength[row],
                                       node->fanout, &cellSlope);

                    unitFanoutDelay += node->U[cell] * unitDelay;
                    drivenFanoutDelay += node->U[cell] * drivenDelay;
                    drivenFanoutSlope += node->U[cell] * cellSlope;
                    node->gradU[cell] += node->gradDelay[corner]
                        * (serialCount * unitDelay
                           + driverCount * drivenDelay);
                }

                node->gradN += node->gradDelay[corner]
                    * (serialCountGradient * unitFanoutDelay
                       + driverCountGradient * drivenFanoutDelay);
                node->gradFanout += node->gradDelay[corner]
                    * driverCount * drivenFanoutSlope;
            }
        }
        prof().mark("d_delay");
    });
}

void TimingEngine::deltaArea()
{
    timingRunTeam(graph.size(), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];
            double bufferCount = nEffFwd(node->n);
            double countGradient = nEffGrad(node->n);
            for (size_t cell = 0; cell < bufLib.size(); cell++)
            {
                double cellArea = cellAreaTable[cell];
                node->gradU[cell] -= wArea * bufferCount * cellArea;
                node->gradN -=
                    wArea * countGradient * node->U[cell] * cellArea;
            }
        }
    });
}

void TimingEngine::deltaFanoutPenalty()
{
    if (wFanout == 0.0) return;

    timingRunTeam(nodes.size(), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(nodes.size()); index++)
        {
            NodeState& node = nodes[index];
            if (!node.cell->isBuffer()) continue;

            double violation = node.fanout - expectedMaxFanout(node.U);
            if (violation <= 0.0) continue;

            double penaltyGradient = wFanout * fanoutPow
                * std::pow(violation, fanoutPow - 1.0);
            node.gradFanout -= penaltyGradient;
            for (size_t cell = 0; cell < bufLib.size(); cell++)
                node.gradU[cell] +=
                    penaltyGradient * cellMaxFanoutTable[cell];
        }
    });
}

void TimingEngine::deltaFanout()
{
    timingRunTeam(graph.size(), [&] {
        for (std::vector<NodeState*>& levelNodes : dependencyLevels)
        {
            auto processNode = [&](std::ptrdiff_t index) {
                NodeState* node = levelNodes[index];
                double bufferCount = nEffFwd(node->n);
                double loadGradient = 0.0;
                for (size_t parent = 0;
                     parent < node->membership.cand.size(); parent++)
                {
                    NodeState* candidateParent =
                        node->membership.cand[parent];
                    loadGradient += candidateParent->gradFanout
                                  * node->membership.prob[parent];
                    node->membership.gradProb[parent] +=
                        candidateParent->gradFanout * node->load;
                }

                double uncappedLoad = std::min(bufferCount, 1.0)
                    + std::max(1.0 - bufferCount, 0.0) * node->fanout;
                if (uncappedLoad <= node->fanout)
                {
                    node->gradFanout += loadGradient
                                      * std::max(1.0 - bufferCount, 0.0);
                    if (bufferCount < 1.0)
                        node->gradN += loadGradient * nEffGrad(node->n)
                                     * (1.0 - node->fanout);
                }
                else
                {
                    node->gradFanout += loadGradient;
                }
            };

            if (timingParallelLevel(levelNodes.size()))
            {
                #pragma omp for schedule(static)
                for (std::ptrdiff_t index = 0;
                     index < static_cast<std::ptrdiff_t>(levelNodes.size());
                     index++)
                    processNode(index);
            }
            else
            {
                #pragma omp single
                {
                    for (std::ptrdiff_t index = 0;
                         index < static_cast<std::ptrdiff_t>(levelNodes.size());
                         index++)
                        processNode(index);
                }
            }
            prof().mark("d_fanout_level", int(&levelNodes - dependencyLevels.data()));
        }
    });
}

void TimingEngine::deltaLogits()
{
    timingRunTeam(graph.size(), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];
            decodeTypeGrad(*node);
            node->membership.backward();
        }
    });
}

void TimingEngine::backward()
{
    timingRunTeam(std::max(graph.size(), paths.size()), [&] {
        deltaSlack();
        deltaDataSkew();
        deltaBufferTree();
        deltaArea();
        deltaFanoutPenalty();
        deltaFanout();
        deltaLogits();
    });
}

void TimingEngine::zeroGradAndBackward()
{
    timingRunTeam(std::max(graph.size(), paths.size()), [&] {
        zeroGrad();
        prof().mark("zero_grad");
        deltaSlack();
        deltaDataSkew();
        deltaBufferTree();
        deltaArea();
        prof().mark("d_area");
        deltaFanoutPenalty();
        deltaFanout();
        deltaLogits();
        prof().mark("d_logits");
    });
}
