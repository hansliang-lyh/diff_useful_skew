#include "timing_engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <queue>

#include "connection_pruning.h"
#include "parallel.h"
#include "prof.h"

TimingEngine::TimingEngine(ClockTree* tree, Liberty* lib, TimingReport* ssReport, TimingReport* ffReport)
    : tree(tree), lib(lib), ssReport(ssReport), ffReport(ffReport) {}

double interpDelay(const std::vector<double>& table, double fanout, double* slope)
{
    return interpDelayRaw(table.data(), static_cast<int>(table.size()),
                          fanout, slope);
}

// Round a row count up to a whole cache line's worth of doubles.
static int padToCacheLine(int doubles)
{
    constexpr int doublesPerLine = 64 / static_cast<int>(sizeof(double));
    if (doubles <= 0) return 0;
    return ((doubles + doublesPerLine - 1) / doublesPerLine) * doublesPerLine;
}

void TimingEngine::bindNodeRows(NodeState& node)
{
    TypeInterpolation& interpolation = node.typeInterpolation;

    if (typeArena.empty())
    {
        node.logits = node.U = node.Usoft = node.gradU = node.gradLogits = Row();
    }
    else
    {
        double* base = typeArena.data()
            + static_cast<size_t>(node.paramIndex) * typeBlock;
        node.logits     = Row(base + ROW_LOGITS     * typeStride, typeStride);
        node.U          = Row(base + ROW_U          * typeStride, typeStride);
        node.Usoft      = Row(base + ROW_USOFT      * typeStride, typeStride);
        node.gradU      = Row(base + ROW_GRADU      * typeStride, typeStride);
        node.gradLogits = Row(base + ROW_GRADLOGITS * typeStride, typeStride);
    }

    if (familyArena.empty())
    {
        interpolation.familyLogits = interpolation.familyLogitGradients =
            interpolation.familyProbabilities = interpolation.familyIndices =
            interpolation.familyIndexGradients = Row();
    }
    else
    {
        double* base = familyArena.data()
            + static_cast<size_t>(node.paramIndex) * familyBlock;
        interpolation.familyLogits =
            Row(base + FROW_LOGITS * familyStride, familyStride);
        interpolation.familyLogitGradients =
            Row(base + FROW_LOGIT_GRAD * familyStride, familyStride);
        interpolation.familyProbabilities =
            Row(base + FROW_PROB * familyStride, familyStride);
        interpolation.familyIndices =
            Row(base + FROW_INDEX * familyStride, familyStride);
        interpolation.familyIndexGradients =
            Row(base + FROW_INDEX_GRAD * familyStride, familyStride);
    }
}

void TimingEngine::allocateParamArena(bool preserve)
{
    typeStride = bufLib.size();
    familyStride = typeFamilies.size();
    typeBlock = padToCacheLine(ROW_TYPE_TOTAL * typeStride);
    familyBlock = padToCacheLine(FROW_TOTAL * familyStride);

    // Nodes keep indices 0..n-1 across a grow, so their arena prefix survives
    // a resize and only the appended slot region needs initialising.
    int next = 0;
    for (NodeState& node : nodes) node.paramIndex = next++;
    for (NodeState& node : nodes)
        for (NodeState& slot : node.slots) slot.paramIndex = next++;
    paramCount = next;

    size_t typeSize = static_cast<size_t>(paramCount) * typeBlock;
    size_t familySize = static_cast<size_t>(paramCount) * familyBlock;
    if (preserve)
    {
        typeArena.resize(typeSize, 0.0);
        familyArena.resize(familySize, 0.0);
    }
    else
    {
        typeArena.assign(typeSize, 0.0);
        familyArena.assign(familySize, 0.0);
    }

    // resize/assign may have moved the buffers; every Row must be rebound.
    for (NodeState& node : nodes)
    {
        bindNodeRows(node);
        for (NodeState& slot : node.slots) bindNodeRows(slot);
    }
}

void TimingEngine::buildLibraryTables()
{
    int typeCount = bufLib.size();
    delayRowOffset.assign(typeCount * 2, 0);
    delayRowLength.assign(typeCount * 2, 0);
    unitDelayTable.assign(typeCount * 2, 0.0);
    cellAreaTable.assign(typeCount, 0.0);
    cellMaxFanoutTable.assign(typeCount, 0);

    size_t total = 0;
    for (int type = 0; type < typeCount; type++)
        for (int corner = 0; corner < 2; corner++)
            total += bufLib[type]->delays(Corner(corner)).size();
    delayTableData.assign(total, 0.0);

    size_t cursor = 0;
    for (int type = 0; type < typeCount; type++)
    {
        cellAreaTable[type] = bufLib[type]->area();
        cellMaxFanoutTable[type] = bufLib[type]->maxFanout();
        for (int corner = 0; corner < 2; corner++)
        {
            const std::vector<double>& table = bufLib[type]->delays(Corner(corner));
            int row = type * 2 + corner;
            delayRowOffset[row] = cursor;
            delayRowLength[row] = table.size();
            std::copy(table.begin(), table.end(),
                      delayTableData.begin() + cursor);
            cursor += table.size();
            unitDelayTable[row] =
                interpDelayRaw(delayTableData.data() + delayRowOffset[row],
                               delayRowLength[row], 1.0, nullptr);
        }
    }
}

template <typename In, typename Out>
static void softmaxInto(const In& logits, Out& probabilities)
{
    if (logits.empty()) return;

    double maxLogit = logits[0];
    for (double logit : logits) maxLogit = std::max(maxLogit, logit);

    double sum = 0.0;
    probabilities.resize(logits.size());
    for (size_t index = 0; index < logits.size(); index++)
    {
        probabilities[index] = std::exp(logits[index] - maxLogit);
        sum += probabilities[index];
    }
    for (double& probability : probabilities) probability /= sum;
}

template <typename In, typename Out>
static int hardenInto(const In& probabilities, Out& oneHot)
{
    oneHot.assign(probabilities.size(), 0.0);
    if (probabilities.empty()) return 0;

    int selected = 0;
    for (size_t index = 1; index < probabilities.size(); index++)
        if (probabilities[index] > probabilities[selected]) selected = index;
    oneHot[selected] = 1.0;
    return selected;
}

template <typename In>
static int argmax(const In& values)
{
    if (values.empty()) return 0;

    int selected = 0;
    for (size_t index = 1; index < values.size(); index++)
        if (values[index] > values[selected]) selected = index;
    return selected;
}

void Membership::forward()
{
    argParent = nullptr;
    if (cand.empty()) return;

    softmaxInto(logits, probSoft);
    int selected = hardenInto(probSoft, prob);
    argParent = cand[selected];
}

static void initializeTypeInterpolation(TypeInterpolation& interpolation, int familyCount)
{
    interpolation.familyLogits.assign(familyCount, 0.0);
    interpolation.familyLogitGradients.assign(familyCount, 0.0);
    interpolation.familyProbabilities.assign(familyCount, 0.0);
    interpolation.familyIndices.assign(familyCount, 0.0);
    interpolation.familyIndexGradients.assign(familyCount, 0.0);
}

int TimingEngine::selectedFamilyCell(const TypeInterpolation& interpolation) const
{
    if (typeFamilies.empty()) return 0;

    int selectedFamily = 0;
    for (size_t family = 1; family < typeFamilies.size(); family++)
        if (interpolation.familyLogits[family] > interpolation.familyLogits[selectedFamily])
            selectedFamily = family;

    int familySize = typeFamilies[selectedFamily].size();
    int cellPosition = std::lround(interpolation.familyIndices[selectedFamily]);
    cellPosition = std::clamp(cellPosition, 0, familySize - 1);
    return typeFamilies[selectedFamily][cellPosition];
}

int TimingEngine::encodeType(NodeState& node) const
{
    if (!typeInterp)
    {
        softmaxInto(node.logits, node.Usoft);
        return hardenInto(node.Usoft, node.U);
    }

    node.U.assign(node.logits.size(), 0.0);
    node.Usoft.assign(node.logits.size(), 0.0);
    if (typeFamilies.empty()) return 0;

    softmaxInto(node.typeInterpolation.familyLogits,
                node.typeInterpolation.familyProbabilities);
    int selectedCell = selectedFamilyCell(node.typeInterpolation);
    node.U[selectedCell] = 1.0;
    node.Usoft[selectedCell] = 1.0;
    return selectedCell;
}

void TimingEngine::syncU()
{
    timingRunTeam(graph.size(), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];
            node->membership.forward();
            node->cellIdx = encodeType(*node);
        }
    });
}

void TimingEngine::syncHardChoices()
{
    timingRunTeam(graph.size(), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];

            Membership& membership = node->membership;
            membership.argParent = nullptr;
            if (!membership.cand.empty())
            {
                int selectedParent = argmax(membership.logits);
                membership.prob.assign(membership.logits.size(), 0.0);
                membership.prob[selectedParent] = 1.0;
                membership.argParent = membership.cand[selectedParent];
            }

            int selectedCell = typeInterp
                ? selectedFamilyCell(node->typeInterpolation)
                : argmax(node->logits);
            node->U.assign(node->logits.size(), 0.0);
            if (!node->U.empty()) node->U[selectedCell] = 1.0;
            node->cellIdx = selectedCell;
        }
    });
}

void TimingEngine::build()
{
    bufLib.clear();
    bufLibIndex.clear();
    for (auto& entry : lib->cellTypes)
    {
        bufLibIndex[entry.first] = bufLib.size();
        bufLib.push_back(&entry.second);
    }
    buildLibraryTables();

    std::map<int, std::vector<int>> familiesByMaxFanout;
    for (size_t type = 0; type < bufLib.size(); type++)
        familiesByMaxFanout[bufLib[type]->maxFanout()].push_back(type);

    typeFamilies.clear();
    for (auto& entry : familiesByMaxFanout)
    {
        std::vector<int>& family = entry.second;
        std::sort(family.begin(), family.end(), [&](int leftType, int rightType) {
            return interpDelay(bufLib[leftType]->delays(Corner::SS), 1.0, nullptr)
                 < interpDelay(bufLib[rightType]->delays(Corner::SS), 1.0, nullptr);
        });
        typeFamilies.push_back(family);
    }

    int familyCount = typeFamilies.size();
    std::vector<int> familyOfType(bufLib.size(), 0);
    std::vector<int> positionInFamily(bufLib.size(), 0);
    for (int family = 0; family < familyCount; family++)
    {
        for (size_t position = 0; position < typeFamilies[family].size(); position++)
        {
            int type = typeFamilies[family][position];
            familyOfType[type] = family;
            positionInFamily[type] = position;
        }
    }

    nodes.clear();
    stateOf.clear();
    nodes.reserve(tree->cells.size());

    std::queue<Cell*> bfs;
    bfs.push(tree->root);
    while (!bfs.empty())
    {
        Cell* cell = bfs.front();
        bfs.pop();

        nodes.push_back(NodeState());
        NodeState* state = &nodes.back();
        state->cell = cell; state->orgParent = (cell->parent ? stateOf[cell->parent] : nullptr);
        stateOf[cell] = state;

        if (state->orgParent)
        {
            state->membership.cand.push_back(state->orgParent);
            size_t candidateCount = state->membership.cand.size();
            state->membership.logits.assign(candidateCount, 0.0);
            state->membership.logits[0] = 4.0;
            state->membership.prob.assign(candidateCount, 0.0);
            state->membership.prob[0] = 1.0; state->membership.probSoft = state->membership.prob;
            state->membership.gradProb.assign(candidateCount, 0.0);
            state->membership.gradLogits.assign(candidateCount, 0.0);
        }
        for (Cell* child : cell->children) bfs.push(child);
    }

    // Parameters live in the engine-wide arena, so they can only be written
    // once every node exists and the arena has been sized and bound. A fresh
    // allocation is zeroed, which is the initial value for every row except
    // the explicit ones set below.
    allocateParamArena(false);
    for (NodeState& state : nodes)
    {
        Cell* cell = state.cell;
        initializeTypeInterpolation(state.typeInterpolation, familyCount);

        // Reproduce the original discrete design: U one-hot on the current
        // buffer type, n = 1 for an existing buffer, n = 0 for root / sink.
        if (cell->isBuffer())
        {
            int type = bufLibIndex[static_cast<Buffer*>(cell)->type];
            state.U[type] = 1.0;
            state.logits[type] = 4.0;
            int family = familyOfType[type];
            state.typeInterpolation.familyLogits[family] = 4.0;
            state.typeInterpolation.familyIndices[family] = positionInFamily[type];
            state.n = 1.0;
            bool inserted = cell->name.rfind("NEW_BUF", 0) == 0;
            state.nMin = inserted ? 0.0 : 1.0;
        }
        else
        {
            if (!bufLib.empty()) state.U.assign(bufLib.size(), 1.0 / bufLib.size());
            state.n = 0.0; state.nMin = 0.0;
        }
    }

    buildGraph();
    forward_fanout();

    periodSS = ssReport->clockPeriod; periodFF = ffReport->clockPeriod;

    paths.clear();
    paths.reserve(ssReport->paths.size());
    for (size_t index = 0; index < ssReport->paths.size(); index++)
    {
        PathState path;
        path.path = &ssReport->paths[index];
        path.launch = stateOf[tree->findCell(path.path->launchDFF)];
        path.capture = stateOf[tree->findCell(path.path->captureDFF)];
        path.dataSS = ssReport->paths[index].dataPathDelay;
        path.dataFF = ffReport->paths[index].dataPathDelay;
        path.capture->pathEndpoints.push_back({index, false});
        path.launch->pathEndpoints.push_back({index, true});
        paths.push_back(path);
    }
}

static void buildConnections(TimingEngine& engine,
                             const std::vector<int>& slotCounts)
{
    int familyCount = engine.typeFamilies.size();
    std::vector<int> familyOfType(engine.bufLib.size(), 0);
    std::vector<int> positionInFamily(engine.bufLib.size(), 0);
    for (int family = 0; family < familyCount; family++)
    {
        for (size_t position = 0;
             position < engine.typeFamilies[family].size(); position++)
        {
            int type = engine.typeFamilies[family][position];
            familyOfType[type] = family;
            positionInFamily[type] = position;
        }
    }

    for (size_t nodeIndex = 0; nodeIndex < engine.nodes.size(); nodeIndex++)
    {
        NodeState& state = engine.nodes[nodeIndex];
        int childCount = state.cell->children.size();
        int slotCount = slotCounts[nodeIndex];
        state.slots.assign(slotCount, NodeState());
        for (NodeState& slot : state.slots) slot.n = 0.0;

        for (int parentPosition = 0; parentPosition < slotCount; parentPosition++)
        {
            int candidateChildren = (childCount - parentPosition) / 2;
            for (int offset = 0; offset < candidateChildren; offset++)
            {
                int childPosition = parentPosition + offset + 1;
                if (childPosition > slotCount) break;
                NodeState* parent = parentPosition == 0
                                  ? &state : &state.slots[parentPosition - 1];
                state.slots[childPosition - 1].membership.cand.push_back(parent);
            }
        }

        for (NodeState& slot : state.slots)
        {
            if (slot.membership.cand.empty()) slot.membership.cand.push_back(&state);
            size_t candidateCount = slot.membership.cand.size();
            slot.membership.logits.assign(candidateCount, 0.0);
            slot.membership.prob.assign(candidateCount, 1.0 / candidateCount);
            slot.membership.probSoft = slot.membership.prob;
            slot.membership.gradProb.assign(candidateCount, 0.0);
            slot.membership.gradLogits.assign(candidateCount, 0.0);
        }

        if (state.orgParent)
        {
            for (NodeState& slot : state.orgParent->slots)
                state.membership.cand.push_back(&slot);
            size_t candidateCount = state.membership.cand.size();
            state.membership.logits.resize(candidateCount, 0.0);
            state.membership.prob.resize(candidateCount, 0.0);
            state.membership.probSoft = state.membership.prob;
            state.membership.gradProb.resize(candidateCount, 0.0);
            state.membership.gradLogits.resize(candidateCount, 0.0);
        }
    }

    // Slots exist now, so the arena can be grown to cover them. Growing keeps
    // the node prefix, whose parameters build() already wrote, and zeroes the
    // appended slot region.
    engine.allocateParamArena(true);

    for (NodeState& state : engine.nodes)
        for (NodeState& slot : state.slots)
        {
            slot.logits.assign(engine.bufLib.size(), 0.0);
            slot.U.assign(engine.bufLib.size(), 1.0 / engine.bufLib.size());
            std::copy(slot.U.begin(), slot.U.end(), slot.Usoft.begin());
            slot.gradLogits.assign(engine.bufLib.size(), 0.0);
            slot.gradU.assign(engine.bufLib.size(), 0.0);
            initializeTypeInterpolation(slot.typeInterpolation, familyCount);

            int selectedType = 0;
            for (size_t type = 1; type < slot.U.size(); type++)
                if (slot.U[type] > slot.U[selectedType]) selectedType = type;
            int family = familyOfType[selectedType];
            slot.typeInterpolation.familyLogits[family] = 4.0;
            slot.typeInterpolation.familyIndices[family] = positionInFamily[selectedType];
        }

    engine.buildGraph();
    engine.forward_fanout();
}

void TimingEngine::build_full_connection()
{
    std::vector<int> slotCounts(nodes.size(), 0);
    for (size_t node = 0; node < nodes.size(); node++)
        slotCounts[node] = std::max(int(nodes[node].cell->children.size()) - 2, 0);
    buildConnections(*this, slotCounts);
}

void TimingEngine::build_pruned_connection()
{
    ConnectionPruningMode pruningMode = ConnectionPruningMode::Adaptive;
    if (const char* mode = std::getenv("TOPOLOGY_CONNECTION_PRUNE"))
    {
        // "full" skips pruning: every buffer gets max(children - 2, 0) slots.
        // It exists so the GPU prototype (gpu/) can get golden data for the
        // unpruned graph it optimizes; it is too slow for the contest budget.
        if (std::strcmp(mode, "full") == 0)
        {
            std::fprintf(stderr, "[pruned] mode=full (no pruning)\n");
            build_full_connection();
            return;
        }
        if (std::strcmp(mode, "legacy") == 0)
            pruningMode = ConnectionPruningMode::Legacy;
        else if (std::strcmp(mode, "adaptive") != 0)
            std::fprintf(stderr,
                         "WARNING: unknown TOPOLOGY_CONNECTION_PRUNE=%s; using adaptive\n",
                         mode);
    }

    forward();

    double infinity = std::numeric_limits<double>::infinity();
    double setupAvailable = periodSS - 0.08 * periodSS;
    std::vector<double> required(nodes.size(), infinity);
    for (const PathState& path : paths)
    {
        size_t launch = path.launch - nodes.data();
        double arrival = path.capture->arrival[CI_SS]
                       + setupAvailable - path.dataSS;
        required[launch] = std::min(required[launch], arrival);
    }
    for (size_t node = 0; node < nodes.size(); node++)
        if (nodes[node].cell->isDFF() && !std::isfinite(required[node]))
            required[node] = nodes[node].arrival[CI_SS];

    std::vector<double> subtreeMin(nodes.size(), infinity);
    std::vector<double> subtreeMax(nodes.size(), -infinity);
    std::vector<char> subtreeCritical(nodes.size(), 0);
    for (const PathState& path : paths)
    {
        if (path.setupSlack >= 0.0 && path.holdSlack >= 0.0) continue;
        subtreeCritical[path.launch - nodes.data()] = 1;
        subtreeCritical[path.capture - nodes.data()] = 1;
    }
    for (size_t node = nodes.size(); node-- > 0;)
    {
        NodeState& state = nodes[node];
        if (state.cell->isDFF())
            subtreeMin[node] = subtreeMax[node] = required[node];
        if (!std::isfinite(subtreeMin[node]) || !state.orgParent) continue;

        size_t parent = state.orgParent - nodes.data();
        subtreeMin[parent] = std::min(subtreeMin[parent], subtreeMin[node]);
        subtreeMax[parent] = std::max(subtreeMax[parent], subtreeMax[node]);
        subtreeCritical[parent] = subtreeCritical[parent] || subtreeCritical[node];
    }

    std::vector<ConnectionPruningCandidate> candidates;
    size_t fullSlotTotal = 0;
    for (size_t node = 0; node < nodes.size(); node++)
    {
        int fullSlots = std::max(int(nodes[node].cell->children.size()) - 2, 0);
        if (!nodes[node].cell->isBuffer() || fullSlots == 0
            || !std::isfinite(subtreeMin[node]))
            continue;
        bool fanoutPressure = nodes[node].fanout
                           > bufLib[nodes[node].cellIdx]->maxFanout();
        candidates.push_back({node, subtreeMax[node] - subtreeMin[node], fullSlots,
                              subtreeCritical[node] != 0, fanoutPressure});
        fullSlotTotal += fullSlots;
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const ConnectionPruningCandidate& left,
                 const ConnectionPruningCandidate& right) {
        if (left.spread != right.spread) return left.spread > right.spread;
        return left.node < right.node;
    });

    ConnectionPruningAllocation allocation =
        allocateConnectionSlots(nodes.size(), candidates, pruningMode);

    auto connectionCount = [&](const std::vector<int>& slotCounts) {
        size_t count = 0;
        for (size_t node = 0; node < nodes.size(); node++)
        {
            if (nodes[node].orgParent)
                count += 1 + slotCounts[nodes[node].orgParent - nodes.data()];
            int childCount = nodes[node].cell->children.size();
            int slotCount = slotCounts[node];
            for (int childPosition = 1; childPosition <= slotCount; childPosition++)
            {
                int parents = 0;
                for (int parentPosition = 0; parentPosition < childPosition; parentPosition++)
                    if (childPosition <= parentPosition + (childCount - parentPosition) / 2)
                        parents++;
                count += std::max(parents, 1);
            }
        }
        return count;
    };
    std::vector<int> fullSlotCounts(nodes.size(), 0);
    for (const ConnectionPruningCandidate& candidate : candidates)
        fullSlotCounts[candidate.node] = candidate.fullSlots;
    size_t prunedConnections = connectionCount(allocation.slotCounts);
    size_t fullConnections = connectionCount(fullSlotCounts);

    std::fprintf(stderr,
                 "[pruned] mode=%s buffers=%zu full=%zu half=%zu one=%zu zero=%zu"
                 " protected_timing=%zu protected_fanout=%zu slots=%zu/%zu"
                 " connections=%zu/%zu\n",
                 pruningMode == ConnectionPruningMode::Adaptive ? "adaptive" : "legacy",
                 candidates.size(), allocation.fullCount, allocation.halfCount,
                 allocation.oneCount, allocation.zeroCount, allocation.timingProtected,
                 allocation.fanoutProtected, allocation.slotTotal, fullSlotTotal,
                 prunedConnections, fullConnections);
    buildConnections(*this, allocation.slotCounts);
}

void TimingEngine::buildGraph()
{
    graph.clear();
    graph.reserve(nodes.size());
    for (NodeState& node : nodes)
    {
        graph.push_back(&node);
        for (NodeState& slot : node.slots) graph.push_back(&slot);
    }

    dependencyLevels.clear();
    for (NodeState* node : graph)
    {
        node->candidateChildren.clear();
        node->activeChildren.clear();
        node->dependencyLevel = 0;
    }
    for (NodeState* node : graph)
    {
        for (size_t parentIndex = 0;
             parentIndex < node->membership.cand.size(); parentIndex++)
        {
            NodeState* parent = node->membership.cand[parentIndex];
            node->dependencyLevel = std::max(node->dependencyLevel,
                                             parent->dependencyLevel + 1);
            parent->candidateChildren.push_back({node, parentIndex});
        }
        if (dependencyLevels.size() <= static_cast<size_t>(node->dependencyLevel))
            dependencyLevels.resize(node->dependencyLevel + 1);
        dependencyLevels[node->dependencyLevel].push_back(node);
    }
}

ForwardResult TimingEngine::forward(bool hardChoicesOnly)
{
    timingRunTeam(std::max(graph.size(), paths.size()), [&] {
        if (hardChoicesOnly)
            syncHardChoices();
        else
            syncU();
        prof().mark("sync_choices");
        forward_fanout();
        compute_buffer_tree();
        compute_data_skew();
        compute_slack();
        compute_area();
        compute_fanout_penalty();
    });
    return result;
}

void TimingEngine::forward_fanout()
{
    timingRunTeam(graph.size(), [&] {
        // Each parent filters its own static candidate list, so the rebuild
        // parallelises without races or atomics. candidateChildren was built
        // in graph order, so the surviving subsequence matches what the former
        // serial scatter produced -- the reverse-iterated fanout sum below
        // depends on that order for bit-identical results.
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* parent = graph[index];
            parent->activeChildren.clear();
            for (const CandidateChild& candidate : parent->candidateChildren)
                if (candidate.node->membership.argParent == parent)
                    parent->activeChildren.push_back(candidate.node);
        }

        prof().mark("fanout_prep");
        for (size_t level = dependencyLevels.size(); level-- > 0;)
        {
            std::vector<NodeState*>& levelNodes = dependencyLevels[level];
            auto processNode = [&](std::ptrdiff_t index) {
                NodeState* node = levelNodes[index];
                node->fanout = node->cell && node->cell->children.empty()
                             ? 1.0 : 0.0;
                for (auto child = node->activeChildren.rbegin();
                     child != node->activeChildren.rend(); child++)
                    node->fanout += (*child)->load;

                double effectiveN = nEffFwd(node->n);
                node->load = std::min(
                    std::min(effectiveN, 1.0) +
                        std::max(1.0 - effectiveN, 0.0) * node->fanout,
                    node->fanout);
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
            prof().mark("fanout_level", int(level));
        }
    });
}

void TimingEngine::compute_buffer_tree()
{
    timingRunTeam(graph.size(), [&] {
        for (std::vector<NodeState*>& levelNodes : dependencyLevels)
        {
            auto processNode = [&](std::ptrdiff_t index) {
                NodeState& node = *levelNodes[index];
                double effectiveN = nEffFwd(node.n);
                double chainedBuffers = std::max(effectiveN - 1.0, 0.0);
                double driver = std::min(effectiveN, 1.0);
                for (int corner = 0; corner < 2; corner++)
                {
                    int row = node.cellIdx * 2 + corner;
                    const double* delayTable =
                        delayTableData.data() + delayRowOffset[row];
                    node.delay[corner] =
                        chainedBuffers * unitDelayTable[row]
                        + driver
                            * interpDelayRaw(delayTable, delayRowLength[row],
                                             node.fanout, nullptr);
                    node.arrival[corner] = node.delay[corner]
                        + (node.membership.argParent
                            ? node.membership.argParent->arrival[corner] : 0.0);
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
            prof().mark("tree_level", int(&levelNodes - dependencyLevels.data()));
        }
    });
}

void TimingEngine::compute_data_skew()
{
    timingRunTeam(paths.size(), [&] {
        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(paths.size()); index++)
        {
            PathState& path = paths[index];
            path.skew[CI_SS] =
                path.capture->arrival[CI_SS] - path.launch->arrival[CI_SS];
            path.skew[CI_FF] =
                path.capture->arrival[CI_FF] - path.launch->arrival[CI_FF];
        }
        prof().mark("data_skew");
    });
}

void TimingEngine::compute_slack()
{
    timingRunTeam(paths.size(), [&] {
        const double setupTime = 0.08 * periodSS;
        const double holdTime = 0.05 * periodFF;

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(paths.size()); index++)
        {
            PathState& path = paths[index];
            path.setupSlack =
                periodSS - setupTime - path.dataSS + path.skew[CI_SS];
            path.holdSlack =
                path.dataFF - holdTime - path.skew[CI_FF];
        }
        prof().mark("slack_parallel");

        #pragma omp single
        {
            double setupTNS = 0.0, holdTNS = 0.0;
            double setupWNS = 0.0, holdWNS = 0.0;
            setupWorst = -1;
            holdWorst = -1;
            for (size_t index = 0; index < paths.size(); index++)
            {
                const PathState& path = paths[index];
                if (path.setupSlack < 0.0) setupTNS += path.setupSlack;
                if (path.holdSlack < 0.0) holdTNS += path.holdSlack;
                if (path.setupSlack < setupWNS)
                {
                    setupWNS = path.setupSlack;
                    setupWorst = index;
                }
                if (path.holdSlack < holdWNS)
                {
                    holdWNS = path.holdSlack;
                    holdWorst = index;
                }
            }
            result.setupTNS = setupTNS;
            result.holdTNS = holdTNS;
            result.setupWNS = setupWNS;
            result.holdWNS = holdWNS;
        }
        prof().mark("slack_serial");
    });
}

void TimingEngine::compute_area()
{
    timingRunTeam(graph.size(), [&] {
        #pragma omp single
        {
            areaTermsScratch.resize(graph.size());
        }

        #pragma omp for schedule(static)
        for (std::ptrdiff_t index = 0;
             index < static_cast<std::ptrdiff_t>(graph.size()); index++)
        {
            NodeState* node = graph[index];
            areaTermsScratch[index] =
                nEffFwd(node->n) * cellAreaTable[node->cellIdx];
        }

        #pragma omp single
        {
            double area = 0.0;
            for (double term : areaTermsScratch) area += term;
            result.area = area;
        }
        prof().mark("area");
    });
}

double TimingEngine::expectedMaxFanout(const Row& U) const
{
    double expected = 0.0;
    for (size_t type = 0; type < bufLib.size(); type++)
    {
        double maxFanout = cellMaxFanoutTable[type];
        if (roughFanoutCap > 0 && maxFanout > roughFanoutCap)
            maxFanout = roughFanoutCap;
        expected += U[type] * maxFanout;
    }
    return expected;
}

void TimingEngine::compute_fanout_penalty()
{
    timingRunTeam(nodes.size(), [&] {
        if (wFanout == 0.0)
        {
            #pragma omp single
            {
                result.fanoutPenalty = 0.0;
            }
        }
        else
        {
            #pragma omp single
            {
                fanoutPenaltyTermsScratch.resize(nodes.size());
            }

            #pragma omp for schedule(static)
            for (std::ptrdiff_t index = 0;
                 index < static_cast<std::ptrdiff_t>(nodes.size()); index++)
            {
                NodeState& node = nodes[index];
                double term = 0.0;
                if (node.cell->isBuffer())
                {
                    double violation =
                        node.fanout - expectedMaxFanout(node.U);
                    if (violation > 0.0)
                        term = std::pow(violation, fanoutPow);
                }
                fanoutPenaltyTermsScratch[index] = term;
            }

            #pragma omp single
            {
                double penalty = 0.0;
                for (double term : fanoutPenaltyTermsScratch) penalty += term;
                result.fanoutPenalty = penalty;
            }
        }
    });
}
