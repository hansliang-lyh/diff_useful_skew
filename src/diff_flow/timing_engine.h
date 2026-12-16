#ifndef TIMING_ENGINE_H
#define TIMING_ENGINE_H

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <vector>

#include "clock_tree.h"
#include "liberty.h"
#include "timing_node.h"
#include "timing_path.h"

struct ForwardResult
{
    double area = 0;
    double setupTNS = 0;
    double setupWNS = 0;
    double holdTNS = 0;
    double holdWNS = 0;
    double fanoutPenalty = 0;
};

double contestScore(const ForwardResult& baseline, const ForwardResult& result,
                    double alpha, double beta, double gamma);

// Smooth aggregate of negative slacks. Positive slacks contribute neither value
// nor gradient. `gradients`, when supplied, receives dL/dslack for each entry.
double anchoredViolationLse(const std::vector<double>& slacks, double tau,
                            std::vector<double>* gradients = nullptr);

// `nodes` must not reallocate after pointers into it are stored.
class TimingEngine
{
public:
    ClockTree* tree = nullptr;
    Liberty* lib = nullptr;
    TimingReport* ssReport = nullptr;
    TimingReport* ffReport = nullptr;

    std::vector<NodeState> nodes;
    std::unordered_map<Cell*, NodeState*> stateOf;
    std::vector<NodeState*> graph;
    std::vector<std::vector<NodeState*>> dependencyLevels;
    std::vector<PathState> paths;

    // Reused deterministic reduction storage. Threads calculate expensive
    // terms independently; one thread accumulates them in graph/path order.
    std::vector<long double> setupLseTermsScratch;
    std::vector<long double> holdLseTermsScratch;
    std::vector<double> areaTermsScratch;
    std::vector<double> fanoutPenaltyTermsScratch;
    double setupLseMaxScratch = 0.0;
    double holdLseMaxScratch = 0.0;
    size_t setupLseViolationScratch = 0;
    size_t holdLseViolationScratch = 0;
    double setupLogAScratch = 0.0;
    double holdLogAScratch = 0.0;

    std::vector<const CellType*> bufLib;
    std::unordered_map<std::string, int> bufLibIndex;

    // Liberty tables flattened once at build(): the level sweeps index these
    // instead of dereferencing a CellType per node per corner. Row
    // (type, corner) starts at delayRowOffset[type * 2 + corner] and spans
    // delayRowLength entries. unitDelayTable caches interpDelay(row, 1.0),
    // which is constant per row and was recomputed for every node.
    std::vector<double> delayTableData;
    std::vector<int> delayRowOffset;
    std::vector<int> delayRowLength;
    std::vector<double> unitDelayTable;
    std::vector<double> cellAreaTable;
    std::vector<int> cellMaxFanoutTable;

    // Parameter arena. Every node's five per-type arrays sit in one contiguous
    // ROW_TYPE_TOTAL * typeStride block, and its five per-family arrays in one
    // FROW_TOTAL * familyStride block, so a sweep that touches several of them
    // for the same node stays inside a handful of cache lines.
    enum ParamRow { ROW_LOGITS = 0, ROW_U, ROW_USOFT, ROW_GRADU,
                    ROW_GRADLOGITS, ROW_TYPE_TOTAL };
    enum FamilyRow { FROW_LOGITS = 0, FROW_LOGIT_GRAD, FROW_PROB,
                     FROW_INDEX, FROW_INDEX_GRAD, FROW_TOTAL };
    std::vector<double> typeArena;
    std::vector<double> familyArena;
    int typeStride = 0;
    int familyStride = 0;
    // Per-node block widths, padded up to whole 64-byte cache lines. Without
    // the padding a node's rows straddle lines and bleed into the next node's,
    // which is nearly free while the arena is L3-resident but costs real DRAM
    // traffic on the large cases where it is not.
    int typeBlock = 0;
    int familyBlock = 0;
    int paramCount = 0;

    double periodSS = 0;
    double periodFF = 0;

    ForwardResult result;
    int setupWorst = -1;
    int holdWorst = -1;

    double wSetupLse = 1;
    double wHoldLse = 1;
    double wArea = 0;
    double wFanout = 0.0;
    double fanoutPow = 2.0;

    int roughFanoutCap = 0;

    // Interpolation groups cells by max fanout and sorts each group by delay.
    bool typeInterp = false;
    std::vector<std::vector<int>> typeFamilies;

    double setupLseTau = 1.0;
    double holdLseTau = 1.0;
    double setupLseTauStart = 1.0;
    double setupLseTauEnd = 1.0;
    double holdLseTauStart = 1.0;
    double holdLseTauEnd = 1.0;

    bool softN = false;
    double softNK = 12.0;
    double nEffFwd(double value) const
    {
        if (!softN) return std::round(value);

        double fraction = value - std::floor(value);
        double step = 1.0 / (1.0 + std::exp(-softNK * (fraction - 0.5)));
        return std::floor(value) + step;
    }
    double nEffGrad(double value) const
    {
        if (!softN) return 1.0;

        double fraction = value - std::floor(value);
        double step = 1.0 / (1.0 + std::exp(-softNK * (fraction - 0.5)));
        return softNK * step * (1.0 - step);
    }

    TimingEngine() = default;
    TimingEngine(ClockTree* tree, Liberty* lib,
                 TimingReport* ssReport, TimingReport* ffReport);

    void build();
    void buildLibraryTables();
    // preserve=true grows the arena while keeping the node prefix intact;
    // preserve=false zeroes it for a fresh tree. Both rebind every Row.
    void allocateParamArena(bool preserve);
    void bindNodeRows(NodeState& node);
    void build_full_connection();
    void build_pruned_connection();
    void buildGraph();
    ForwardResult forward(bool hardChoicesOnly = false);

    void forward_fanout();              void deltaFanout();
    void compute_buffer_tree();         void deltaBufferTree();
    void compute_data_skew();           void deltaDataSkew();
    void compute_slack();               void deltaSlack();
    void compute_area();                void deltaArea();
    void compute_fanout_penalty();      void deltaFanoutPenalty();
    void deltaLogits();

    int selectedFamilyCell(const TypeInterpolation& interpolation) const;
    int encodeType(NodeState& node) const;
    void decodeTypeGrad(NodeState& node) const;

    double objective() const;
    double selectionObjective() const;
    double setupLse(double tau) const;
    double holdLse(double tau) const;
    void zeroGrad();
    void syncU();
    void syncHardChoices();
    void backward();
    void zeroGradAndBackward();

    double expectedMaxFanout(const Row& U) const;
};

// table[k-1] is the delay at fanout k. The raw form is what the hot level
// sweeps call against TimingEngine::delayTableData; the vector form forwards
// to it so the heuristic callers keep working unchanged.
inline double interpDelayRaw(const double* table, int tableSize, double fanout,
                             double* slope)
{
    if (tableSize == 0)
    {
        if (slope) *slope = 0;
        return 0;
    }
    if (tableSize == 1)
    {
        if (slope) *slope = 0;
        return table[0];
    }

    int lowerFanout = std::floor(fanout);
    lowerFanout = std::clamp(lowerFanout, 1, tableSize - 1);

    double lowerDelay = table[lowerFanout - 1];
    double upperDelay = table[lowerFanout];
    double localSlope = upperDelay - lowerDelay;
    if (slope) *slope = localSlope;
    return lowerDelay + (fanout - lowerFanout) * localSlope;
}

double interpDelay(const std::vector<double>& table, double fanout, double* slope);

#endif
