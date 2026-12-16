#ifndef OPTIMIZER_H
#define OPTIMIZER_H

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "time_budget.h"
#include "timing_engine.h"

struct Adam
{
    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    double firstBiasCorrection = 1.0;
    double secondBiasCorrection = 1.0;
    double beta1Power = 1.0;
    double beta2Power = 1.0;

    struct Slot
    {
        double* parameter = nullptr;
        double firstMoment = 0.0;
        double secondMoment = 0.0;
    };

    std::vector<Slot> slots;
    size_t usedSlotCount = 0;
    size_t indexMask = 0;
    bool frozen = false;

    void reset()
    {
        beta1Power = beta2Power = 1.0;
        firstBiasCorrection = secondBiasCorrection = 1.0;
        slots.clear();
        usedSlotCount = indexMask = 0;
        frozen = false;
    }

    void advance()
    {
        beta1Power *= beta1;
        beta2Power *= beta2;
        firstBiasCorrection = 1.0 - beta1Power;
        secondBiasCorrection = 1.0 - beta2Power;
    }

    Slot& findSlot(double* parameter)
    {
        if (slots.empty())
        {
            slots.assign(1 << 16, Slot());
            indexMask = slots.size() - 1;
        }
        size_t hash = (reinterpret_cast<uintptr_t>(parameter) >> 3) * 0x9E3779B97F4A7C15ull;
        for (size_t index = hash & indexMask; ; index = (index + 1) & indexMask)
        {
            if (slots[index].parameter == parameter) return slots[index];
            if (slots[index].parameter == nullptr)
            {
                if (usedSlotCount * 4 >= slots.size() * 3)
                {
                    growSlots();
                    return findSlot(parameter);
                }
                slots[index].parameter = parameter;
                usedSlotCount++;
                return slots[index];
            }
        }
    }

    void growSlots()
    {
        std::vector<Slot> old;
        old.swap(slots);
        slots.assign(old.size() * 2, Slot());
        indexMask = slots.size() - 1;
        usedSlotCount = 0;
        for (Slot& slot : old)
            if (slot.parameter)
            {
                Slot& target = findSlot(slot.parameter);
                target.firstMoment = slot.firstMoment;
                target.secondMoment = slot.secondMoment;
            }
    }

    Slot& findPreparedSlot(double* parameter)
    {
        size_t hash = (reinterpret_cast<uintptr_t>(parameter) >> 3)
                    * 0x9E3779B97F4A7C15ull;
        for (size_t index = hash & indexMask;
             ; index = (index + 1) & indexMask)
        {
            if (slots[index].parameter == parameter) return slots[index];
            // A missing parameter after freezing is a preparation bug. Do not
            // insert here: parallel insertion/growth would race.
            if (slots[index].parameter == nullptr) std::abort();
        }
    }

    // Read-only lookup for exporters: nullptr when Adam has no slot yet.
    const Slot* peekSlot(const double* parameter) const
    {
        if (slots.empty()) return nullptr;
        size_t hash = (reinterpret_cast<uintptr_t>(parameter) >> 3)
                    * 0x9E3779B97F4A7C15ull;
        for (size_t index = hash & indexMask;
             ; index = (index + 1) & indexMask)
        {
            if (slots[index].parameter == parameter) return &slots[index];
            if (slots[index].parameter == nullptr) return nullptr;
        }
    }

    void step(double& parameter, double gradient, double learningRate)
    {
        if (learningRate == 0.0) return;
        Slot& slot = frozen ? findPreparedSlot(&parameter)
                            : findSlot(&parameter);
        slot.firstMoment = beta1 * slot.firstMoment + (1.0 - beta1) * gradient;
        slot.secondMoment = beta2 * slot.secondMoment
                          + (1.0 - beta2) * gradient * gradient;
        parameter += learningRate * (slot.firstMoment / firstBiasCorrection)
                   / (std::sqrt(slot.secondMoment / secondBiasCorrection) + eps);
    }
};

inline double exponentialSchedule(double start, double end, double progress)
{
    progress = std::clamp(progress, 0.0, 1.0);
    return start * std::pow(end / start, progress);
}

// The numbers behind the pipeline's per-epoch schedule lambdas, recorded so an
// external trainer (GPU_TRAINER, see timing_export.h) can replay them. At
// local epoch e of a run: rate = base * decay^e; with
// progress = (stageEpochOffset + e) / max(1, stageEpochs - 1),
// softNK and both taus go geometrically from their start to their end value.
struct StageSchedule
{
    int stageEpochs = 1;
    int stageEpochOffset = 0;
    double logitLearningRate = 0.2;
    double nLearningRate = 0.1;
    double learningRateDecay = 1.0;
    double softKStart = 4.0, softKEnd = 4.0;
    double setupTauStart = 1.0, setupTauEnd = 1.0;
    double holdTauStart = 1.0, holdTauEnd = 1.0;
};

struct DifferentiableFlow
{
    using Criterion = std::function<void(double&, int, int)>;

    TimingEngine* engine = nullptr;
    ForwardResult contestBaseline;
    double contestAlpha = 0.0;
    double contestBeta = 0.0;
    double contestGamma = 0.0;
    double logitLearningRate = 0.2;
    double nLearningRate = 0.1;
    double nMax = 8.0;
    bool groupOnlyN = false;
    // Names the current run() for TIMING_EXPORT_AT (see timing_export.h).
    std::string stageLabel;
    StageSchedule schedule;
    Adam adam;
    // Packed as [node 0 parameters][node 1 parameters]... to avoid the
    // per-node allocations incurred by a vector of ParameterState objects.
    std::vector<double> bestStateBuffer;
    std::vector<size_t> bestStateOffsets;

    DifferentiableFlow(TimingEngine* timingEngine, const ForwardResult& baseline,
                       double alpha, double beta, double gamma)
        : engine(timingEngine), contestBaseline(baseline),
          contestAlpha(alpha), contestBeta(beta), contestGamma(gamma) {}

    void warmStart(double bias = 4.0);
    void updateTypeInterpolationParameters(TypeInterpolation& interpolation);
    void updateNodeParameters(NodeState& node);
    void optimizationStep();
    void prepareAdamSlots();
    void prepareNodeAdamSlots(NodeState& node);
    void jitterN();
    void interp2Prob(double bias = 2.0);
    void saveBestState();
    void restoreBestState();
    void restoreAndSync();
    // seedEpochSeconds primes the epoch-cost estimate so the FIRST epoch is admitted on a
    // prediction rather than on hope; pass ~4x a measured forward() (an epoch is forward + backward
    // + Adam + a second hard forward). 0 means "no idea", which admits the first epoch unguarded.
    int run(int epochs,
             const std::vector<double*>& parameters = {},
             const std::vector<Criterion>& criteria = {},
             int epochOffset = 0,
             const Deadline& deadline = Deadline(),
             double seedEpochSeconds = 0.0,
             bool hardCheckpoint = true,
             const std::function<double()>& tailReserveEstimator = {});
};

struct ProjectionWork
{
    int usedAux = 0;
    int deleted = 0;
    int added = 0;
};

ProjectionWork estimateProjectionWork(const TimingEngine& engine);
void materializeGroups(TimingEngine& engine, bool keepGrouping = false);
void projectToLegalTree(TimingEngine& engine);

#endif
