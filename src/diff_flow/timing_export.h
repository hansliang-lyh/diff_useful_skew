#ifndef TIMING_EXPORT_H
#define TIMING_EXPORT_H

#include <string>

struct DifferentiableFlow;

// Golden-data export for the GPU research prototype (gpu/). Off unless
// TIMING_EXPORT_DIR is set. TIMING_EXPORT_AT lists "<stage>:<epoch>" points,
// comma separated, where <stage> is a DifferentiableFlow::stageLabel and
// <epoch> is 0-based within that run() call (default "topology_interp:0").
// Each point writes <TIMING_EXPORT_DIR>/<stage>_e<epoch>/ with:
//   - the flattened graph, library and paths (the GPU model's input),
//   - parameters and Adam moments before the epoch's optimizationStep,
//   - the soft forward values, every gradient, and parameters after the step.
// TIMING_EXPORT_EXIT=1 exits the process once every requested point is written.
// All node arrays are in TimingEngine::graph order.
struct TimingExportPre
{
    bool active = false;
    std::string dir;
    double beta1Power = 1.0;
    double beta2Power = 1.0;
};

TimingExportPre timingExportBeforeStep(const DifferentiableFlow& flow, int epoch);
void timingExportAfterStep(const DifferentiableFlow& flow, const TimingExportPre& pre,
                           int epoch);

// External trainer: with GPU_TRAINER=<command> set, DifferentiableFlow::run()
// hands every optimization run to `<command> <dir>` (gpu/train.py) instead of
// running the epochs itself. <dir> = <GPU_TRAINER_WORKDIR, default gpu_work>/<stage>
// receives the same static arrays and param_* files as an export, plus the
// run's schedule in meta.json; the command writes best_<group>.npy back
// ([G, width] float64, graph order), which become the run's best state.
// No deadline applies to the external run.
const char* externalTrainer();
// budgetSec: seconds from now by which the trainer must have written its result
// (1e300 = unbounded). The trainer compresses its schedule to fit.
int runExternalTrainer(DifferentiableFlow& flow, int epochs, bool hardCheckpoint,
                       double budgetSec = 1e300);

#endif
