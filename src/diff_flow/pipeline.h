#ifndef PIPELINE_H
#define PIPELINE_H

#include <string>
#include "time_budget.h"

class ClockTree;
class Liberty;
class TimingReport;

// The full optimization pipeline for one testcase: build -> baseline -> (from-scratch:
// init_rough_tree) -> parent-DAG run -> materialize -> projectToLegalTree -> post -> validate ->
// write. Owns the TimingEngine; mutates `clktree` (the final tree) and writes it to outputFile.
// Returns the process exit code (0 on success). main() only parses args + loads the inputs.
int differentiable_flow(ClockTree& clktree, Liberty& liberty, TimingReport& ssReport,
                TimingReport& ffReport, const std::string& outputFile,
                double alpha, double beta, double gamma, TimeBudget& timeBudget);

// Debug: numerical gradient check of the backward (softForward mode). Returns 0 on PASS. See
// gradcheck.cpp; invoked by `--gradcheck`.
int runGradCheck(ClockTree& clktree, Liberty& liberty, TimingReport& ssReport, TimingReport& ffReport);

#endif
