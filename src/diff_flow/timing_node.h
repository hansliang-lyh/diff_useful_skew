#ifndef TIMING_NODE_H
#define TIMING_NODE_H

#include <algorithm>
#include <cstddef>
#include <vector>

#include "cell.h"
#include "timing_path.h"

// Matches Corner::SS and Corner::FF.
enum { CI_SS = 0, CI_FF = 1 };

// A fixed-width, non-owning view into TimingEngine's parameter arena. Every
// node's per-type and per-family arrays have the same width, so they live in
// one contiguous block instead of a heap allocation each -- ~10 mallocs per
// node became 2 arena slices. Rows are rebound whenever the arena is resized;
// they must never outlive it.
struct Row
{
    double* ptr = nullptr;
    int len = 0;

    Row() = default;
    Row(double* ptr, int len) : ptr(ptr), len(len) {}

    double& operator[](std::size_t i) { return ptr[i]; }
    const double& operator[](std::size_t i) const { return ptr[i]; }
    std::size_t size() const { return static_cast<std::size_t>(len); }
    bool empty() const { return len == 0; }
    double* data() { return ptr; }
    const double* data() const { return ptr; }
    double* begin() { return ptr; }
    double* end() { return ptr + len; }
    const double* begin() const { return ptr; }
    const double* end() const { return ptr + len; }

    // The arena fixes the width, so these fill rather than resize, and the
    // requested count is ignored. Every caller already passes the row's own
    // width; a Row can never grow or shrink in place.
    void assign(std::size_t count, double value)
    {
        (void)count;
        std::fill(ptr, ptr + len, value);
    }
    void resize(std::size_t count) { (void)count; }
};

// Family choice is categorical; each family has a continuous cell index.
struct TypeInterpolation
{
    Row familyLogits;
    Row familyLogitGradients;
    Row familyProbabilities;
    Row familyIndices;
    Row familyIndexGradients;
};

struct NodeState;

struct CandidateChild
{
    NodeState* node = nullptr;
    std::size_t parentIndex = 0;
};

struct PathEndpoint
{
    std::size_t pathIndex = 0;
    bool launch = false;
};

// Hard parent in forward, softmax Jacobian in backward.
struct Membership
{
    std::vector<NodeState*> cand;
    std::vector<double> logits, prob, probSoft;
    std::vector<double> gradProb, gradLogits;
    NodeState* argParent = nullptr;

    void zeroGrad()
    {
        std::fill(gradProb.begin(), gradProb.end(), 0.0);
        std::fill(gradLogits.begin(), gradLogits.end(), 0.0);
    }
    void forward();
    void backward();
};

// A real tree node and an auxiliary buffer use the same state.
//   load    = min(min(n,1) + max(1-n,0)*fanout, fanout)
//   delay   = max(n-1,0)*E[delay@1] + min(n,1)*E[delay@fanout]
//   arrival = delay + parent.arrival
struct NodeState
{
    Cell* cell = nullptr;
    NodeState* orgParent = nullptr;

    Row logits;
    Row U;
    Row Usoft;
    TypeInterpolation typeInterpolation;

    double n = 0;
    double nMin = 0;
    double fanout = 0;
    double load = 0;

    double delay[2] = {0, 0};
    double arrival[2] = {0, 0};

    double gradArrival[2] = {0, 0};
    double gradDelay[2] = {0, 0};
    double gradN = 0;
    double gradFanout = 0;
    Row gradU;
    Row gradLogits;

    std::vector<NodeState> slots;
    Membership membership;

    // Derived adjacency used by the level-parallel forward and backward
    // sweeps. candidateChildren is static between graph rebuilds;
    // activeChildren follows the hard parent selected by each forward pass.
    std::vector<CandidateChild> candidateChildren;
    std::vector<NodeState*> activeChildren;
    std::vector<PathEndpoint> pathEndpoints;
    int dependencyLevel = 0;

    // Slot into TimingEngine's parameter arena. Stable across arena growth:
    // nodes take 0..n-1 in creation order, slots follow.
    int paramIndex = -1;

    int cellIdx = 0;
};

struct PathState
{
    TimingPath* path = nullptr;
    NodeState* launch = nullptr;
    NodeState* capture = nullptr;

    double dataSS = 0;
    double dataFF = 0;

    double skew[2] = {0, 0};
    double setupSlack = 0;
    double holdSlack = 0;

    double gradSetupSlack = 0;
    double gradHoldSlack = 0;
};

#endif
