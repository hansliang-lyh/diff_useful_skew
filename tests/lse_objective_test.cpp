#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "timing_engine.h"

namespace {

bool close(double actual, double expected, double tolerance = 1e-9)
{
    return std::fabs(actual - expected)
        <= tolerance * std::max({1.0, std::fabs(actual), std::fabs(expected)});
}

void testHealthyPathsHaveZeroValueAndGradient()
{
    std::vector<double> gradients;
    double value = anchoredViolationLse({0.0, 0.01, 10.0}, 0.1, &gradients);
    assert(value == 0.0);
    assert(gradients == std::vector<double>({0.0, 0.0, 0.0}));
}

void testSingleViolationMatchesSlack()
{
    std::vector<double> gradients;
    double value = anchoredViolationLse({-0.125, 0.2}, 0.03, &gradients);
    assert(close(value, -0.125));
    assert(close(gradients[0], 1.0));
    assert(gradients[1] == 0.0);
}

void testFiniteDifferenceGradient()
{
    std::vector<double> slacks{-0.12, -0.07, -0.01, 0.04};
    std::vector<double> gradients;
    constexpr double tau = 0.025;
    constexpr double step = 1e-7;
    anchoredViolationLse(slacks, tau, &gradients);
    for (size_t i = 0; i < slacks.size(); i++)
    {
        std::vector<double> plus = slacks, minus = slacks;
        plus[i] += step;
        minus[i] -= step;
        double finiteDifference =
            (anchoredViolationLse(plus, tau)
             - anchoredViolationLse(minus, tau)) / (2.0 * step);
        assert(close(gradients[i], finiteDifference, 2e-7));
    }
}

void testTemperatureConcentratesOnWorstSlack()
{
    std::vector<double> warm, cold;
    const std::vector<double> slacks{-0.10, -0.05, -0.01};
    anchoredViolationLse(slacks, 0.05, &warm);
    anchoredViolationLse(slacks, 0.005, &cold);
    assert(warm[0] > warm[1] && warm[1] > warm[2]);
    assert(cold[0] / cold[1] > warm[0] / warm[1]);
}

void testContinuityAtZero()
{
    constexpr double epsilon = 1e-12;
    assert(close(anchoredViolationLse({-epsilon}, 0.1), -epsilon, 1e-12));
    assert(anchoredViolationLse({0.0}, 0.1) == 0.0);
    assert(anchoredViolationLse({epsilon}, 0.1) == 0.0);
}

void testExtremeViolationIsFinite()
{
    std::vector<double> gradients;
    double value = anchoredViolationLse({-1e6, -1.0, 2.0}, 1e-6, &gradients);
    assert(std::isfinite(value));
    assert(close(value, -1e6));
    assert(std::isfinite(gradients[0]) && close(gradients[0], 1.0));
    assert(std::isfinite(gradients[1]));
    assert(gradients[2] == 0.0);
}

void testLargeParallelScratchIsStable()
{
    std::vector<double> mild(4097);
    for (size_t i = 0; i < mild.size(); i++)
        mild[i] = i % 5 == 0 ? 0.01 : -0.001 * (1 + i % 17);

    auto checkRepeated = [](const std::vector<double>& slacks, double tau) {
        std::vector<double> firstGradients, secondGradients;
        double first = anchoredViolationLse(slacks, tau, &firstGradients);
        double second = anchoredViolationLse(slacks, tau, &secondGradients);
        assert(std::isfinite(first));
        assert(first == second);
        assert(firstGradients == secondGradients);
        for (double gradient : firstGradients)
            assert(std::isfinite(gradient));
    };

    // Exercise both numerical branches with enough work to create an OpenMP
    // team. This also guards the shared scratch pointer used by worker threads.
    checkRepeated(mild, 0.01);
    std::vector<double> severe = mild;
    severe[17] = -10.0;
    checkRepeated(severe, 0.001);
}

void testEngineObjectiveAndBackwardUseSameFunction()
{
    TimingEngine engine;
    engine.paths.resize(3);
    engine.paths[0].setupSlack = -0.10;
    engine.paths[1].setupSlack = -0.03;
    engine.paths[2].setupSlack = 0.02;
    engine.paths[0].holdSlack = -0.04;
    engine.paths[1].holdSlack = 0.01;
    engine.paths[2].holdSlack = -0.02;
    engine.setupLseTau = 0.02;
    engine.holdLseTau = 0.01;
    engine.wSetupLse = 1.7;
    engine.wHoldLse = 0.4;
    engine.wArea = engine.wFanout = 0.0;

    std::vector<double> setupGradients, holdGradients;
    double expected = engine.wSetupLse * anchoredViolationLse(
        {-0.10, -0.03, 0.02}, engine.setupLseTau, &setupGradients)
        + engine.wHoldLse * anchoredViolationLse(
            {-0.04, 0.01, -0.02}, engine.holdLseTau, &holdGradients);
    assert(close(engine.objective(), expected));

    engine.deltaSlack();
    for (size_t i = 0; i < engine.paths.size(); i++)
    {
        assert(close(engine.paths[i].gradSetupSlack,
                     engine.wSetupLse * setupGradients[i]));
        assert(close(engine.paths[i].gradHoldSlack,
                     engine.wHoldLse * holdGradients[i]));
    }
}

} // namespace

int main()
{
    testHealthyPathsHaveZeroValueAndGradient();
    testSingleViolationMatchesSlack();
    testFiniteDifferenceGradient();
    testTemperatureConcentratesOnWorstSlack();
    testContinuityAtZero();
    testExtremeViolationIsFinite();
    testLargeParallelScratchIsStable();
    testEngineObjectiveAndBackwardUseSameFunction();
    std::cout << "anchored violation LSE tests passed\n";
}
