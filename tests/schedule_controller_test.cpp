#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>

#include "optimizer.h"

namespace {

bool close(double actual, double expected)
{
    return std::fabs(actual - expected)
        <= 1e-12 * std::max({1.0, std::fabs(actual), std::fabs(expected)});
}

void testLargeCaseSoftK()
{
    assert(close(exponentialSchedule(4.0, 35.0, 0.0), 4.0));
    assert(close(exponentialSchedule(4.0, 35.0, 0.5), std::sqrt(140.0)));
    assert(close(exponentialSchedule(4.0, 35.0, 1.0), 35.0));
}

void testSmallCaseSoftKCompatibility()
{
    assert(close(exponentialSchedule(4.0, 80.0, 0.0), 4.0));
    assert(close(exponentialSchedule(4.0, 80.0, 0.5), std::sqrt(320.0)));
    assert(close(exponentialSchedule(4.0, 80.0, 1.0), 80.0));
}

void testProgressIsClamped()
{
    assert(close(exponentialSchedule(4.0, 35.0, -1.0), 4.0));
    assert(close(exponentialSchedule(4.0, 35.0, 2.0), 35.0));
}

}  // namespace

int main()
{
    testLargeCaseSoftK();
    testSmallCaseSoftKCompatibility();
    testProgressIsClamped();
    std::cout << "softK schedule tests passed\n";
}
