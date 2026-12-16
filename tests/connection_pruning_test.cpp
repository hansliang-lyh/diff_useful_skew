#include <cassert>
#include <iostream>
#include <vector>

#include "connection_pruning.h"

namespace {
std::vector<ConnectionPruningCandidate> candidates(std::size_t count)
{
    std::vector<ConnectionPruningCandidate> result;
    for (std::size_t i = 0; i < count; i++)
        result.push_back({i, static_cast<double>(count - i), 8, false, false});
    return result;
}

void testLegacyCompatibility()
{
    auto allocation = allocateConnectionSlots(
        10, candidates(10), ConnectionPruningMode::Legacy);
    assert(allocation.slotCounts == std::vector<int>({8, 8, 4, 4, 1, 1, 1, 1, 1, 1}));
    assert(allocation.zeroCount == 0);
}

void testAdaptiveZeroTail()
{
    auto allocation = allocateConnectionSlots(
        10, candidates(10), ConnectionPruningMode::Adaptive);
    assert(allocation.slotCounts == std::vector<int>({8, 8, 4, 4, 1, 1, 1, 1, 0, 0}));
    assert(allocation.zeroCount == 2);
}

void testCriticalAndFanoutProtection()
{
    auto input = candidates(10);
    input[8].timingCritical = true;
    input[9].fanoutPressure = true;
    auto allocation = allocateConnectionSlots(10, input, ConnectionPruningMode::Adaptive);
    assert(allocation.slotCounts[8] == 1 && allocation.slotCounts[9] == 1);
    assert(allocation.timingProtected == 1 && allocation.fanoutProtected == 1);
}

void testBoundariesAndNodeMapping()
{
    auto empty = allocateConnectionSlots(3, {}, ConnectionPruningMode::Adaptive);
    assert(empty.slotCounts == std::vector<int>({0, 0, 0}));

    auto input = candidates(4);
    input[0].fullSlots = 1;
    auto small = allocateConnectionSlots(4, input, ConnectionPruningMode::Adaptive);
    assert(small.slotCounts == std::vector<int>({1, 4, 1, 1}));

    input = candidates(5);
    input[0].node = 4; input[1].node = 3; input[2].node = 2;
    input[3].node = 1; input[4].node = 0;
    auto mapped = allocateConnectionSlots(5, input, ConnectionPruningMode::Adaptive);
    assert(mapped.slotCounts[4] == 8 && mapped.slotCounts[0] == 0);
}
}  // namespace

int main()
{
    testLegacyCompatibility();
    testAdaptiveZeroTail();
    testCriticalAndFanoutProtection();
    testBoundariesAndNodeMapping();
    std::cout << "connection pruning tests passed\n";
}
