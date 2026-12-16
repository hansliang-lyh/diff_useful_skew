#include "connection_pruning.h"

#include <algorithm>

ConnectionPruningAllocation allocateConnectionSlots(
    std::size_t nodeCount,
    const std::vector<ConnectionPruningCandidate>& sortedCandidates,
    ConnectionPruningMode mode)
{
    ConnectionPruningAllocation result;
    result.slotCounts.assign(nodeCount, 0);
    for (std::size_t rank = 0; rank < sortedCandidates.size(); rank++) {
        const auto& candidate = sortedCandidates[rank];
        int slots = 1;
        if (rank * 10 < sortedCandidates.size() * 2) {
            slots = candidate.fullSlots;
            result.fullCount++;
        } else if (rank * 10 < sortedCandidates.size() * 4) {
            slots = std::max(candidate.fullSlots / 2, 1);
            result.halfCount++;
        } else if (mode == ConnectionPruningMode::Adaptive
                   && rank * 10 >= sortedCandidates.size() * 8) {
            if (candidate.timingCritical) {
                result.timingProtected++;
                result.oneCount++;
            } else if (candidate.fanoutPressure) {
                result.fanoutProtected++;
                result.oneCount++;
            } else {
                slots = 0;
                result.zeroCount++;
            }
        } else {
            result.oneCount++;
        }
        result.slotCounts[candidate.node] = slots;
        result.slotTotal += static_cast<std::size_t>(slots);
    }
    return result;
}
