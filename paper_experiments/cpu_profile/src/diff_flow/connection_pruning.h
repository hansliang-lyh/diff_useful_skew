#ifndef CONNECTION_PRUNING_H
#define CONNECTION_PRUNING_H

#include <cstddef>
#include <vector>

enum class ConnectionPruningMode { Adaptive, Legacy };

struct ConnectionPruningCandidate {
    std::size_t node = 0;
    double spread = 0.0;
    int fullSlots = 0;
    bool timingCritical = false;
    bool fanoutPressure = false;
};

struct ConnectionPruningAllocation {
    std::vector<int> slotCounts;
    std::size_t fullCount = 0, halfCount = 0, oneCount = 0, zeroCount = 0;
    std::size_t timingProtected = 0, fanoutProtected = 0, slotTotal = 0;
};

ConnectionPruningAllocation allocateConnectionSlots(
    std::size_t nodeCount,
    const std::vector<ConnectionPruningCandidate>& sortedCandidates,
    ConnectionPruningMode mode);

#endif
